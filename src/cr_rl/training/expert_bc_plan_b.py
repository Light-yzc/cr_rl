"""Balanced, transactional readout BC for the Sparky Plan B snapshot."""

import copy
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from cr_rl.training.expert_bc import ExpertBC
from cr_rl.training.live_awbc import amp, freeze_actor_readouts


PLAN = 'sparky_b'
COHORTS = ('sparky', 'general')
MAX_KL = 0.005
MAX_WAIT_DRIFT = 0.005
TILE_COUNT = 576
PLACEMENT_END = 1 + 4 * TILE_COUNT


def frame_weights(episode, schema, sparky_id, *, unbiased_wait: bool = False,
                  late_only: bool = False, late_min_tick: int = 2400):
    """Weight only decisions with a usable expert label and a legal choice."""
    raw = episode['raw_obs']
    actions = episode['actions']
    keep = np.asarray(episode['actor_keep'], dtype=bool)
    if late_only:
        tick_cols = schema.header.get('tick')
        if tick_cols:
            ticks = raw[:, int(tick_cols[0])].astype(np.int64)
            late_keep = keep & (ticks >= int(late_min_tick))
            if late_keep.any():
                keep = late_keep
    hand = raw[:, schema.header['hand_card']]
    elixir = raw[:, schema.header['elixir'][0]].astype(np.int64)
    reserved = raw[:, schema.header['elixir_reserved'][0]].astype(np.int64)
    available = elixir - reserved
    scale = int(schema.scales['elixir_scale'])
    if scale <= 0:
        raise ValueError('Plan B requires a positive elixir scale')
    has_heavy = (hand == sparky_id).any(axis=-1)
    if 'hand_cost' in schema.header:
        hand_costs = raw[:, schema.header['hand_cost']].astype(np.int64)
        cost_thresh = 6 * scale if np.any(hand_costs > 20) else 6
        has_heavy = has_heavy | (hand_costs >= cost_thresh).any(axis=-1)
    zone = (has_heavy & (elixir >= 0) & (reserved >= 0)
            & (10 * available >= 48 * scale) & (available < 6 * scale))
    if unbiased_wait:
        # True 1:1 high-MMR human WAIT/PLAY distribution (never down-weight human patience to 0.30)
        weights = np.where(actions > 0, 1.0, np.where(zone, 1.05, 1.0))
        deploy_rows = np.flatnonzero((actions > 0) & (actions < PLACEMENT_END))
        deploy_slots = (actions[deploy_rows] - 1) // TILE_COUNT
        weights[deploy_rows[hand[deploy_rows, deploy_slots] == sparky_id]] = 1.15
    else:
        weights = np.where(actions > 0, 1., np.where(zone, .6, .30))
        deploy_rows = np.flatnonzero((actions > 0) & (actions < PLACEMENT_END))
        deploy_slots = (actions[deploy_rows] - 1) // TILE_COUNT
        weights[deploy_rows[hand[deploy_rows, deploy_slots] == sparky_id]] = 1.5
    return np.where(keep, weights, 0.).astype(np.float32)


def _sequence(actor, adapter, episode, device, precision, *, chunk=32):
    """Advance the complete recurrent prefix in bounded chunks, including WAIT."""
    state = None
    hands = list(adapter.schema.header['hand_card'])
    for start in range(0, len(episode['actions']), chunk):
        span = slice(start, start + chunk)
        raw = episode['raw_obs'][None, span]
        header, entities, mask = adapter(raw)
        tensor = lambda value: torch.as_tensor(value, device=device)
        with amp(device, precision):
            logp, _, state = actor.forward_state(
                tensor(header), tensor(entities), tensor(mask), tensor(episode['legal_masks'][None, span]),
                hand_card_ids=tensor(raw[..., hands]), state=state, compute_value=False,
            )
        state = actor.detach_state(state)
        yield span, logp[0].float()


def _aux_episode_batch_size(device, default_bs: int) -> int:
    dev = torch.device(device)
    if dev.type == 'cuda':
        vram_gib = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
        if vram_gib < 18.0:
            return 1 if default_bs <= 6 else 2
        if vram_gib < 32.0:
            return min(default_bs, 2 if default_bs <= 6 else 4)
    return default_bs


def _batched_episodes(actor, adapter, episodes, device, precision, *, batch_size=16,
                      selective_masks=None):
    """Run causal full-episode forwards in padded batches without cross-episode leakage."""
    if not episodes:
        return
    hands_idx = list(adapter.schema.header['hand_card'])
    act_dim = int(episodes[0]['legal_masks'].shape[-1])
    seat_ints = int(episodes[0]['raw_obs'].shape[-1])
    has_lp = hasattr(actor, 'learned_placement')
    for b_start in range(0, len(episodes), batch_size):
        group = episodes[b_start : b_start + batch_size]
        b_cnt = len(group)
        lengths = [len(ep['actions']) for ep in group]
        max_len = max(lengths, default=0)
        if max_len == 0:
            continue
        raw_b = np.zeros((b_cnt, max_len, seat_ints), dtype=np.int32)
        leg_b = np.zeros((b_cnt, max_len, act_dim), dtype=bool)
        leg_b[:, :, 0] = True
        pm_b = np.zeros((b_cnt, max_len), dtype=bool) if selective_masks is not None else None
        ps_b = np.zeros((b_cnt, max_len), dtype=np.int64) if (selective_masks is not None and has_lp) else None
        for pos, (ep, n_len) in enumerate(zip(group, lengths)):
            raw_b[pos, :n_len] = ep['raw_obs']
            leg_b[pos, :n_len] = ep['legal_masks']
            if pm_b is not None:
                acts_ep = np.asarray(ep['actions'][:n_len], dtype=np.int64)
                sel_ep = np.asarray(selective_masks[b_start + pos][:n_len], dtype=bool)
                dep = sel_ep & (acts_ep > 0) & (acts_ep < PLACEMENT_END)
                pm_b[pos, :n_len] = dep
                if ps_b is not None and dep.any():
                    ps_b[pos, :n_len][dep] = (acts_ep[dep] - 1) // TILE_COUNT
        header, entities, mask = adapter(raw_b)
        tensor = lambda value: torch.as_tensor(value, device=device)
        extra_kwargs = {}
        if pm_b is not None:
            extra_kwargs['placement_mask'] = tensor(pm_b)
            extra_kwargs['allow_selective_placement'] = True
            if ps_b is not None:
                extra_kwargs['placement_slots'] = tensor(ps_b)
        with amp(device, precision):
            logp, _, _ = actor.forward_state(
                tensor(header), tensor(entities), tensor(mask), tensor(leg_b),
                hand_card_ids=tensor(raw_b[..., hands_idx]), state=None, compute_value=False,
                **extra_kwargs,
            )
        out_logp = logp.float()
        del logp
        yield b_start, group, lengths, out_logp
        del out_logp


@torch.no_grad()
def _score(actor, adapter, episodes, device, precision, *, weights=None, reference=None, capture=False):
    """Evaluate observed choices with frame weights, or capture/compare a PPO reference."""
    nll = weighted_nll = kl = wait = weight_sum = 0.
    frames = deploy_frames = correct_cards = 0
    probabilities = {}
    # Holdout scoring only reads GT action NLL, card marginal logp (independent of tile logits),
    # and WAIT prob, so selective GT placement is mathematically exact while skipping >94% of CNN/attn.
    sel_masks = (
        [np.asarray(ep['actor_keep'], dtype=bool) for ep in episodes]
        if (weights is not None and not capture and reference is None)
        else None
    )
    for b_start, group, lengths, logp_b in _batched_episodes(
        actor, adapter, episodes, device, precision,
        batch_size=_aux_episode_batch_size(device, 16),
        selective_masks=sel_masks,
    ):
        for pos, (episode, n_len) in enumerate(zip(group, lengths)):
            index = b_start + pos
            keep = np.asarray(episode['actor_keep'][:n_len], dtype=bool)
            if not keep.any():
                continue
            current = logp_b[pos, :n_len][torch.as_tensor(keep, device=device)]
            actions = torch.as_tensor(episode['actions'][:n_len][keep], device=device)
            losses = -current.gather(1, actions[:, None]).squeeze(1)
            nll += float(losses.sum())
            if weights is not None:
                sample_weights = torch.as_tensor(weights[index][:n_len][keep], device=device)
                weighted_nll += float((sample_weights * losses).sum())
                weight_sum += float(sample_weights.sum())
                deploy = (actions > 0) & (actions < PLACEMENT_END)
                chosen = (actions[deploy] - 1) // TILE_COUNT
                card_logp = current[deploy, 1:PLACEMENT_END].reshape(-1, 4, TILE_COUNT).logsumexp(-1)
                correct_cards += int((card_logp.argmax(-1) == chosen).sum())
                deploy_frames += len(chosen)
            wait += float(current[:, 0].exp().sum())
            frames += len(actions)
            if capture:
                probabilities[index] = current.exp().cpu()
            if reference is not None:
                old = reference[index].to(device)
                term = torch.where(old > 0, old * (old.clamp_min(1e-30).log() - current), 0.)
                kl += float(term.sum())
        del logp_b
    if not frames or (weights is not None and weight_sum <= 0):
        raise ValueError('Plan B evaluation requires legal choice frames')
    result = dict(unweighted_nll=nll / frames, reference_forward_kl=kl / frames,
                  mean_p_wait=wait / frames, choice_frames=frames)
    if weights is not None:
        if not deploy_frames:
            raise ValueError('Plan B held-out validation requires deployment labels')
        result.update(weighted_nll=weighted_nll / weight_sum,
                      deploy_card_top1_acc=correct_cards / deploy_frames, deploy_frames=deploy_frames)
    if not all(math.isfinite(value) for value in result.values()):
        raise FloatingPointError('Nonfinite Plan B evaluation')
    return result, probabilities


def _train_accumulated(actor, adapter, episodes, weights, optimizer, scaler, device, precision):
    optimizer.zero_grad(set_to_none=True)
    n_eps = len(episodes)
    for ep in episodes:
        if not int(np.count_nonzero(ep['actor_keep'])):
            raise ValueError('Plan B training requires usable choice frames')
    train_sel_masks = [np.asarray(w > 0, dtype=bool) for w in weights]
    for b_start, group, lengths, logp_b in _batched_episodes(
        actor, adapter, episodes, device, precision,
        batch_size=_aux_episode_batch_size(device, 6),
        selective_masks=train_sel_masks,
    ):
        batch_loss = None
        for pos, (episode, n_len) in enumerate(zip(group, lengths)):
            weight = weights[b_start + pos][:n_len]
            selected = weight > 0
            if not selected.any():
                continue
            denominator = max(1, int(np.count_nonzero(selected))) * n_eps
            active = torch.as_tensor(selected, device=device)
            actions = torch.as_tensor(episode['actions'][:n_len][selected], device=device)
            row_weights = torch.as_tensor(weight[selected], device=device)
            ep_loss = -(logp_b[pos, :n_len][active].gather(1, actions[:, None]).squeeze(1) * row_weights).sum() / denominator
            batch_loss = ep_loss if batch_loss is None else (batch_loss + ep_loss)
        if batch_loss is not None:
            if not torch.isfinite(batch_loss):
                raise FloatingPointError('Nonfinite Plan B training loss')
            scaler.scale(batch_loss).backward()
        del logp_b, batch_loss
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(
        [parameter for parameter in actor.parameters() if parameter.requires_grad], 1.
    )
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite Plan B readout gradients')
    scaler.step(optimizer)
    scaler.update()
    actor.mark_weights_updated()


class PlanBExpertBC(ExpertBC):
    """Use the standard ExpertBC loader with balanced data and fresh optimization."""

    bc_plan = PLAN

    def __init__(self, dataset, actor, *, seed=20261117, state=None, experimental=False):
        self.experimental = bool(experimental)
        super().__init__(dataset, actor, seed=seed, experimental=experimental)
        if self.metadata.get('bc_plan') != PLAN or not self.validation_enabled or self.focus_card is not None:
            raise ValueError('Plan B requires a mixed sparky_b snapshot with validation enabled')
        vocab = self.metadata['vocabulary']
        self.sparky_id = (vocab['names'] if isinstance(vocab, dict) else vocab).index('ZapMachine')
        self.train_by_cohort = self._cohorts(self.train)
        self.validation_by_cohort = self._cohorts(self.validation)
        self.samplers = {cohort: dict(order=[], cursor=0) for cohort in COHORTS}
        live_env = os.environ.get('CRRL_LIVE_BC_PATH', '/content/crrl_live_starts')
        self.live_root = Path(live_env) if (self.experimental and live_env) else None
        self.live_mtime_ns = -1
        self.live_train_items = []
        self.live_val_items = []
        self.live_sampler = dict(order=[], cursor=0)
        if state:
            if (state.get('bc_plan') != PLAN or state['snapshot_id'] != self.snapshot_id
                    or state['train'] != self.train):
                raise ValueError('The Plan B snapshot changed across resume')
            self.rng.bit_generator.state = state['rng']
            self.samplers = copy.deepcopy(state['samplers'])
            self.last_update = state['last_update']
            self.phase_count = state['phase_count']
            self.optimized_sequences = state['optimized_sequences']

    def _cohorts(self, descriptors):
        grouped = {cohort: [] for cohort in COHORTS}
        for index, seat in descriptors:
            shard = self.manifest['shards'][index]
            cohort = shard.get('cohort')
            replay = self.metadata['replays'][shard['replay_offset']]
            cards = replay['decks'][seat]
            if (cohort not in COHORTS or shard.get('selected_seats') != [seat]
                    or ('ZapMachine' in cards) != (cohort == 'sparky')):
                raise ValueError('Plan B cohort disagrees with the selected seat or deck')
            grouped[cohort].append((index, seat))
        if len(grouped['sparky']) != len(grouped['general']) or len(grouped['sparky']) < 6:
            raise ValueError('Plan B needs equal Sparky and general cohorts with at least six games each')
        return grouped

    def state_dict(self):
        return dict(bc_plan=PLAN, snapshot_id=self.snapshot_id, train=self.train,
                    rng=self.rng.bit_generator.state, samplers=copy.deepcopy(self.samplers),
                    last_update=self.last_update, phase_count=self.phase_count,
                    optimized_sequences=self.optimized_sequences)

    def draw(self, count):
        if count % 2 or not 0 < count <= 2 * min(map(len, self.train_by_cohort.values())):
            raise ValueError('Plan B draw requires equal cohorts and a supported sequence count')
        chosen = []
        for cohort in COHORTS:
            population = self.train_by_cohort[cohort]
            sampler = self.samplers[cohort]
            distinct = set()
            while len(distinct) < count // 2:
                if sampler['cursor'] == len(sampler['order']):
                    sampler['order'] = self.rng.permutation(len(population)).tolist()
                    sampler['cursor'] = 0
                descriptor = population[sampler['order'][sampler['cursor']]]
                sampler['cursor'] += 1
                if descriptor not in distinct:
                    chosen.append(descriptor)
                    distinct.add(descriptor)
        half = count // 2
        return [item for pair in zip(chosen[:half], chosen[half:], strict=True) for item in pair]

    def _maybe_reload_live_pool(self):
        if not self.experimental or self.live_root is None:
            return
        mf_path = self.live_root / 'dataset.manifest.json'
        if not mf_path.is_file():
            return
        try:
            mtime_ns = mf_path.stat().st_mtime_ns
            if mtime_ns == self.live_mtime_ns:
                return
            manifest = json.loads(mf_path.read_text(encoding='utf-8'))
            meta = json.loads((self.live_root / manifest['metadata']).read_text(encoding='utf-8'))
            shards = manifest.get('shards') or []
            replays = meta.get('replays') or []
            if not shards or not replays:
                return
            first_p = (self.live_root / shards[0]['path']).resolve()
            if not first_p.is_file():
                return
            with np.load(first_p, allow_pickle=False) as arr0:
                if 'packed_masks' not in arr0 and 'masks' not in arr0:
                    return
            train_items = []
            val_items = []
            for sh in shards:
                r_idx = int(sh['replay_offset'])
                if not (0 <= r_idx < len(replays)):
                    continue
                rep = replays[r_idx]
                sig = str(rep.get('canonical_game_signature', f'live_{r_idx}'))
                human_seat = int(sh.get('human_seat', rep.get('human_seat', 1 - int(rep.get('own_seat', 0)))))
                item = dict(path=sh['path'], replay_offset=r_idx, human_seat=human_seat,
                            cohort=sh.get('cohort', rep.get('cohort', 'live_loss')), sig=sig)
                bucket = int(hashlib.md5(sig.encode('utf-8')).hexdigest()[:8], 16) % 5
                if bucket == 0:
                    val_items.append(item)
                else:
                    train_items.append(item)
                    # Upweight High-MMR humans who defeated our bot (live_loss) 2x in sampling
                    if item['cohort'] == 'live_loss':
                        train_items.append(item)
            self.live_train_items = train_items
            self.live_val_items = val_items
            self.live_sampler = dict(order=[], cursor=0)
            self.live_mtime_ns = mtime_ns
        except Exception:
            return

    def _load_live_episode(self, item):
        try:
            path = (self.live_root / item['path']).resolve()
            if not path.is_relative_to(self.live_root.resolve()) or not path.is_file():
                return None
            with np.load(path, allow_pickle=False) as arrays:
                obs_all = arrays['observations']
                acts_all = arrays['actions']
                tks_all = arrays['ticks']
                seats_all = arrays['seats']
                has_packed = 'packed_masks' in arrays
                raw_masks = arrays['packed_masks'] if has_packed else arrays['masks']
            seat = int(item['human_seat'])
            rows = np.flatnonzero(seats_all == seat)
            if len(rows) < 40:
                return None
            rows = rows[np.argsort(tks_all[rows], kind='stable')]
            ticks = tks_all[rows]
            if ticks[0] != 0 or (len(ticks) > 1 and not np.all(np.diff(ticks) == 8)):
                return None
            raw = obs_all[rows]
            actions = acts_all[rows].astype(np.int64)
            if int((actions > 0).sum()) < 5:
                return None
            masks = (
                np.unpackbits(raw_masks[rows], axis=1)[:, :2307].astype(bool)
                if has_packed else raw_masks[rows].astype(bool)
            )
            seat_ints = int(self.metadata['schema']['seat_ints'])
            if (raw.shape != (len(rows), seat_ints) or masks.shape != (len(rows), 2307)
                    or not masks.any(-1).all() or ((actions < 0) | (actions >= 2307)).any()):
                return None
            if not masks[np.arange(len(rows)), actions].all():
                return None
            keep = masks.sum(-1) > 1
            if not keep.any():
                return None
            return dict(
                raw_obs=raw,
                legal_masks=masks,
                actions=actions,
                actor_keep=keep,
                descriptor=('live', int(item['replay_offset']), seat),
                game_identity=item['sig'],
            )
        except Exception:
            return None

    def _draw_live_episodes(self, target_even_count):
        if target_even_count < 2 or not self.live_train_items:
            return []
        unique_sigs = {it['sig'] for it in self.live_train_items}
        cap = (min(target_even_count, len(unique_sigs)) // 2) * 2
        if cap < 2:
            return []
        picked = []
        seen = set()
        attempts = 0
        max_attempts = len(self.live_train_items) * 3
        while len(picked) < cap and attempts < max_attempts:
            attempts += 1
            if self.live_sampler['cursor'] >= len(self.live_sampler['order']):
                self.live_sampler['order'] = self.rng.permutation(len(self.live_train_items)).tolist()
                self.live_sampler['cursor'] = 0
            it = self.live_train_items[self.live_sampler['order'][self.live_sampler['cursor']]]
            self.live_sampler['cursor'] += 1
            if it['sig'] in seen:
                continue
            ep = self._load_live_episode(it)
            if ep is not None:
                seen.add(it['sig'])
                picked.append(ep)
        if len(picked) % 2 == 1:
            picked.pop()
        return picked

    def run_phase(self, actor, adapter, probes, *, update, device, precision='fp32',
                  sequences=12, lr=1e-6, max_kl=MAX_KL, placement=False):
        if not probes or not any(np.any(episode['actor_keep']) for episode in probes):
            return dict(ran=False, reason='no_ppo_choice_probes')
        if update <= self.last_update:
            return dict(ran=False, reason='already_processed')
        if self.experimental:
            if placement or sequences % 2 or not (4 <= sequences <= 24):
                raise ValueError('Experimental Plan B requires even sequence count in [4, 24]')
            if not (0 < lr <= 2e-5) or not (0 < max_kl <= 0.030):
                raise ValueError('Experimental Plan B requires lr <= 2e-5 and KL cap <= 0.030')
        else:
            if placement or sequences != 12:
                raise ValueError('Plan B requires readout-only BC with 12 training sequences')
            if not 0 < lr <= 1e-6 or not 0 < max_kl <= MAX_KL:
                raise ValueError('Plan B requires a positive learning rate <= 1e-6 and KL cap <= 0.005')
        self._maybe_reload_live_pool()
        live_train_eps = []
        live_val_eps = []
        if self.experimental and len(self.live_train_items) >= 4 and len(self.live_val_items) >= 2:
            live_target = (min(sequences // 2, len({it['sig'] for it in self.live_train_items})) // 2) * 2
            if live_target >= 2 and sequences - live_target >= 2:
                cand_val = [ep for it in self.live_val_items[:8] if (ep := self._load_live_episode(it)) is not None]
                if len(cand_val) >= 2:
                    cand_train = self._draw_live_episodes(live_target)
                    if len(cand_train) >= 2 and (sequences - len(cand_train)) >= 2:
                        live_train_eps = cand_train
                        live_val_eps = cand_val
        plan_b_count = sequences - len(live_train_eps)
        descriptors = self.draw(plan_b_count)
        validation_descriptors = self.validation
        plan_b_train = self.load(descriptors)
        if live_train_eps:
            # Interleave Live High-MMR Human Opponent episodes with Sparky Plan B episodes across chunks
            train = []
            li = pi = 0
            while li < len(live_train_eps) or pi < len(plan_b_train):
                if li < len(live_train_eps):
                    train.append(live_train_eps[li])
                    li += 1
                if pi < len(plan_b_train):
                    train.append(plan_b_train[pi])
                    pi += 1
        else:
            train = plan_b_train
        holdout = self.load(validation_descriptors) + live_val_eps
        use_unbiased = bool(self.experimental)
        late_only = bool(self.experimental and (self.phase_count % 2 == 1))
        train_weights = [
            frame_weights(ep, adapter.schema, self.sparky_id, unbiased_wait=use_unbiased, late_only=late_only)
            for ep in train
        ]
        holdout_weights = [
            frame_weights(ep, adapter.schema, self.sparky_id, unbiased_wait=use_unbiased, late_only=late_only)
            for ep in holdout
        ]
        parameters = dict(actor.named_parameters())
        original_requires = {name: p.requires_grad for name, p in parameters.items()}
        original_fp32 = getattr(actor, 'ppo_actor_fp32', None)
        mode = actor.training
        originals = {}
        steps = 0
        baseline = validation = probe_before = probe_after = None
        reasons = []
        try:
            # Supervised full-episode BC has no streaming-vs-prefill mismatch; use native bf16 on G4/Blackwell.
            if precision == 'bf16' and original_fp32:
                actor.ppo_actor_fp32 = False
            names = freeze_actor_readouts(actor)
            if hasattr(actor, 'learned_placement'):
                for lp_name, lp_param in actor.named_parameters():
                    if lp_name.startswith('learned_placement.') and not lp_name.endswith('.anchor') and lp_name not in names:
                        lp_param.requires_grad_(True)
                        names.append(lp_name)
            if self.experimental and hasattr(actor, 'temporal') and hasattr(actor.temporal, 'blocks') and len(actor.temporal.blocks) > 0:
                top_prefix = f'temporal.blocks.{len(actor.temporal.blocks) - 1}.'
                for tb_name, tb_param in actor.named_parameters():
                    if tb_name.startswith(top_prefix) and tb_name not in names:
                        tb_param.requires_grad_(True)
                        names.append(tb_name)
            originals = {name: parameters[name].detach().clone() for name in names}
            head_params = [parameters[n] for n in names if not n.startswith(('learned_placement.', 'temporal.blocks.'))]
            tile_params = [parameters[n] for n in names if n.startswith('learned_placement.')]
            temp_params = [parameters[n] for n in names if n.startswith('temporal.blocks.')]
            opt_groups = [{'params': head_params, 'lr': lr}]
            if tile_params:
                opt_groups.append({'params': tile_params, 'lr': lr * 0.35})
            if temp_params:
                opt_groups.append({'params': temp_params, 'lr': lr * 0.25})
            optimizer = torch.optim.AdamW(opt_groups, weight_decay=0.)
            scaler = torch.amp.GradScaler('cuda', enabled=torch.device(device).type == 'cuda' and precision == 'fp16', init_scale=128.)
            if torch.device(device).type == 'cuda':
                torch.cuda.empty_cache()
            actor.eval()
            baseline, _ = _score(actor, adapter, holdout, device, precision, weights=holdout_weights)
            probe_before, reference = _score(actor, adapter, probes, device, precision, capture=True)
            step_chunk = max(2, min(6, sequences // 2))
            for start in range(0, sequences, step_chunk):
                _train_accumulated(actor, adapter, train[start:start + step_chunk],
                                   train_weights[start:start + step_chunk], optimizer, scaler, device, precision)
                steps += 1
            validation, _ = _score(actor, adapter, holdout, device, precision, weights=holdout_weights)
            probe_after, _ = _score(actor, adapter, probes, device, precision, reference=reference)
            nll_improved = (
                validation['unweighted_nll'] < baseline['unweighted_nll']
                or (
                    'weighted_nll' in validation
                    and 'weighted_nll' in baseline
                    and validation['weighted_nll'] < baseline['weighted_nll'] - 1e-5
                )
            )
            if not nll_improved:
                reasons.append('heldout_unweighted_nll_not_improved')
            if probe_after['reference_forward_kl'] > max_kl:
                reasons.append('ppo_forward_kl_limit')
            if self.experimental:
                # Forbid downward WAIT collapse (< -0.015), allow upward patience recovery up to 0.92
                if (probe_after['mean_p_wait'] - probe_before['mean_p_wait'] < -0.015
                        or probe_after['mean_p_wait'] > 0.92):
                    reasons.append('mean_p_wait_drift')
            elif probe_after['mean_p_wait'] - probe_before['mean_p_wait'] > MAX_WAIT_DRIFT:
                reasons.append('mean_p_wait_drift')
        except FloatingPointError:
            reasons.append('nonfinite_candidate')
        except BaseException:
            self._restore(actor, parameters, originals)
            raise
        finally:
            if original_fp32 is not None:
                actor.ppo_actor_fp32 = original_fp32
            for name, parameter in parameters.items():
                parameter.requires_grad_(original_requires[name])
                parameter.grad = None
            actor.train(mode)
        accepted = not reasons and steps > 0
        invalidated = bool(steps)
        if not accepted and originals:
            self._restore(actor, parameters, originals)
            invalidated = True
        self.last_update = int(update)
        self.phase_count += 1
        self.optimized_sequences += sequences if steps > 0 else 0
        before_wait = probe_before['mean_p_wait'] if probe_before is not None else None
        after_wait = probe_after['mean_p_wait'] if probe_after is not None else None
        return dict(
            bc_plan=PLAN, ran=True, accepted=accepted, rejected_reasons=reasons,
            late_only=late_only,
            actor_attempted=bool(steps), memory_invalidated=invalidated,
            changed_parameters=list(originals) if accepted else [],
            snapshot_id=self.snapshot_id, sequence_descriptors=descriptors,
            validation_enabled=True, validation_descriptors=validation_descriptors,
            validation_sequences=len(validation_descriptors),
            baseline=baseline, validation=validation,
            ppo_forward_kl=probe_after['reference_forward_kl'] if probe_after is not None else None,
            mean_p_wait_before=before_wait, mean_p_wait_after=after_wait,
            mean_p_wait_delta=None if after_wait is None else after_wait - before_wait,
            wait_prob_delta=None if after_wait is None else after_wait - before_wait,
            optimizer_steps=steps, trained_sequences=sequences if steps > 0 else 0,
            live_human_sequences=len(live_train_eps),
            live_val_sequences=len(live_val_eps),
            phase_count=self.phase_count, ppo_critic_updated=False, backbone_updated=False,
        )

    @staticmethod
    @torch.no_grad()
    def _restore(actor, parameters, originals):
        for name, original in originals.items():
            parameters[name].copy_(original)
        if originals:
            actor.mark_weights_updated()
