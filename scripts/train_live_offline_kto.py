#!/usr/bin/env python3
"""Anchored Offline KTO / Win-Loss RL fine-tuning directly on real Null's Royale matches.

Uses 3 real-ladder cohorts (zero simulator bias):
  A) High-MMR human winners (human_seat = 1 - own_seat from live_replay_starts_v1)  [positive BC]
  B) Our own real live wins (filtered against opponent AFK / early quit)           [positive BC]
  C) Our own real live losses (bounded KTO negative penalty on non-WAIT plays in
     pre-tower-drop 20s windows & early-rush collapse windows)                     [bounded KTO]

Anchored by:
  - Frozen reference policy pi_ref = best.pt
  - Forward KL lock KL(pi_ref || pi_theta) across all legal decision frames
  - Readout + top temporal block unfreezing only (freeze_actor_readouts)
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cr_rl.client.schema_v4 import SchemaV4 as S
from cr_rl.training.live_awbc import amp, freeze_actor_readouts
from run_nulls_dryrun import build_policy_inference

ACT_DIM = S.ACTIONS  # 2307


def load_human_winner_episodes(live_starts_dir: Path, max_eps: int = 120) -> list[dict]:
    """Load High-MMR human opponent trajectories (human_seat ONLY) from live_replay_starts_v1."""
    mf_path = live_starts_dir / "dataset.manifest.json"
    if not mf_path.is_file():
        return []
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    meta = json.loads((live_starts_dir / manifest["metadata"]).read_text(encoding="utf-8"))
    shards = manifest.get("shards") or []
    replays = meta.get("replays") or []
    seat_ints = int(meta["schema"]["seat_ints"])

    episodes: list[dict] = []
    for sh in shards:
        r_idx = int(sh["replay_offset"])
        if not (0 <= r_idx < len(replays)):
            continue
        rep = replays[r_idx]
        cohort = str(sh.get("cohort", rep.get("cohort", "live_loss")))
        # Prefer humans who actually defeated our bot (live_loss); also keep strong live_win opponents at lower weight
        ep_weight = 1.0 if cohort == "live_loss" else 0.5
        human_seat = int(sh.get("human_seat", rep.get("human_seat", 1 - int(rep.get("own_seat", 0)))))
        path = (live_starts_dir / sh["path"]).resolve()
        if not path.is_file():
            continue
        try:
            with np.load(path, allow_pickle=False) as arr:
                obs_all = arr["observations"]
                acts_all = arr["actions"]
                tks_all = arr["ticks"]
                seats_all = arr["seats"]
                has_packed = "packed_masks" in arr
                raw_masks = arr["packed_masks"] if has_packed else arr["masks"]
            rows = np.flatnonzero(seats_all == human_seat)
            if len(rows) < 40:
                continue
            rows = rows[np.argsort(tks_all[rows], kind="stable")]
            raw = obs_all[rows].astype(np.int32, copy=False)
            actions = acts_all[rows].astype(np.int64, copy=False)
            if int((actions > 0).sum()) < 5:
                continue
            masks = (
                np.unpackbits(raw_masks[rows], axis=1)[:, :ACT_DIM].astype(bool)
                if has_packed else raw_masks[rows].astype(bool)
            )
            if raw.shape != (len(rows), seat_ints) or masks.shape != (len(rows), ACT_DIM):
                continue
            if not masks[np.arange(len(rows)), actions].all():
                continue
            keep = masks.sum(-1) > 1
            if not keep.any():
                continue
            pos_w = np.where(keep, ep_weight, 0.0).astype(np.float32)
            episodes.append(
                dict(
                    kind="human_pos",
                    name=f"human_{r_idx}_{cohort}",
                    raw_obs=raw,
                    legal_masks=masks,
                    actions=actions,
                    pos_weights=pos_w,
                    neg_weights=np.zeros(len(rows), dtype=np.float32),
                    kl_mask=keep,
                )
            )
            if len(episodes) >= max_eps:
                break
        except Exception:
            continue
    return episodes


def _extract_tower_drop_ticks(events_path: Path) -> tuple[list[int], int]:
    """Return (own_tower_drop_ticks, max_tick) from events.jsonl."""
    prev_own_alive: int | None = None
    drops: list[int] = []
    max_tick = 0
    for ln in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            e = json.loads(ln)
        except Exception:
            continue
        if e.get("event") != "decision":
            continue
        tk = int(e.get("tick", 0))
        if tk > max_tick:
            max_tick = tk
        thp = e.get("tower_hp")
        own_seat = e.get("own_seat")
        if isinstance(thp, list) and len(thp) >= 12 and own_seat in (0, 1):
            # tower_hp has 6 values per seat (2 king + 4 princess/side or seat0[0:6] / seat1[6:12])
            own_slice = thp[0:6] if own_seat == 0 else thp[6:12]
            alive = sum(1 for v in own_slice if v and v > 0)
            if prev_own_alive is not None and alive < prev_own_alive:
                drops.append(tk)
            prev_own_alive = alive
    return drops, max_tick


def load_own_live_episodes(
    nulls_live_dir: Path,
    *,
    max_wins: int = 80,
    max_losses: int = 120,
    min_run_prefix: str = "play_20261128_",
) -> tuple[list[dict], list[dict]]:
    """Load our own recent live wins (positive) and losses (bounded KTO negative)."""
    wins: list[dict] = []
    losses: list[dict] = []

    runs = sorted(
        [
            d for d in nulls_live_dir.iterdir()
            if d.is_dir() and d.name.startswith("play_") and d.name >= min_run_prefix
            and (d / "result.json").is_file() and (d / "events.jsonl").is_file()
            and (d / "diagnostics").is_dir()
        ],
        key=lambda p: p.name,
        reverse=True,  # prioritize most recent matches
    )

    for r in runs:
        if len(wins) >= max_wins and len(losses) >= max_losses:
            break
        try:
            res = json.loads((r / "result.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        outcome = str(res.get("outcome", "")).lower()
        if outcome not in ("win", "loss"):
            continue
        if outcome == "win" and len(wins) >= max_wins:
            continue
        if outcome == "loss" and len(losses) >= max_losses:
            continue

        gz_files = sorted((r / "diagnostics").glob("frames_*.jsonl.gz"))
        if not gz_files:
            continue

        obs_list = []
        mask_list = []
        act_list = []
        tick_list = []
        reason_list = []
        valid_game = True
        for gz in gz_files:
            try:
                with gzip.open(gz, "rt", encoding="utf-8") as f:
                    for ln in f:
                        if not ln.strip():
                            continue
                        row = json.loads(ln)
                        obs = row.get("obs")
                        leg = row.get("legal_actions")
                        act = row.get("action")
                        if obs is None or leg is None or act is None or len(obs) != S.SEAT_INTS:
                            continue
                        m = np.zeros(ACT_DIM, dtype=bool)
                        m[leg] = True
                        act_i = int(act)
                        if not (0 <= act_i < ACT_DIM) or not m[act_i]:
                            continue
                        obs_list.append(obs)
                        mask_list.append(m)
                        act_list.append(act_i)
                        tick_list.append(int(row.get("tick", 0)))
                        reason_list.append(str(row.get("reason", "")))
            except Exception:
                valid_game = False
                break

        if not valid_game or len(obs_list) < 40:
            continue

        raw = np.asarray(obs_list, dtype=np.int32)
        masks = np.asarray(mask_list, dtype=bool)
        actions = np.asarray(act_list, dtype=np.int64)
        ticks = np.asarray(tick_list, dtype=np.int64)
        is_decision = np.asarray([rs in ("policy_wait", "action_ready") for rs in reason_list], dtype=bool)
        keep = is_decision & (masks.sum(-1) > 1)
        n_plays = int(((actions > 0) & keep).sum())
        if n_plays < 4 or not keep.any():
            continue

        if outcome == "win":
            # Filter out opponent early-quit / trivial wins (< 65s or < 6 plays)
            if int(ticks[-1]) < 1300 or n_plays < 6:
                continue
            pos_w = np.where(keep, 0.65, 0.0).astype(np.float32)
            wins.append(
                dict(
                    kind="own_win",
                    name=r.name,
                    raw_obs=raw,
                    legal_masks=masks,
                    actions=actions,
                    pos_weights=pos_w,
                    neg_weights=np.zeros(len(actions), dtype=np.float32),
                    kl_mask=keep,
                )
            )
        else:
            drops, max_tk = _extract_tower_drop_ticks(r / "events.jsonl")
            if max_tk <= 0:
                max_tk = int(ticks[-1])
            is_rushed = max_tk <= 1900  # <= 95s quick defeat / 3-crown rush
            neg_w = np.zeros(len(actions), dtype=np.float32)
            for i in range(len(actions)):
                if not keep[i] or actions[i] <= 0:
                    continue  # NEVER penalize WAIT
                tk = int(ticks[i])
                w = 0.15  # mild baseline on loss plays
                # Strong negative credit on plays within 20s before losing a tower
                for dtk in drops:
                    dt = dtk - tk
                    if 0 <= dt <= 400:
                        w = max(w, 0.5 + 0.5 * (1.0 - dt / 400.0))
                # Strong negative credit on opening plays (t <= 25s) in quick-rush defeats
                if is_rushed and tk <= 500:
                    w = max(w, 0.85)
                # Final 20s before defeat
                dt_end = max_tk - tk
                if 0 <= dt_end <= 400:
                    w = max(w, 0.65)
                neg_w[i] = w

            if float(neg_w.sum()) <= 0.0:
                continue
            losses.append(
                dict(
                    kind="own_loss",
                    name=r.name,
                    raw_obs=raw,
                    legal_masks=masks,
                    actions=actions,
                    pos_weights=np.zeros(len(actions), dtype=np.float32),
                    neg_weights=neg_w,
                    kl_mask=keep,
                )
            )

    return wins, losses


def run_episode_losses(
    actor,
    ref_actor,
    adapter,
    ep: dict,
    device: str,
    precision: str,
    *,
    beta: float,
    neg_coef: float,
    kl_coef: float,
    chunk: int = 32,
    train: bool = True,
) -> dict[str, float]:
    """Causal chunked sequence forward with bounded KTO + forward KL lock."""
    raw_all = ep["raw_obs"]
    masks_all = ep["legal_masks"]
    acts_all = ep["actions"]
    pos_w_all = ep["pos_weights"]
    neg_w_all = ep["neg_weights"]
    kl_m_all = ep["kl_mask"]
    n_steps = len(acts_all)
    hands_idx = list(adapter.schema.header["hand_card"])

    total_pos_w = float(pos_w_all.sum())
    total_neg_w = float(neg_w_all.sum())
    total_kl_n = float(kl_m_all.sum())
    if total_kl_n <= 0:
        return dict(loss=0.0, pos=0.0, neg=0.0, kl=0.0)

    state = None
    ref_state = None
    acc_pos = 0.0
    acc_neg = 0.0
    acc_kl = 0.0
    acc_loss = 0.0

    for start in range(0, n_steps, chunk):
        span = slice(start, start + chunk)
        leg = masks_all[None, span]
        if "cached_header" in ep:
            header = ep["cached_header"][None, span]
            entities = ep["cached_entities"][None, span]
            ent_mask = ep["cached_ent_mask"][None, span]
            hc_np = ep["cached_hand_cards"][None, span]
        else:
            raw = raw_all[None, span]
            header, entities, ent_mask = adapter(raw)
            hc_np = raw[..., hands_idx]
        h_t = torch.as_tensor(header, device=device)
        e_t = torch.as_tensor(entities, device=device)
        m_t = torch.as_tensor(ent_mask, device=device)
        l_t = torch.as_tensor(leg, device=device)
        hc_t = torch.as_tensor(hc_np, device=device)

        with torch.no_grad(), amp(device, precision):
            ref_logp, _, ref_state = ref_actor.forward_state(
                h_t, e_t, m_t, l_t, hand_card_ids=hc_t, state=ref_state, compute_value=False
            )
            ref_state = ref_actor.detach_state(ref_state)
            ref_lp = ref_logp[0].float()

        with amp(device, precision):
            logp, _, state = actor.forward_state(
                h_t, e_t, m_t, l_t, hand_card_ids=hc_t, state=state, compute_value=False
            )
            state = actor.detach_state(state)
            lp = logp[0].float()

        acts_t = torch.as_tensor(acts_all[span], dtype=torch.long, device=device)
        pos_w_t = torch.as_tensor(pos_w_all[span], dtype=torch.float32, device=device)
        neg_w_t = torch.as_tensor(neg_w_all[span], dtype=torch.float32, device=device)
        kl_m_t = torch.as_tensor(kl_m_all[span], dtype=torch.float32, device=device)

        # Count legal card slots per frame: lock P(WAIT) when >=2 cards are playable,
        # while still allowing solo empty-Rage frames (1 legal slot) to push back to WAIT.
        multi_slot = (
            l_t[0, :, 1 : 1 + 4 * 576].reshape(-1, 4, 576).any(dim=-1).sum(dim=-1) >= 2
        )

        # Forward KL(pi_ref || pi_theta) over legal actions + explicit binary WAIT lock on multi-slot frames
        ref_p = torch.where(l_t[0], ref_lp.exp(), torch.zeros_like(ref_lp))
        kl_per_frame = (ref_p * (ref_lp - lp).clamp(-20.0, 20.0)).sum(dim=-1)
        p_w = lp[:, 0].exp().clamp(1e-6, 1.0 - 1e-6)
        ref_p_w = ref_lp[:, 0].exp().clamp(1e-6, 1.0 - 1e-6)
        wait_bin_kl = (
            ref_p_w * (ref_p_w.log() - p_w.log())
            + (1.0 - ref_p_w) * ((1.0 - ref_p_w).log() - (1.0 - p_w).log())
        )
        wait_lock_mask = kl_m_t * multi_slot.float()
        kl_term = (kl_per_frame * kl_m_t + 12.0 * wait_bin_kl * wait_lock_mask).sum() / max(1.0, total_kl_n)

        chunk_loss = kl_coef * kl_term

        if total_pos_w > 0.0 and float(pos_w_t.sum()) > 0.0:
            # On own_win / human_pos, slightly downweight WAIT frames (0.35) vs PLAY frames (1.0)
            # so positive BC doesn't over-inflate WAIT on top of 89% natural WAIT frequency
            play_boost = torch.where(acts_t > 0, torch.ones_like(pos_w_t), torch.full_like(pos_w_t, 0.45))
            eff_pos_w = pos_w_t * play_boost
            chosen_lp = lp.gather(-1, acts_t.unsqueeze(-1)).squeeze(-1)
            pos_term = -(eff_pos_w * chosen_lp).sum() / total_pos_w
            chunk_loss = chunk_loss + pos_term
            acc_pos += float(pos_term.detach().item())

        if total_neg_w > 0.0 and float(neg_w_t.sum()) > 0.0:
            chosen_lp = lp.gather(-1, acts_t.unsqueeze(-1)).squeeze(-1)
            ref_chosen_lp = ref_lp.gather(-1, acts_t.unsqueeze(-1)).squeeze(-1)
            # Conditional play log-prob on multi-slot frames so penalizing a bad card shifts mass
            # to OTHER playable cards instead of inflating WAIT!
            log_play_mass = torch.log((1.0 - lp[:, 0].exp()).clamp_min(1e-6))
            ref_log_play_mass = torch.log((1.0 - ref_lp[:, 0].exp()).clamp_min(1e-6))
            eff_lp = torch.where(multi_slot, chosen_lp - log_play_mass, chosen_lp)
            eff_ref_lp = torch.where(multi_slot, ref_chosen_lp - ref_log_play_mass, ref_chosen_lp)
            log_ratio = (eff_lp - eff_ref_lp).clamp(-10.0, 10.0)
            # Bounded KTO negative loss: -log(sigmoid(-beta * log_ratio))
            kto_neg = F.softplus(beta * log_ratio)
            neg_term = (neg_w_t * kto_neg).sum() / total_neg_w
            chunk_loss = chunk_loss + neg_coef * neg_term
            acc_neg += float(neg_term.detach().item())

        acc_kl += float(kl_term.detach().item())
        acc_loss += float(chunk_loss.detach().item())

        if train and chunk_loss.requires_grad:
            chunk_loss.backward()

    return dict(loss=acc_loss, pos=acc_pos, neg=acc_neg, kl=acc_kl)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=Path, default=ROOT / "artifacts/ppo_prep_20261113/best.pt")
    ap.add_argument("--live-starts", type=Path, default=ROOT / "artifacts/live_replay_starts_v1")
    ap.add_argument("--nulls-live", type=Path, default=ROOT / "artifacts/nulls_live")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/live_kto/live_kto_v1.pt")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--neg-coef", type=float, default=0.35)
    ap.add_argument("--kl-coef", type=float, default=0.10)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-wins", type=int, default=80)
    ap.add_argument("--max-losses", type=int, default=120)
    ap.add_argument("--min-run-prefix", type=str, default="play_20261128_")
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"[1/4] Loading datasets...", flush=True)
    human_eps = load_human_winner_episodes(args.live_starts, max_eps=120)
    win_eps, loss_eps = load_own_live_episodes(
        args.nulls_live,
        max_wins=args.max_wins,
        max_losses=args.max_losses,
        min_run_prefix=args.min_run_prefix,
    )
    print(
        f"  Loaded: human_pos={len(human_eps)}, own_win={len(win_eps)}, own_loss={len(loss_eps)} "
        f"(elapsed {time.time() - t0:.1f}s)",
        flush=True,
    )
    if not human_eps and not win_eps:
        raise RuntimeError("No positive live episodes found!")

    # Balance epochs: upsample human winners 2x so High-MMR humans anchor positive signal
    train_pool = human_eps + human_eps + win_eps + loss_eps
    print(f"  Epoch pool size: {len(train_pool)} episodes", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = "bf16" if (device == "cuda" and torch.cuda.is_bf16_supported()) else "fp16"

    print(f"[2/4] Loading base checkpoint {args.base_ckpt} on {device} ({precision})...", flush=True)
    base_ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    actor, infer, _ = build_policy_inference(base_ckpt, device, compute_value=False, precision=precision)
    adapter = infer.adapter
    ref_actor = copy.deepcopy(actor).eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    actor.eval()  # Disable dropout; gradients still flow through unfrozen layers
    freeze_actor_readouts(actor)
    # Also unfreeze the top temporal transformer block (e.g. temporal.blocks.3)
    block_ids = sorted(
        {
            int(n.split(".")[2])
            for n, _ in actor.named_parameters()
            if n.startswith("temporal.blocks.") and len(n.split(".")) > 2 and n.split(".")[2].isdigit()
        }
    )
    if block_ids:
        top_prefix = f"temporal.blocks.{block_ids[-1]}."
        for n, p in actor.named_parameters():
            if n.startswith(top_prefix):
                p.requires_grad_(True)
    trainable = [p for p in actor.parameters() if p.requires_grad]
    n_train_params = sum(p.numel() for p in trainable)
    n_total_params = sum(p.numel() for p in actor.parameters())
    print(
        f"  Trainable params: {n_train_params/1e6:.2f}M / {n_total_params/1e6:.2f}M "
        f"(readouts + temporal.blocks.-1)",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)

    def _save_ckpt(path: Path, cur_ep: int, cur_kl: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        out_ckpt = dict(base_ckpt)
        out_ckpt["model"] = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
            for k, v in actor.state_dict().items()
        }
        out_ckpt["live_kto_meta"] = dict(
            base=str(args.base_ckpt),
            human_pos=len(human_eps),
            own_win=len(win_eps),
            own_loss=len(loss_eps),
            epochs=cur_ep,
            lr=args.lr,
            beta=args.beta,
            neg_coef=args.neg_coef,
            kl_coef=args.kl_coef,
            final_kl=cur_kl,
            elapsed_s=round(time.time() - t0, 1),
        )
        torch.save(out_ckpt, path)

    print(
        f"[3/4] Training Anchored Offline KTO for {args.epochs} epochs "
        f"(lr={args.lr}, beta={args.beta}, neg_coef={args.neg_coef}, kl_coef={args.kl_coef})...",
        flush=True,
    )
    opt.zero_grad(set_to_none=True)
    step_count = 0
    for ep_idx in range(1, args.epochs + 1):
        random.shuffle(train_pool)
        sum_pos, n_pos = 0.0, 0
        sum_neg, n_neg = 0.0, 0
        sum_kl, n_all = 0.0, 0
        ep_t0 = time.time()
        for i, ep in enumerate(train_pool, 1):
            stats = run_episode_losses(
                actor,
                ref_actor,
                adapter,
                ep,
                device,
                precision,
                beta=args.beta,
                neg_coef=args.neg_coef,
                kl_coef=args.kl_coef,
                chunk=128,
                train=True,
            )
            sum_kl += stats["kl"]
            n_all += 1
            if ep["kind"] in ("human_pos", "own_win"):
                sum_pos += stats["pos"]
                n_pos += 1
            else:
                sum_neg += stats["neg"]
                n_neg += 1

            if i % args.grad_accum == 0 or i == len(train_pool):
                # Scale accumulated grads by 1/grad_accum
                scale = float(args.grad_accum if i % args.grad_accum == 0 else (i % args.grad_accum))
                for p in trainable:
                    if p.grad is not None:
                        p.grad.div_(scale)
                torch.nn.utils.clip_grad_norm_(trainable, 0.5)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step_count += 1

            if i % 60 == 0 or i == len(train_pool):
                print(
                    f"  [E{ep_idx} {i:3d}/{len(train_pool)}] steps={step_count:3d} "
                    f"pos_ce={sum_pos/max(1,n_pos):.4f} neg_kto={sum_neg/max(1,n_neg):.4f} "
                    f"kl={sum_kl/max(1,n_all):.5f} ({time.time()-ep_t0:.1f}s)",
                    flush=True,
                )
        ep_out = args.out.with_name(f"{args.out.stem}_e{ep_idx}{args.out.suffix}")
        _save_ckpt(ep_out, ep_idx, sum_kl / max(1, n_all))
        print(f"  [saved epoch checkpoint -> {ep_out}]", flush=True)

    print(f"[4/4] Saving {args.out}...", flush=True)
    _save_ckpt(args.out, args.epochs, sum_kl / max(1, n_all))
    print(f"DONE -> {args.out} (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
