"""Fixed-deck paired evaluation of explicit-state and legacy frozen policies.

Every physical 0.4s decision advances v3 memory, including forced WAITs. No
tactical priors, timing calibration, or WAIT bias are added. Successful-play
cost metrics come from the existing native replay parity audit, not requests.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.evaluation.cohort import paired_match_specs
from cr_rl.models import ActorCritic, ActorPolicy, ModelConfig
from cr_rl.models.policy import spatial_features
from cr_rl.models.state_policy import StateActorCritic, slice_memory, state_model_from_checkpoint
from cr_rl.training.persistence import atomic_json, file_sha256


DECISION_TICKS = 8
DECISION_SECONDS = .4


def latency_summary(seconds, *, budget_seconds=DECISION_SECONDS):
    values = np.asarray(seconds, dtype=np.float64)
    if not len(values):
        return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None,
                "max_ms": None, "budget_ms": 1000*budget_seconds, "violations": 0}
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid inference latency sample")
    return {"count": len(values), "p50_ms": float(np.quantile(values,.5)*1000),
            "p95_ms": float(np.quantile(values,.95)*1000),
            "p99_ms": float(np.quantile(values,.99)*1000), "max_ms": float(values.max()*1000),
            "budget_ms": budget_seconds*1000, "violations": int((values > budget_seconds).sum())}


def check_policy_compatibility(a, b):
    # Temporal width, layer count and window size intentionally may differ.
    fields = ("header_dim", "entity_feature_dim", "action_count", "vocab_size",
              "header_fields", "entity_fields")
    for name in fields:
        left, right = getattr(a,name), getattr(b,name)
        if name.endswith("fields"):
            left, right = tuple(left), tuple(right)
        if left != right:
            raise ValueError(f"Frozen policy observation/action contract differs: {name}")


def _restore_buffers(model, device):
    grid=torch.arange(576,device=device)
    xy=torch.stack(((grid%18+.5)/18,(grid//18+.5)/32),-1)
    model.tile_grid_features=spatial_features(xy,model.cfg.entity_dim)
    if hasattr(model.frame,"flag_bits"):
        model.frame.flag_bits=torch.arange(16,device=device)


def load_frozen_policy(path, device, placement_decoder=None):
    # The parent file also contains Adam/other tensors. mmap and a meta factory
    # avoid building duplicate CPU parameters or loading the optimizer.
    if not hasattr(np,"_core"):
        sys.modules.setdefault("numpy._core",np.core)
        sys.modules.setdefault("numpy._core.multiarray",np.core.multiarray)
        sys.modules.setdefault("numpy._core.numeric",np.core.numeric)
    from cr_rl.checkpoint_io import load_checkpoint, resolve_checkpoint_path
    path = resolve_checkpoint_path(path)
    checkpoint = load_checkpoint(path, map_location="cpu", mmap=True)
    version=checkpoint.get("model_architecture_version")
    info={"architecture":version,"optimizer_steps":checkpoint.get("optimizer_steps"),
          "checkpoint_calibration":checkpoint.get("calibration"),
          "decision_ticks":checkpoint.get("decision_ticks",5 if version==2 else None),
          "priors_disabled":True,"calibration_applied":False,"wait_logit_bias":0.}
    if version==3:
        if checkpoint.get("decision_ticks")!=DECISION_TICKS:
            raise ValueError("State checkpoint was not trained on the required 8tick interval")
        model=state_model_from_checkpoint(checkpoint,device=device)
    elif version==2:
        cfg=ModelConfig(**checkpoint["config"])
        if hasattr(cfg,"without_holding_prior"):
            cfg=cfg.without_holding_prior()
        with torch.device("meta"):
            model=(ActorPolicy if checkpoint.get("policy_only") else ActorCritic)(cfg)
        model.to_empty(device=device)
        _restore_buffers(model,device)
        model.load_state_dict(checkpoint["model"],strict=True)
    else:
        raise ValueError("Only architecture-v2 and architecture-v3 checkpoints are supported")
    if placement_decoder is not None:
        if version != 3:
            raise ValueError("Learned placement decoder requires architecture-v3")
        from cr_rl.models.learned_placement import attach_learned_placement
        placement_decoder = resolve_checkpoint_path(placement_decoder)
        payload = load_checkpoint(placement_decoder, map_location="cpu", mmap=True)
        attach_learned_placement(model, payload, source_checkpoint_sha256=file_sha256(path))
        info["placement_decoder_sha256"] = file_sha256(placement_decoder)
        info["placement_definition"] = model.learned_placement.get_extra_state()
        del payload
    model.eval()
    if getattr(model,"holding_prior",None) is not None:
        raise ValueError("Evaluation must not use a tactical holding prior")
    model.holding_prior = None
    if not all(torch.isfinite(parameter).all().item() for parameter in model.parameters()):
        raise FloatingPointError("Frozen policy has nonfinite parameters")
    info["parameters"]=sum(parameter.numel() for parameter in model.parameters())
    info["context_len"]=model.cfg.context_len if version==2 else None
    info["grid_migration_limitation"]=(
        "Legacy BC is evaluated on 0.4s states instead of its original 0.25s grid; "
        "its context covers a different physical duration. This is not an unchanged-distribution comparison."
        if version==2 and info["decision_ticks"]!=DECISION_TICKS else None)
    del checkpoint
    gc.collect()
    return model,info


class PolicyStream:
    """One policy, one episode, one seat; never share mutable recurrent memory."""
    def __init__(self, model, adapter, device, *, precision="fp16", sampling_seed=0,
                 action_mode="sample"):
        self.model=model
        self.adapter=adapter
        self.device=torch.device(device)
        self.precision=precision
        self.action_mode=action_mode
        self.state=None
        self.history=deque(maxlen=model.cfg.context_len)
        self.decisions=0
        self.sampling_seed=int(sampling_seed)
        self.rng=np.random.default_rng(self.sampling_seed)
        self.generator=torch.Generator(device=self.device)
        self.generator.manual_seed(self.sampling_seed)

    def reset(self):
        self.state=None
        self.history.clear()
        self.decisions=0

    def autocast(self):
        if self.precision in ("fp16", "bf16"):
            if self.device.type!="cuda":
                raise ValueError(f"{self.precision.upper()} online evaluation requires CUDA; CPU mocks use fp32")
            return torch.autocast("cuda",dtype=torch.bfloat16 if self.precision=="bf16" else torch.float16)
        return nullcontext()

    @torch.inference_mode()
    def sample(self, raw, legal):
        if self.device.type=="cuda":
            torch.cuda.synchronize(self.device)
        started=time.perf_counter()
        schema=self.adapter.schema
        # No early return for only-WAIT masks: all physical frames advance memory.
        if isinstance(self.model,StateActorCritic) or getattr(self.model,"architecture_version",None)==3:
            header,entities,mask=self.adapter(np.asarray(raw)[None])
            tensors=[torch.as_tensor(value,device=self.device) for value in (header,entities,mask)]
            hand=torch.as_tensor(np.array(raw[list(schema.header["hand_card"])],copy=True)[None],device=self.device)
            legal_tensor=torch.as_tensor(np.array(legal,copy=True)[None],device=self.device,dtype=torch.bool)
            with self.autocast():
                if self.state is None:
                    self.state=self.model.initial_state(1,device=self.device)
                logp,_,self.state=self.model.step(*tensors,legal_tensor,state=self.state,
                    hand_card_ids=hand,compute_value=False)
        else:
            self.history.append(np.array(raw,copy=True))
            length=self.model.cfg.context_len
            windows=np.zeros((1,length,schema.seat_ints),dtype=np.int32)
            windows[0,-len(self.history):]=np.stack(self.history)
            time_mask=np.zeros((1,length),dtype=bool)
            time_mask[0,-len(self.history):]=True
            header,entities,mask=self.adapter(windows)
            tensor=lambda value:torch.as_tensor(value,device=self.device)
            hands=tensor(np.array(raw[list(schema.header["hand_card"])],copy=True)[None])
            decks=tensor(np.array(raw[list(schema.header["deck"])],copy=True)[None])
            seen=tensor(np.array(raw[list(schema.header["enemy_seen"])],copy=True)[None])
            with self.autocast():
                logp,_=self.model(tensor(header),tensor(entities),tensor(mask),
                    tensor(np.array(legal,copy=True)[None]).bool(),tensor(time_mask),
                    hand_card_ids=hands,deck_card_ids=decks,enemy_seen_card_ids=seen,compute_value=False)
        if not torch.isfinite(logp).all():
            raise FloatingPointError("Nonfinite frozen-policy log probabilities")
        if self.action_mode == "argmax":
            mask = torch.as_tensor(legal, device=self.device, dtype=torch.bool)
            masked_1d = logp.reshape(-1).float().masked_fill(~mask, -torch.inf)
            wait_lp = masked_1d[0]
            non_wait_lp = torch.logsumexp(masked_1d[1:], dim=-1)
            if bool(mask[0]) and float(wait_lp.item()) >= float(non_wait_lp.item()):
                action = 0
            else:
                slot_tiles = masked_1d[1:2305].reshape(4, 576)
                slot_lp = torch.logsumexp(slot_tiles, dim=-1)
                abil_lp = masked_1d[2305:]
                choice = int(torch.cat((slot_lp, abil_lp), dim=-1).argmax(dim=-1).item())
                if choice < 4:
                    action = 1 + choice * 576 + int(slot_tiles[choice].argmax(dim=-1).item())
                else:
                    action = 2305 + (choice - 4)
        elif self.action_mode == "factorized_sample":
            mask = torch.as_tensor(legal, device=self.device, dtype=torch.bool)
            masked_1d = logp.reshape(-1).float().masked_fill(~mask, -torch.inf)
            slot_tiles = masked_1d[1:2305].reshape(4, 576)
            slot_lp = torch.logsumexp(slot_tiles, dim=-1)
            macro_lp = torch.cat((masked_1d[0:1], slot_lp, masked_1d[2305:]), dim=-1)
            macro_legal = torch.cat(
                (mask[0:1], mask[1:2305].reshape(4, 576).any(dim=-1), mask[2305:]), dim=-1
            )
            p_macro = (
                torch.nan_to_num(macro_lp.exp(), nan=0.0, posinf=0.0, neginf=0.0)
                * macro_legal.float()
            ).cpu().numpy().astype(np.float64, copy=False)
            leg_idx = np.flatnonzero(macro_legal.cpu().numpy())
            if len(leg_idx) == 0:
                raise ValueError("Frozen policy received an all-illegal macro action mask")
            p_leg = p_macro[leg_idx]
            denom = float(p_leg.sum())
            cdf = (
                np.cumsum(p_leg / denom)
                if (denom > 0.0 and np.isfinite(denom))
                else np.cumsum(np.full(len(leg_idx), 1.0 / len(leg_idx), dtype=np.float64))
            )
            pos = int(np.searchsorted(cdf, float(self.rng.random()), side="right"))
            if pos >= len(leg_idx):
                pos = len(leg_idx) - 1
            macro = int(leg_idx[pos])
            if macro == 0:
                action = 0
            elif macro >= 5:
                action = 2305 + (macro - 5)
            else:
                slot = macro - 1
                action = 1 + slot * 576 + int(slot_tiles[slot].argmax(dim=-1).item())
        else:
            probabilities=logp.float().exp()
            action=int(torch.multinomial(probabilities,1,generator=self.generator).cpu().item())
        latency=time.perf_counter()-started
        if not bool(legal[action]):
            raise ValueError("Frozen policy sampled an illegal action")
        self.decisions+=1
        return action,latency


class BatchedPolicyStream:
    """Advance one frozen v3 policy across the active games of a wave.

    Supports `argmax`, `factorized_sample` (A1: 7-way head sample + argmax tile),
    and `sample` (full joint two-stage sample). Per-lane RNGs are keyed by original
    wave lane index so finishing games never perturb remaining lanes' RNG streams.
    """

    def __init__(
        self,
        model,
        adapter,
        device,
        *,
        precision,
        action_mode: str = "argmax",
        lane_seeds=None,
        tile_temperature: float | None = None,
    ):
        if action_mode not in ("argmax", "factorized_sample", "sample"):
            raise ValueError(f"Unsupported batched action_mode: {action_mode!r}")
        self.model = model
        self.adapter = adapter
        self.device = torch.device(device)
        self.precision = precision
        self.action_mode = action_mode
        if tile_temperature is None:
            self.tile_temperature = 0.0 if action_mode == "factorized_sample" else 1.0
        else:
            self.tile_temperature = float(tile_temperature)
        self.state = None
        self.lanes = None
        self.hand_indices = list(adapter.schema.header["hand_card"])
        self.rngs = (
            {i: np.random.default_rng(int(seed)) for i, seed in enumerate(lane_seeds)}
            if lane_seeds is not None
            else {}
        )
        # Dedicated per-lane tile RNG so changing tile_temperature never shifts the macro RNG stream.
        self.tile_rngs = (
            {i: np.random.default_rng(int(seed) + 1_000_003) for i, seed in enumerate(lane_seeds)}
            if lane_seeds is not None
            else {}
        )

    def _lane_rng(self, lane_id: int) -> np.random.Generator:
        rng = self.rngs.get(lane_id)
        if rng is None:
            rng = np.random.default_rng(lane_id)
            self.rngs[lane_id] = rng
        return rng

    def _lane_tile_rng(self, lane_id: int) -> np.random.Generator:
        rng = self.tile_rngs.get(lane_id)
        if rng is None:
            rng = np.random.default_rng(lane_id + 1_000_003)
            self.tile_rngs[lane_id] = rng
        return rng

    @torch.inference_mode()
    def sample(self, raw, legal, lanes):
        started = time.perf_counter()
        # Games in a wave only leave the active set. Keep the same batched
        # memory between decisions and compact it only after a game ends.
        if self.lanes is not None and len(lanes) != len(self.lanes):
            self.state = slice_memory(self.state, np.searchsorted(self.lanes, lanes))
        self.lanes = lanes
        tensors = [torch.as_tensor(value, device=self.device) for value in self.adapter(raw)]
        hands = torch.as_tensor(raw[:, self.hand_indices], device=self.device)
        mask = torch.as_tensor(legal, device=self.device, dtype=torch.bool)
        near_full = None
        u_macro = None
        u_tile = None
        eff_tile_mode = "argmax" if self.tile_temperature <= 0.0 else "sample"
        if self.action_mode in ("factorized_sample", "sample"):
            u_macro = np.array([self._lane_rng(int(l)).random() for l in lanes], dtype=np.float64)
            if eff_tile_mode == "sample":
                u_tile = np.array([self._lane_tile_rng(int(l)).random() for l in lanes], dtype=np.float64)
        with torch.autocast(
            self.device.type,
            dtype=torch.bfloat16 if self.precision == "bf16" else torch.float16,
            enabled=self.precision in ("fp16", "bf16"),
        ):
            if self.state is None:
                self.state = self.model.initial_state(len(lanes), device=self.device)
            if self.action_mode == "argmax" and hasattr(self.model, "step_argmax_fast"):
                actions_t, self.state = self.model.step_argmax_fast(
                    *tensors, mask, state=self.state, hand_card_ids=hands, near_full_elixir=near_full
                )
                actions = actions_t.cpu().numpy().astype(np.int64, copy=False)
                if not legal[np.arange(len(lanes)), actions].all():
                    raise ValueError("Frozen policy selected an illegal action")
                return actions, time.perf_counter() - started
            if self.action_mode in ("factorized_sample", "sample") and hasattr(
                self.model, "step_factorized_sample_fast"
            ):
                actions_t, _logp_t, self.state = self.model.step_factorized_sample_fast(
                    *tensors,
                    mask,
                    state=self.state,
                    hand_card_ids=hands,
                    macro_uniforms=u_macro,
                    tile_mode=eff_tile_mode,
                    tile_uniforms=u_tile,
                    tile_temperature=self.tile_temperature,
                )
                actions = actions_t.cpu().numpy().astype(np.int64, copy=False)
                if not legal[np.arange(len(lanes)), actions].all():
                    raise ValueError("Frozen policy selected an illegal action")
                return actions, time.perf_counter() - started
            logp, _, self.state = self.model.step(
                *tensors, mask, state=self.state, hand_card_ids=hands, compute_value=False
            )
        if not torch.isfinite(logp).all():
            raise FloatingPointError("Nonfinite frozen-policy log probabilities")
        masked = logp.float().masked_fill(~mask, -torch.inf)
        bsz = len(lanes)
        slot_tiles = masked[:, 1:2305].reshape(bsz, 4, 576)
        slot_lp = torch.logsumexp(slot_tiles, dim=-1)
        abil_lp = masked[:, 2305:]
        if self.action_mode == "argmax":
            wait_lp = masked[:, 0:1].clone()
            non_wait_lp = torch.logsumexp(masked[:, 1:], dim=-1, keepdim=True)
            should_play = (~mask[:, 0:1]) | (non_wait_lp > wait_lp)
            play_choice = torch.cat((slot_lp, abil_lp), dim=-1).argmax(dim=-1)
            best_tile_per_slot = slot_tiles.argmax(dim=-1)
            actions_t = torch.zeros(bsz, dtype=torch.long, device=self.device)
            play_rows = should_play.squeeze(-1)
            is_slot = play_rows & (play_choice < 4)
            if is_slot.any():
                sl = play_choice[is_slot]
                tl = best_tile_per_slot[is_slot, sl]
                actions_t[is_slot] = 1 + sl * 576 + tl
            is_abil = play_rows & (play_choice >= 4)
            if is_abil.any():
                actions_t[is_abil] = 2305 + (play_choice[is_abil] - 4)
            actions = actions_t.cpu().numpy()
        else:
            macro_lp = torch.cat((masked[:, 0:1], slot_lp, abil_lp), dim=-1)
            macro_legal = torch.cat(
                (mask[:, 0:1], mask[:, 1:2305].reshape(bsz, 4, 576).any(dim=-1), mask[:, 2305:]), dim=-1
            )
            p_macro = (
                torch.nan_to_num(macro_lp.exp(), nan=0.0, posinf=0.0, neginf=0.0)
                * macro_legal.float()
            ).cpu().numpy().astype(np.float64, copy=False)
            leg_np = macro_legal.cpu().numpy()
            actions = np.zeros(bsz, dtype=np.int64)
            best_tiles_np = slot_tiles.argmax(dim=-1).cpu().numpy()
            for b in range(bsz):
                leg_idx = np.flatnonzero(leg_np[b])
                p_leg = p_macro[b, leg_idx]
                denom = float(p_leg.sum())
                cdf = (
                    np.cumsum(p_leg / denom)
                    if (denom > 0.0 and np.isfinite(denom))
                    else np.cumsum(np.full(len(leg_idx), 1.0 / len(leg_idx), dtype=np.float64))
                )
                pos = int(np.searchsorted(cdf, float(u_macro[b]), side="right"))
                if pos >= len(leg_idx):
                    pos = len(leg_idx) - 1
                macro = int(leg_idx[pos])
                if macro == 0:
                    actions[b] = 0
                elif macro >= 5:
                    actions[b] = 2305 + (macro - 5)
                else:
                    slot = macro - 1
                    if eff_tile_mode == "argmax":
                        actions[b] = 1 + slot * 576 + int(best_tiles_np[b, slot])
                    else:
                        t_leg = legal[b, 1 + slot * 576 : 1 + (slot + 1) * 576]
                        t_idx = np.flatnonzero(t_leg)
                        t_lgt = slot_tiles[b, slot, t_idx].cpu().numpy().astype(np.float64)
                        if abs(self.tile_temperature - 1.0) > 1e-6:
                            t_lgt = t_lgt / self.tile_temperature
                        t_lgt = t_lgt - float(np.max(t_lgt))
                        tp = np.exp(t_lgt)
                        tp = np.nan_to_num(tp, nan=0.0, posinf=0.0, neginf=0.0)
                        td = float(tp.sum())
                        tcdf = (
                            np.cumsum(tp / td)
                            if (td > 0.0 and np.isfinite(td))
                            else np.cumsum(np.full(len(t_idx), 1.0 / len(t_idx), dtype=np.float64))
                        )
                        tpos = int(np.searchsorted(tcdf, float(u_tile[b]), side="right"))
                        if tpos >= len(t_idx):
                            tpos = len(t_idx) - 1
                        actions[b] = 1 + slot * 576 + int(t_idx[tpos])
        if not legal[np.arange(bsz), actions].all():
            raise ValueError("Frozen policy selected an illegal action")
        return actions, time.perf_counter() - started


class BatchedArgmaxStream(BatchedPolicyStream):
    """Backwards-compatible alias for BatchedPolicyStream(action_mode='argmax')."""

    def __init__(self, model, adapter, device, *, precision):
        super().__init__(model, adapter, device, precision=precision, action_mode="argmax")


def new_decision_audit():
    return {"decisions":0,"wait_decisions":0,"forced_wait_decisions":0,
        "card_requests":0,"ability_requests":0,"requested_card_elixir_total":0.,
        "requested_cost_at_least5":0,"full_elixir_wait_legal_seconds":0.,
        "longest_full_elixir_wait_legal_seconds":0.,"illegal_submissions":0,
        "_full_wait_run":0,"_last_card_request":None,"_card_request_gap_steps":0}


def record_decision(audit, raw, legal, action, schema):
    audit["decisions"]+=1
    audit["wait_decisions"]+=int(action==0)
    audit["forced_wait_decisions"]+=int(not np.asarray(legal)[1:].any())
    audit["card_requests"]+=int(0<action<2305)
    audit["ability_requests"]+=int(action>=2305)
    if 0<action<2305:
        previous = audit["_last_card_request"]
        if previous is not None:
            audit["_card_request_gap_steps"] += audit["decisions"] - previous
        audit["_last_card_request"] = audit["decisions"]
        slot=(action-1)//576
        cost=float(raw[schema.header["hand_cost"][slot]])
        audit["requested_card_elixir_total"]+=cost
        audit["requested_cost_at_least5"]+=int(cost>=5)
    full_wait=(action==0 and raw[schema.header["elixir"][0]]>=100000
        and np.asarray(legal)[1:2305].any())
    audit["_full_wait_run"]=audit["_full_wait_run"]+1 if full_wait else 0
    if full_wait:
        audit["full_elixir_wait_legal_seconds"]+=DECISION_SECONDS
        audit["longest_full_elixir_wait_legal_seconds"]=max(
            audit["longest_full_elixir_wait_legal_seconds"],audit["_full_wait_run"]*DECISION_SECONDS)


def finish_decision_audit(audit):
    result={k:v for k,v in audit.items() if not k.startswith("_")}
    count=result["card_requests"]
    result["mean_requested_card_cost"]=result["requested_card_elixir_total"]/count if count else None
    result["mean_card_request_interval_seconds"] = (
        audit["_card_request_gap_steps"] * DECISION_SECONDS / (count - 1) if count > 1 else None)
    result["requested_cost_at_least5_fraction"]=result["requested_cost_at_least5"]/count if count else None
    result["scope"]="Active pre-step decisions; request costs are not confirmed native payments"
    return result


def native_strategy_summary(audit):
    result={}
    for role in ("learner","opponent"):
        plays=sum(game[role]["successful_card_plays"] for game in audit["games"])
        paid=sum(game[role]["paid_card_elixir_total"] for game in audit["games"])
        high=sum(game[role]["core_cost_thresholds"]["5"]["count"] for game in audit["games"])
        if any(not game.get("native_outcome_parity") for game in audit["games"]):
            raise ValueError("Native replay audit failed outcome parity")
        result[role]={"successful_card_plays":plays,
            "mean_paid_elixir_per_successful_card":paid/plays if plays else None,
            "cost_at_least5_fraction":high/plays if plays else None,
            "refused_card_commands":sum(game[role]["refused_card_commands"] for game in audit["games"]),
            "successful_ability_commands":sum(game[role]["successful_ability_commands"] for game in audit["games"])}
    return result


def evaluate_games(model, opponent, infos, league, matchups, args, *, env_factory=None):
    action_mode = getattr(args, "action_mode", "sample")
    opponent_action_mode = getattr(args, "opponent_action_mode", None) or action_mode
    tile_temperature = getattr(args, "tile_temperature", None)
    opponent_tile_temperature = getattr(args, "opponent_tile_temperature", None)
    if opponent_tile_temperature is None and opponent_action_mode == action_mode:
        opponent_tile_temperature = tile_temperature
    batch_argmax = bool(getattr(args, "batch_argmax", False))
    batch_eval = bool(getattr(args, "batch_eval", False))
    use_batched = batch_eval or batch_argmax
    if batch_argmax and (action_mode != "argmax" or opponent_action_mode != "argmax"):
        raise ValueError("--batch-argmax requires argmax selection")
    if use_batched:
        for m in (action_mode, opponent_action_mode):
            if m not in ("argmax", "factorized_sample", "sample"):
                raise ValueError(f"Batched evaluation does not support action_mode={m!r}")
        if not all(isinstance(policy, StateActorCritic) for policy in (model, opponent)):
            raise ValueError("Batched evaluation requires two architecture-v3 policies")
        if args.precision in ("fp16", "bf16") and torch.device(args.device).type != "cuda":
            raise ValueError(f"{args.precision.upper()} online evaluation requires CUDA; CPU mocks use fp32")
    if env_factory is None:
        # Lazy import keeps CPU/unit checks independent of JPype/JVM installation.
        from cr_rl.envs.crforge import CrForgeVector
        env_factory=CrForgeVector
    candidate_latency=[]; opponent_latency=[]; simulator_latency=[]
    simulator_metadata=[]
    for wave_start in range(0,len(matchups),args.envs):
        wave=matchups[wave_start:wave_start+args.envs]
        count=len(wave)
        threads = min(count, max(12, (os.cpu_count() or 12) // 2)) if use_batched else count
        with env_factory(count,threads,independent=True,arena="Arena_L",decision_ticks=DECISION_TICKS) as env:
            env.set_autoreset(False)
            seeds=[row["seed"] for row in wave]
            deck0=[league["decks"][row["deck0"]] for row in wave]
            deck1=[league["decks"][row["deck1"]] for row in wave]
            forms0=[league.get("slots",{}).get(row["deck0"],[0]*8) for row in wave]
            forms1=[league.get("slots",{}).get(row["deck1"],[0]*8) for row in wave]
            towers_map=league.get("towers") or {}
            towers=[(str(towers_map.get(row["deck0"],"King_PrincessTowers")),
                     str(towers_map.get(row["deck1"],"King_PrincessTowers"))) for row in wave] if towers_map else None
            if towers is not None:
                env.reset(seeds,deck0,deck1,forms0,forms1,towers=towers)
            else:
                env.reset(seeds,deck0,deck1,forms0,forms1)
            if hasattr(env,"metadata"):
                metadata_path=args.out/f"simulator_wave_{wave_start:03d}.json"
                atomic_json(metadata_path,{"decision_ticks":DECISION_TICKS,
                    "matchups":wave,"simulator":env.metadata()})
                simulator_metadata.append({"file":metadata_path.name,"sha256":
                    None if getattr(args,'no_file_hashes',False) else file_sha256(metadata_path)})
            schema=env.vector.schema
            adapter=CrForgeObservationAdapter(schema,env.vector.vocabulary_size,entity_bucket=16)
            for cfg in (model.cfg,opponent.cfg):
                if cfg.header_dim!=schema.header_ints or cfg.entity_feature_dim!=schema.entity_ints:
                    raise ValueError("Live simulator schema differs from checkpoint")
                if tuple(cfg.header_fields) and tuple(cfg.header_fields)!=tuple(schema.header_fields):
                    raise ValueError("Live simulator header fields differ from checkpoint")
                if tuple(cfg.entity_fields) and tuple(cfg.entity_fields)!=tuple(schema.entity_fields):
                    raise ValueError("Live simulator entity fields differ from checkpoint")
                if cfg.vocab_size!=env.vector.vocabulary_size:
                    raise ValueError("Live simulator vocabulary differs from checkpoint")
            if wave_start==0 and str(args.device).startswith("cuda"):
                # Warm CUDA/cuBLAS and two-step KDA/GQA kernels before timing live games.
                warm_raw=env.observations[0,0]; warm_legal=env.masks[0,0]
                for warm_policy in (model,opponent):
                    warm_stream=PolicyStream(warm_policy,adapter,args.device,
                        precision=args.precision,sampling_seed=args.sampling_seed,action_mode=action_mode)
                    warm_stream.sample(warm_raw,warm_legal)
                    warm_stream.sample(warm_raw,warm_legal)
                    warm_stream.reset()
                torch.cuda.synchronize(args.device)
            streams=[]
            if use_batched:
                learner_seeds = [
                    args.sampling_seed + match["pair"] * 4 + match["learner_seat"] * 2 + 0
                    for match in wave
                ]
                opponent_seeds = [
                    args.sampling_seed + match["pair"] * 4 + match["learner_seat"] * 2 + 1
                    for match in wave
                ]
                batches = [
                    BatchedPolicyStream(
                        policy,
                        adapter,
                        args.device,
                        precision=args.precision,
                        action_mode=mode_for_role,
                        lane_seeds=seeds_for_role,
                        tile_temperature=temp_for_role,
                    )
                    for policy, mode_for_role, seeds_for_role, temp_for_role in zip(
                        (model, opponent),
                        (action_mode, opponent_action_mode),
                        (learner_seeds, opponent_seeds),
                        (tile_temperature, opponent_tile_temperature),
                    )
                ]
                learner_seats = np.array([match["learner_seat"] for match in wave])
            else:
                for match in wave:
                    pair_streams=[]
                    for seat in (0,1):
                        role=0 if seat==match["learner_seat"] else 1
                        seed=args.sampling_seed+match["pair"]*4+match["learner_seat"]*2+role
                        pair_streams.append(PolicyStream(model if role==0 else opponent,adapter,args.device,
                            precision=args.precision,sampling_seed=seed,
                            action_mode=action_mode if role==0 else opponent_action_mode))
                    streams.append(pair_streams)
            audits = [[new_decision_audit(),new_decision_audit()] for _ in wave]
            active=np.ones(count,dtype=bool)
            for step in range(args.max_decisions):
                actions=np.zeros((count,2),dtype=np.int32)
                lanes = np.flatnonzero(active)
                if use_batched:
                    seats = learner_seats[lanes]
                    for batch, role_seats, latency in zip(
                        batches, (seats, 1 - seats), (candidate_latency, opponent_latency)
                    ):
                        raw = env.observations[lanes, role_seats]
                        legal = env.masks[lanes, role_seats]
                        chosen, seconds = batch.sample(raw, legal, lanes)
                        actions[lanes, role_seats] = chosen
                        latency.extend([seconds] * len(lanes))
                        for row, (lane, seat) in enumerate(zip(lanes, role_seats)):
                            record_decision(audits[lane][seat], raw[row], legal[row], chosen[row], schema)
                else:
                    for i in lanes:
                        for seat in (0,1):
                            raw=env.observations[i,seat]
                            legal=env.masks[i,seat]
                            action,seconds=streams[i][seat].sample(raw,legal)
                            actions[i,seat]=action
                            (candidate_latency if seat==wave[i]["learner_seat"] else opponent_latency).append(seconds)
                            record_decision(audits[i][seat],raw,legal,action,schema)
                started=time.perf_counter()
                if not active.all() and hasattr(env.vector,"step_lanes"):
                    env.actions[:]=actions
                    env.vector.step_lanes(lanes)
                else:
                    env.step(actions)
                simulator_latency.append(time.perf_counter()-started)
                for i in lanes:
                    info=env.vector.info(int(i))
                    for seat in (0,1):
                        audits[i][seat]["illegal_submissions"]+=int(info.get(f"illegal_{seat}",0))
                    if env.dones[i] or info.get("fault") or info.get("truncated"):
                        learner=wave[i]["learner_seat"]
                        illegal=sum(a["illegal_submissions"] for a in audits[i])
                        valid=not info.get("fault") and not info.get("truncated") and not illegal
                        wave[i].update(steps=step+1,valid=bool(valid),info=info,
                            reward=float(env.rewards[i,learner]),decision_ticks=DECISION_TICKS,
                            illegal=illegal,decision_audit={"learner":finish_decision_audit(audits[i][learner]),
                                "opponent":finish_decision_audit(audits[i][1-learner])})
                        if valid and "crowns" in schema.header and "crowns_enemy" in schema.header:
                            terminal = env.observations[i,learner]
                            wave[i]["crown_difference"] = (int(terminal[schema.header["crowns"][0]])
                                - int(terminal[schema.header["crowns_enemy"][0]]))
                        path=args.out/f"match_{wave_start+i:03d}.json"
                        try:
                            path.write_text(env.vector.lanes[i].replay_json(0),encoding="utf-8")
                            wave[i]["replay_sha256"]=(None if getattr(args,'no_file_hashes',False) else file_sha256(path))
                        except Exception as error:
                            wave[i].update(valid=False,reason="native_replay_export_failed",
                                replay_export_error=str(error))
                        active[i]=False
                        if streams:
                            for stream in streams[i]:stream.reset()
                if not active.any():break
                if step%128==0:
                    print(json.dumps({"wave_start":wave_start,"decision":step+1,
                        "remaining":int(active.sum())}),flush=True)
            for i in np.flatnonzero(active):
                wave[i].update(valid=False,reason="decision_limit_unfinished_not_a_draw",
                    steps=args.max_decisions,decision_ticks=DECISION_TICKS,
                    decision_audit={"learner":finish_decision_audit(audits[i][wave[i]["learner_seat"]]),
                        "opponent":finish_decision_audit(audits[i][1-wave[i]["learner_seat"]])})
                if streams:
                    for stream in streams[i]:stream.reset()
    return {"candidate_end_to_end":latency_summary(candidate_latency),
        "opponent_end_to_end":latency_summary(opponent_latency),
        "simulator_vector_step":latency_summary(simulator_latency),
        "simulator_metadata":simulator_metadata,
        "scope":"adapter/history construction, H2D, forward/state update, sampling and CPU action; "
                + ("batched by policy, shared batch latency per active game" if use_batched
                   else "CUDA synchronized, batch1 per independent stream")
                + "; simulator measured separately"}


def summarize_match_panel(valid: list[dict]) -> dict:
    """Compute overall and learner-deck cohort metrics (W/D/L, half-point score, play rates)."""
    def _bucket(rows: list[dict]) -> dict:
        n = len(rows)
        if not n:
            return {
                "games": 0,
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "win_rate": None,
                "score_rate": None,
                "mean_crown_difference": None,
                "learner_mean_card_requests": None,
                "opponent_mean_card_requests": None,
                "learner_zero_play_games": 0,
                "opponent_zero_play_games": 0,
            }
        rews = [float(r["reward"]) for r in rows]
        w = sum(r > 0 for r in rews)
        l = sum(r < 0 for r in rews)
        d = sum(r == 0 for r in rews)
        cds = [float(r["crown_difference"]) for r in rows if "crown_difference" in r]
        l_reqs = [int((r.get("decision_audit") or {}).get("learner", {}).get("card_requests", 0)) for r in rows]
        o_reqs = [int((r.get("decision_audit") or {}).get("opponent", {}).get("card_requests", 0)) for r in rows]
        return {
            "games": n,
            "wins": w,
            "losses": l,
            "draws": d,
            "win_rate": w / n,
            "score_rate": (w + 0.5 * d) / n,
            "mean_crown_difference": float(np.mean(cds)) if cds else None,
            "learner_mean_card_requests": float(np.mean(l_reqs)),
            "opponent_mean_card_requests": float(np.mean(o_reqs)),
            "learner_zero_play_games": sum(x == 0 for x in l_reqs),
            "opponent_zero_play_games": sum(x == 0 for x in o_reqs),
        }

    overall = _bucket(valid)
    request_gaps = [
        (r.get("decision_audit") or {}).get("learner", {}).get("mean_card_request_interval_seconds")
        for r in valid
    ]
    request_gaps = [gap for gap in request_gaps if gap is not None]
    learner_decks = [
        (r, str(r[f"deck{r['learner_seat']}"]))
        for r in valid
    ]
    in_pool = [r for r, dk in learner_decks if not dk.startswith("holdout_")]
    holdout = [r for r, dk in learner_decks if dk.startswith("holdout_")]
    plain_sparky = [r for r, dk in learner_decks if dk == "user_giant_sparky_pump_horde_plain"]
    hero_giant_sparky = [
        r for r, dk in learner_decks
        if dk in (
            "user_giant_sparky_pump_horde_evo_hero_giant",
            "user_giant_sparky_pump_horde_hero_giant",
        )
    ]
    return {
        "win_rate": overall["win_rate"],
        "score_rate": overall["score_rate"],
        "mean_crown_difference": overall["mean_crown_difference"],
        "mean_card_request_interval_seconds": float(np.mean(request_gaps)) if request_gaps else None,
        "learner_mean_card_requests": overall["learner_mean_card_requests"],
        "opponent_mean_card_requests": overall["opponent_mean_card_requests"],
        "learner_zero_play_games": overall["learner_zero_play_games"],
        "opponent_zero_play_games": overall["opponent_zero_play_games"],
        "by_cohort": {
            "in_pool": _bucket(in_pool),
            "holdout": _bucket(holdout),
            "plain_sparky": _bucket(plain_sparky),
            "hero_giant_sparky": _bucket(hero_giant_sparky),
        },
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy",type=Path,required=True)
    parser.add_argument("--policy-placement-decoder",type=Path,
        help="Optional decoder-only candidate, strictly bound to the policy checkpoint SHA")
    parser.add_argument("--opponent",type=Path,required=True)
    parser.add_argument("--decks",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--pairs",type=int,default=4)
    parser.add_argument("--pair-start",type=int,default=0)
    # A single lane is useful for local replay preview: with autoreset disabled,
    # finished lanes must not be stepped again by the vector backend.
    parser.add_argument("--envs",type=int,default=2,
                        help="Parallel games per wave (1, 2 or 4; up to 32 with --batch-eval/--batch-argmax)")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--precision",choices=("fp16","bf16","fp32"),default="fp16")
    parser.add_argument("--max-decisions",type=int,default=1500,
        help="Hard failure after 600 simulated seconds by default; unfinished games are invalid")
    parser.add_argument("--sampling-seed",type=int,default=20261110)
    parser.add_argument("--action-mode", choices=("sample", "argmax", "factorized_sample"), default="sample",
                        help="Action selection for learner (and opponent unless --opponent-action-mode is set)")
    parser.add_argument("--opponent-action-mode", choices=("sample", "argmax", "factorized_sample"), default=None,
                        help="Optional independent action mode for the opponent seat")
    parser.add_argument("--tile-temperature", type=float, default=None,
                        help="Optional tile temperature for learner (0.0 = argmax tile, 1.0 = policy tile sample)")
    parser.add_argument("--opponent-tile-temperature", type=float, default=None,
                        help="Optional tile temperature for opponent seat")
    parser.add_argument("--batch-eval",action="store_true",
                        help="Use batched inference for two v3 policies (supports argmax, factorized_sample, sample)")
    parser.add_argument("--batch-argmax",action="store_true",
                        help="Use batched inference for two v3 policies with --action-mode argmax")
    parser.add_argument("--simulator-seed-base",type=int,default=1000000)
    parser.add_argument("--pairing-seed",type=int,default=20261103)
    parser.add_argument("--native-audit",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--no-file-hashes",action="store_true",
                        help="Skip file digests for periodic evaluation of immutable local snapshots")
    args=parser.parse_args()
    use_batched = bool(args.batch_eval or args.batch_argmax)
    if args.batch_argmax and (args.action_mode != "argmax" or not 1 <= args.envs <= 32):
        parser.error("--batch-argmax requires --action-mode argmax and 1 to 32 environments")
    if args.batch_eval and not 1 <= args.envs <= 32:
        parser.error("--batch-eval requires 1 to 32 environments")
    if not use_batched and args.envs not in (1, 2, 4):
        parser.error("--envs must be 1, 2 or 4 unless --batch-eval or --batch-argmax is enabled")
    if args.no_file_hashes and (args.native_audit or args.policy_placement_decoder):
        parser.error("--no-file-hashes requires --no-native-audit and no decoder override")
    def signature(path):
        stat=path.stat()
        return (stat.st_size,stat.st_mtime_ns,stat.st_ino)
    identity=signature if args.no_file_hashes else file_sha256
    code_id=identity(Path(__file__))
    if args.max_decisions*DECISION_SECONDS<360:
        parser.error("Decision limit must cover at least five minutes plus one-minute margin")
    if args.out.exists() and any(args.out.iterdir()):parser.error("Use a fresh evaluation directory")
    args.out.mkdir(parents=True,exist_ok=True)
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; choose a GPU runtime before evaluation")
    import yaml
    league=yaml.safe_load(args.decks.read_text(encoding="utf-8"))
    matchups=paired_match_specs(list(league["decks"]),args.pairs,args.pair_start,
        simulator_seed_base=args.simulator_seed_base,pairing_seed=args.pairing_seed)
    torch.manual_seed(args.sampling_seed)
    from cr_rl.checkpoint_io import resolve_checkpoint_path
    args.policy = resolve_checkpoint_path(args.policy)
    args.opponent = resolve_checkpoint_path(args.opponent)
    if args.policy_placement_decoder:
        args.policy_placement_decoder = resolve_checkpoint_path(args.policy_placement_decoder)
    started=time.perf_counter()
    policy_id=identity(args.policy)
    opponent_id=identity(args.opponent)
    decoder_sha256=file_sha256(args.policy_placement_decoder) if args.policy_placement_decoder else None
    model,model_info=load_frozen_policy(args.policy,args.device,args.policy_placement_decoder)
    opponent,opponent_info=load_frozen_policy(args.opponent,args.device)
    check_policy_compatibility(model.cfg,opponent.cfg)
    latency=evaluate_games(model,opponent,[model_info,opponent_info],league,matchups,args)
    valid=[row for row in matchups if row.get("valid")]
    rewards=[row["reward"] for row in valid]
    panel_metrics = summarize_match_panel(valid)
    protocol_version = {
        "factorized_sample": "v2_factorized_a1",
        "argmax": "v1_argmax",
        "sample": "v1_sample",
    }[args.action_mode]
    sampling_protocol = {
        "argmax": "WAIT vs total-PLAY argmax in each seat (no forced-elixir override)",
        "factorized_sample": "Dual-sided A1: 7-way legal head sample + argmax legal tile; fixed per-game/role RNG",
        "sample": "Independent per-game/role RNG; stable across wave sizes",
    }[args.action_mode]
    if policy_id!=identity(args.policy) or opponent_id!=identity(args.opponent):
        raise ValueError("Checkpoint changed during frozen evaluation")
    if args.policy_placement_decoder and decoder_sha256 != file_sha256(args.policy_placement_decoder):
        raise ValueError("Learned placement decoder changed during frozen evaluation")
    if code_id!=identity(Path(__file__)):
        raise ValueError("Evaluation implementation changed during frozen evaluation")
    result={"policy_sha256":None if args.no_file_hashes else policy_id,
        "opponent_sha256":None if args.no_file_hashes else opponent_id,
        "deck_pool_sha256":None if args.no_file_hashes else file_sha256(args.decks),
        "evaluation_code_sha256":None if args.no_file_hashes else code_id,
        "policy":model_info,"opponent":opponent_info,"decision_ticks":DECISION_TICKS,
        "pair_count":args.pairs,"pair_start":args.pair_start,"pairing_seed":args.pairing_seed,
        "simulator_seed_base":args.simulator_seed_base,"sampling_seed":args.sampling_seed,
        "protocol_version":protocol_version,
        "action_mode":args.action_mode,
        "opponent_action_mode":args.opponent_action_mode or args.action_mode,
        "tile_temperature":args.tile_temperature,
        "opponent_tile_temperature":args.opponent_tile_temperature,
        "batch_eval":use_batched,"batch_argmax":args.batch_argmax,
        "sampling_protocol":sampling_protocol,
        "protocol":"Fixed physical decks and seeds, paired policy-seat swap",
        **panel_metrics,
        "envs":args.envs,"precision":args.precision,"max_decisions":args.max_decisions,
        "games":len(valid),"invalid_games":len(matchups)-len(valid),
        "fault_games":sum(bool(row.get("info",{}).get("fault")) for row in matchups),
        "illegal_submissions":sum(row.get("illegal",0) for row in matchups),
        "wins":sum(r>0 for r in rewards),"losses":sum(r<0 for r in rewards),"draws":sum(r==0 for r in rewards),
        "matchups":matchups,"latency":latency,
        "candidate_inference_budget_passed":latency["candidate_end_to_end"]["violations"]==0,
        "seconds":time.perf_counter()-started,
        "limitation":"Small fixed paired evaluation; neither loss nor this score establishes convergence"}
    evaluation=args.out/"evaluation.json"
    atomic_json(evaluation,result)
    if len(valid)!=len(matchups):
        raise RuntimeError("Evaluation has unfinished, truncated, illegal or faulted matches")
    if not result["candidate_inference_budget_passed"]:
        raise RuntimeError("Candidate exceeded the required 400ms decision budget; evidence was saved")
    summary={"evaluation":str(evaluation),"evaluation_sha256":None if args.no_file_hashes else file_sha256(evaluation),
        "native_audited":False,"latency":latency,"games":len(valid),
        "wins":result["wins"],"losses":result["losses"],"draws":result["draws"],
        "protocol_version":protocol_version,"action_mode":args.action_mode,
        "opponent_action_mode":args.opponent_action_mode or args.action_mode,
        "tile_temperature":args.tile_temperature,
        "opponent_tile_temperature":args.opponent_tile_temperature,
        **panel_metrics}
    if args.native_audit:
        audit_path=args.out/"execution_audit.json"
        command=[sys.executable,str(Path(__file__).with_name("audit_policy_replays.py")),
            "--evaluation",str(evaluation.resolve()),"--out",str(audit_path.resolve())]
        with (args.out/"native_audit.log").open("w",encoding="utf-8") as output:
            subprocess.run(command,cwd=Path(__file__).resolve().parents[1],
                stdout=output,stderr=subprocess.STDOUT,check=True)
        audit=json.loads(audit_path.read_text(encoding="utf-8"))
        if audit["evaluation_sha256"]!=file_sha256(evaluation) or len(audit["games"])!=len(matchups):
            raise ValueError("Native audit belongs to different frozen evaluation evidence")
        summary.update(native_audited=True,native_strategy=native_strategy_summary(audit),
            execution_audit=str(audit_path),execution_audit_sha256=file_sha256(audit_path))
    else:
        summary["limitation"]="Smoke only: successful-play costs have not been audited natively"
    atomic_json(args.out/"evaluation_summary.json",summary)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":main()
