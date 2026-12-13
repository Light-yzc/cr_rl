"""Production PPO optimization engine for explicit-state architecture-v3 models."""
from __future__ import annotations

import math
import os
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.distributed as dist

from cr_rl.models.state_policy import (
    PolicyMemory,
    clone_memory,
    rebind_memory,
    slice_memory,
    stack_memories,
)
from cr_rl.training.advantages import compute_actor_critic_targets
from cr_rl.training.fp16 import backward_loss
from cr_rl.training.ppo import (
    factorized_anchor_kl,
    factorized_entropy,
    factorized_metrics_compact,
    factorized_metrics_single_pass,
    factorized_reverse_kl,
    stop_for_factorized_kl,
    stop_for_kl,
)
from cr_rl.training.sample_selection import normalize_actor_advantages
from cr_rl.training.separate import (
    _optimizer_step,
    autocast_for,
    complete_episode_returns,
)


class NonRetryableTrainingError(RuntimeError):
    """Deterministic numerical/config failure that watchdog must not auto-retry."""


@dataclass
class StatePPOConfig:
    """Hyperparameters for architecture-v3 PPO with TBPTT and factorized guards."""

    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 1.0
    precision: str = "fp16"
    max_initial_logp_error: float | None = 0.05
    epochs: int = 2
    critic_epochs: int = 4
    gamma: float = 0.9995
    gae_lambda: float = 0.98
    critic_gae_lambda: float | None = None
    card_entropy_coef: float | None = None
    tile_entropy_coef: float | None = None
    play_slot_entropy_coef: float = 0.0
    hand_card_barrier_coef: float = 0.0
    hand_card_min_share: float = 0.10
    reference_kl_coef: float = 0.01
    anchor_kl_coef: float = 0.0
    anchor_kl_deadzone: float = 0.0
    anchor_card_forward_weight: float = 0.5
    anchor_per_frame_deadzone: bool = False
    anchor_wait_tile_kl_weight: float = 1.0
    anchor_cond_play_kl_weight: float = 0.0
    detach_reserved_in_wait: bool = False
    clip_coef_high: float | None = None
    dual_clip_coef: float | None = None
    decoupled_action_clip: bool = False
    per_role_advantage_norm: bool = False
    upgo_coef: float = 0.0
    rnd_adv_ratio: float = 0.0
    merge_small_tail_group: bool = False
    target_kl: float = 0.02
    target_card_kl: float | None = None
    target_tile_kl: float | None = None
    continue_after_kl_reject: bool = False
    actor_choice_only: bool = False
    full_episode_bptt: bool = False
    tbptt_chunk: int = 32
    actor_batch_size: int = 4
    critic_batch_size: int = 4
    actor_effective_batch_size: int = 256
    critic_effective_batch_size: int = 256
    critic_max_grad_norm: float = 0.5
    critic_mc_mix: float = 0.0
    critic_short_gamma: float = 0.975
    critic_short_coef: float = 0.25
    critic_hl_gauss: bool = True
    use_multi_head_critic: bool = False
    cache_reference: bool = True
    defer_scalar_metrics: bool = True
    play_only_placement: bool = False


def _amp_context(device: torch.device, precision: str):
    if precision == "fp32" or device.type != "cuda":
        return torch.autocast(device_type=device.type, enabled=False)
    if precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    if precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True)
    return autocast_for(device)


_CUDA_LINALG_LOCK = threading.Lock()
_CUDA_LINALG_WARMED: set[int] = set()


def ensure_cuda_linalg_initialized(device: torch.device | str | None) -> None:
    """Warm PyTorch's one-shot lazy `torch.linalg` CUDA backend before worker threads start."""
    if device is None:
        return
    dev = torch.device(device)
    if dev.type != "cuda":
        return
    idx = 0 if dev.index is None else int(dev.index)
    if idx in _CUDA_LINALG_WARMED:
        return
    with _CUDA_LINALG_LOCK:
        if idx in _CUDA_LINALG_WARMED:
            return
        with torch.cuda.device(dev):
            eye = torch.eye(2, device=dev, dtype=torch.float32)
            rhs = torch.ones(2, 1, device=dev, dtype=torch.float32)
            torch.linalg.solve_triangular(eye, rhs, upper=False, unitriangular=True)
        _CUDA_LINALG_WARMED.add(idx)


def _rank_allreduce_scalars(values: list[float], device: torch.device) -> list[float]:
    if not (dist.is_available() and dist.is_initialized()):
        return values
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.tolist()


def _get_gpu_adapter(adapter, device: torch.device):
    if device.type != "cuda":
        return None
    cache = getattr(adapter, "_gpu_adapter_cache", None)
    if cache is None:
        cache = {}
        adapter._gpu_adapter_cache = cache
    key = str(device)
    gad = cache.get(key)
    if gad is None:
        from cr_rl.models.rollout_turbo import GPUObservationAdapter

        gad = GPUObservationAdapter(adapter, device)
        cache[key] = gad
    return gad


def _gpu_legal_batch(batch_segs, start: int, end: int, device: torch.device, action_count: int) -> torch.Tensor | None:
    key = str(device)
    rows = [s.get("_legal_cache", {}).get(key) for s in batch_segs]
    if any(r is None for r in rows):
        return None
    span_max = end - start
    lengths = [max(0, min(end, int(r.shape[0])) - start) for r in rows]
    if min(lengths) == span_max:
        return torch.stack([r[start:end] for r in rows], dim=0)
    lt = torch.zeros((len(rows), span_max, action_count), dtype=torch.bool, device=device)
    lt[..., 0] = True
    for pos, (r, length) in enumerate(zip(rows, lengths, strict=True)):
        if length > 0:
            lt[pos, :length] = r[start : start + length]
    return lt


@contextmanager
def state_frame_cache(segments, adapter, devices, *, max_bytes_per_device=24 * 1024**3):
    """Update-scoped FP32 observation + legal_mask + enemy_priv GPU cache shared across PPO passes.

    Cache tensors contain no trainable activations. Encoder/temporal computation
    and all gradients are recomputed normally. Release on success or exception.
    """
    began = time.perf_counter()
    devices = list(dict.fromkeys(torch.device(d) for d in devices if d is not None))
    used = {str(d): 0 for d in devices}
    free_budget: dict[str, int] = {}
    for d in devices:
        key = str(d)
        if d.type == "cuda":
            free_bytes = int(torch.cuda.mem_get_info(d)[0])
            free_budget[key] = min(int(max_bytes_per_device), max(0, free_bytes - 4 * 1024**3))
        else:
            free_budget[key] = int(max_bytes_per_device)
    hand_indices = tuple(adapter.schema.header["hand_card"])
    try:
        nonempty = [seg for seg in segments if len(seg["raw_obs"])]
        if nonempty and len(devices) == 1 and devices[0].type == "cuda":
            # Fast batched GPU-native adaptation: 1 contiguous H2D copy + chunked GPU adapter
            dev = devices[0]
            key = str(dev)
            gad = _get_gpu_adapter(adapter, dev)
            max_ent_schema = int(adapter.schema.max_entities)
            cnt_idx = int(adapter._count_index)
            lengths = [int(len(seg["raw_obs"])) for seg in nonempty]
            total_frames = int(sum(lengths))
            global_max_e = max(int(np.clip(seg["raw_obs"][:, cnt_idx], 0, max_ent_schema).max()) for seg in nonempty)
            global_lim = min(max_ent_schema, max(1, global_max_e))
            est_total = total_frames * (
                adapter.schema.header_ints * 4 + global_lim * adapter.schema.entity_ints * 4 + global_lim + 32
            )
            with torch.inference_mode():
                if total_frames > 0 and est_total <= free_budget[key]:
                    all_raw_np = np.concatenate([seg["raw_obs"] for seg in nonempty], axis=0)
                    h_parts, e_parts, m_parts, hnd_parts = [], [], [], []
                    adapt_chunk = 65536
                    for s_idx in range(0, total_frames, adapt_chunk):
                        e_idx = min(total_frames, s_idx + adapt_chunk)
                        raw_sub = torch.as_tensor(all_raw_np[s_idx:e_idx], dtype=torch.int32).to(
                            device=dev, non_blocking=True
                        )
                        hp, ep, mp, hndp = gad(raw_sub, global_lim)
                        h_parts.append(hp)
                        e_parts.append(ep)
                        m_parts.append(mp)
                        hnd_parts.append(hndp)
                    del all_raw_np
                    h_all = h_parts[0] if len(h_parts) == 1 else torch.cat(h_parts, dim=0)
                    e_all = e_parts[0] if len(e_parts) == 1 else torch.cat(e_parts, dim=0)
                    m_all = m_parts[0] if len(m_parts) == 1 else torch.cat(m_parts, dim=0)
                    hnd_all = hnd_parts[0] if len(hnd_parts) == 1 else torch.cat(hnd_parts, dim=0)
                    del h_parts, e_parts, m_parts, hnd_parts
                    off = 0
                    for seg, t_len in zip(nonempty, lengths, strict=True):
                        seg_max_e = int(np.clip(seg["raw_obs"][:, cnt_idx], 0, max_ent_schema).max())
                        seg_lim = min(global_lim, max(1, seg_max_e))
                        h_s = h_all[off : off + t_len]
                        e_s = e_all[off : off + t_len, :seg_lim].contiguous()
                        m_s = m_all[off : off + t_len, :seg_lim].contiguous()
                        hnd_s = hnd_all[off : off + t_len]
                        seg.setdefault("_state_frame_cache", {})[key] = (h_s, e_s, m_s, hnd_s)
                        used[key] += sum(t.numel() * t.element_size() for t in (h_s, e_s, m_s, hnd_s))
                        off += t_len
                    del e_all, m_all

                    if all(seg.get("legal_masks") is not None for seg in nonempty):
                        leg_bytes = sum(int(seg["legal_masks"].nbytes) for seg in nonempty)
                        if used[key] + leg_bytes <= free_budget[key]:
                            all_leg_np = np.concatenate([seg["legal_masks"] for seg in nonempty], axis=0)
                            all_leg_g = torch.as_tensor(all_leg_np, dtype=torch.bool).to(device=dev, non_blocking=True)
                            del all_leg_np
                            used[key] += leg_bytes
                            off = 0
                            for seg, t_len in zip(nonempty, lengths, strict=True):
                                seg.setdefault("_legal_cache", {})[key] = all_leg_g[off : off + t_len]
                                off += t_len

                    if all(seg.get("enemy_priv") is not None for seg in nonempty):
                        ep_bytes = sum(int(seg["enemy_priv"].nbytes) for seg in nonempty)
                        if used[key] + ep_bytes <= free_budget[key]:
                            all_ep_np = np.concatenate([seg["enemy_priv"] for seg in nonempty], axis=0)
                            all_ep_g = torch.as_tensor(all_ep_np, dtype=torch.int32).to(device=dev, non_blocking=True)
                            del all_ep_np
                            used[key] += ep_bytes
                            off = 0
                            for seg, t_len in zip(nonempty, lengths, strict=True):
                                seg.setdefault("_enemy_priv_cache", {})[key] = all_ep_g[off : off + t_len]
                                off += t_len
                else:
                    for seg in nonempty:
                        raw_np = seg["raw_obs"]
                        t_len = int(len(raw_np))
                        max_e = int(np.clip(raw_np[:, cnt_idx], 0, max_ent_schema).max())
                        lim = min(max_ent_schema, max(1, max_e))
                        est_size = t_len * (adapter.schema.header_ints * 4 + lim * adapter.schema.entity_ints * 4 + lim + 32)
                        if used[key] + est_size > free_budget[key]:
                            continue
                        raw_g = torch.as_tensor(raw_np, dtype=torch.int32).to(device=dev, non_blocking=True)
                        h_g, e_g, m_g, hnd_g = gad(raw_g, lim)
                        seg.setdefault("_state_frame_cache", {})[key] = (h_g, e_g, m_g, hnd_g)
                        used[key] += sum(t.numel() * t.element_size() for t in (h_g, e_g, m_g, hnd_g))
                        leg_np = seg.get("legal_masks")
                        if leg_np is not None:
                            l_sz = int(leg_np.nbytes)
                            if used[key] + l_sz <= free_budget[key]:
                                seg.setdefault("_legal_cache", {})[key] = torch.as_tensor(
                                    leg_np, dtype=torch.bool
                                ).to(device=dev, non_blocking=True)
                                used[key] += l_sz
                        ep_np = seg.get("enemy_priv")
                        if ep_np is not None:
                            ep_sz = int(ep_np.nbytes)
                            if used[key] + ep_sz <= free_budget[key]:
                                seg.setdefault("_enemy_priv_cache", {})[key] = torch.as_tensor(
                                    ep_np, dtype=torch.int32
                                ).to(device=dev, non_blocking=True)
                                used[key] += ep_sz
        else:
            from concurrent.futures import ThreadPoolExecutor as _SFCExec
            with _SFCExec(max_workers=min(16, max(1, (os.cpu_count() or 4) // 2))) as _ex:
                adapted_list = list(_ex.map(lambda s: adapter(s["raw_obs"][None]), nonempty))
            for seg, (header, entities, mask) in zip(nonempty, adapted_list):
                source = (torch.as_tensor(header[0]), torch.as_tensor(entities[0]),
                          torch.as_tensor(mask[0]),
                          torch.as_tensor(seg["raw_obs"][:, list(hand_indices)], dtype=torch.long))
                size = sum(t.numel() * t.element_size() for t in source)
                entries = seg.setdefault("_state_frame_cache", {})
                for device in devices:
                    key = str(device)
                    if used[key] + size > free_budget[key]:
                        continue
                    entries[key] = tuple(t.to(device=device, non_blocking=(device.type == "cuda")) for t in source)
                    used[key] += size
                    leg_np = seg.get("legal_masks")
                    if leg_np is not None and used[key] + int(leg_np.nbytes) <= free_budget[key]:
                        seg.setdefault("_legal_cache", {})[key] = torch.as_tensor(
                            leg_np, dtype=torch.bool
                        ).to(device=device, non_blocking=(device.type == "cuda"))
                        used[key] += int(leg_np.nbytes)
        yield {"bytes_per_device": used, "prepare_seconds": time.perf_counter() - began}
    finally:
        for seg in segments:
            seg.pop("_state_frame_cache", None)
            seg.pop("_legal_cache", None)
            seg.pop("_enemy_priv_cache", None)


def _cached_segment_batch(batch_segs, adapter, start, end, device, hand_indices):
    if hand_indices is not None and tuple(hand_indices) != tuple(adapter.schema.header["hand_card"]):
        return None
    rows = [s.get("_state_frame_cache", {}).get(str(device)) for s in batch_segs]
    if any(row is None for row in rows):
        return None
    lengths = [max(0, min(end, len(s["raw_obs"])) - start) for s in batch_segs]
    steps = max(lengths)
    entities = max(row[1].shape[1] for row in rows)
    batch = len(rows)
    if min(lengths) == steps and all(row[1].shape[1] == entities for row in rows):
        # Full chunks already have a common shape. Stack each field directly
        # instead of clearing four buffers and copying each sample separately.
        h, e, m, hands = (
            torch.stack([row[field][start:start + steps] for row in rows])
            for field in range(4)
        )
        return h, e, m, torch.ones((batch, steps), device=device, dtype=torch.bool), hands, np.ones((batch, steps), dtype=bool)
    h = rows[0][0].new_zeros(batch, steps, rows[0][0].shape[-1])
    e = rows[0][1].new_zeros(batch, steps, entities, rows[0][1].shape[-1])
    m = torch.zeros(batch, steps, entities, dtype=torch.bool, device=device)
    hands = torch.full((batch, steps, rows[0][3].shape[-1]), -1, dtype=torch.long, device=device)
    time_mask = np.zeros((batch, steps), dtype=bool)
    for i, (row, length) in enumerate(zip(rows, lengths, strict=True)):
        if not length:
            continue
        h[i, :length] = row[0][start:start+length]
        count = row[1].shape[1]
        e[i, :length, :count] = row[1][start:start+length]
        m[i, :length, :count] = row[2][start:start+length]
        hands[i, :length] = row[3][start:start+length]
        time_mask[i, :length] = True
    return h, e, m, torch.as_tensor(time_mask, device=device), hands, time_mask


def _adapt_segment_batch(
    batch_segs: list[dict],
    adapter,
    *,
    start: int,
    end: int,
    device: torch.device,
    hand_indices: np.ndarray | None = None,
):
    """Adapt `[B, T_chunk]` raw observations on CPU and copy to `device`."""
    cached = _cached_segment_batch(batch_segs, adapter, start, end, device, hand_indices)
    if cached is not None:
        return cached
    raw_slices = [seg["raw_obs"][start:end] for seg in batch_segs]
    max_t = max(len(x) for x in raw_slices)
    batch_size = len(batch_segs)
    seat_ints = raw_slices[0].shape[-1]
    raw_batch = np.zeros((batch_size, max_t, seat_ints), dtype=np.int32)
    time_mask = np.zeros((batch_size, max_t), dtype=bool)
    if hand_indices is None:
        hand_indices = np.asarray(adapter.schema.header["hand_card"], dtype=np.int64)
    hand_ids = np.full((batch_size, max_t, len(hand_indices)), -1, dtype=np.int64)
    for i, sl in enumerate(raw_slices):
        t_len = len(sl)
        raw_batch[i, :t_len] = sl
        time_mask[i, :t_len] = True
        hand_ids[i, :t_len] = sl[:, hand_indices]
    header, entities, entity_mask = adapter(raw_batch)
    non_blocking = device.type == "cuda"
    return (
        torch.as_tensor(header).to(device=device, non_blocking=non_blocking),
        torch.as_tensor(entities).to(device=device, non_blocking=non_blocking),
        torch.as_tensor(entity_mask).to(device=device, non_blocking=non_blocking),
        torch.as_tensor(time_mask).to(device=device, non_blocking=non_blocking),
        torch.as_tensor(hand_ids).to(device=device, non_blocking=non_blocking),
        time_mask,
    )


def burn_in_memory(
    model,
    adapter,
    raw_prefixes: list[np.ndarray],
    *,
    device: torch.device | str,
    precision: str = "fp16",
    batch_size: int = 8,
    chunk_size: int = 64,
    legal_masks: list[np.ndarray] | None = None,
) -> list[PolicyMemory]:
    """Rebuild exact current-weight recurrent states for continuing episode prefixes."""
    device = torch.device(device)
    if not raw_prefixes:
        return []
    was_training = model.training
    model.eval()
    hand_indices = np.asarray(adapter.schema.header["hand_card"], dtype=np.int64)
    results: list[PolicyMemory | None] = [None] * len(raw_prefixes)
    order = sorted(range(len(raw_prefixes)), key=lambda idx: len(raw_prefixes[idx]), reverse=True)
    non_empty = [idx for idx in order if len(raw_prefixes[idx]) > 0]
    out_dev = (
        torch.device("cpu")
        if (device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < (45 * 1024**3))
        else device
    )
    shared_empty_init: PolicyMemory | None = None
    for idx in order:
        if len(raw_prefixes[idx]) == 0:
            if shared_empty_init is None:
                shared_empty_init = model.initial_state(1, device=out_dev)
            results[idx] = shared_empty_init
    with torch.inference_mode():
        for left in range(0, len(non_empty), max(1, batch_size)):
            group = non_empty[left : left + max(1, batch_size)]
            max_len = max(len(raw_prefixes[idx]) for idx in group)
            state = model.initial_state(len(group), device=device)
            for start in range(0, max_len, max(1, chunk_size)):
                end = min(max_len, start + max(1, chunk_size))
                active_mask = np.zeros((len(group), end - start), dtype=bool)
                raw_chunk = np.zeros((len(group), end - start, raw_prefixes[group[0]].shape[-1]), dtype=np.int32)
                hand_chunk = np.full((len(group), end - start, len(hand_indices)), -1, dtype=np.int64)
                legal_chunk = None
                if legal_masks is not None:
                    legal_chunk = np.zeros((len(group), end - start, legal_masks[group[0]].shape[-1]), dtype=bool)
                    legal_chunk[..., 0] = True
                for pos, seg_idx in enumerate(group):
                    prefix = raw_prefixes[seg_idx]
                    if start < len(prefix):
                        seg_end = min(len(prefix), end)
                        span = seg_end - start
                        raw_chunk[pos, :span] = prefix[start:seg_end]
                        hand_chunk[pos, :span] = prefix[start:seg_end, hand_indices]
                        active_mask[pos, :span] = True
                        if legal_masks is not None:
                            legal_chunk[pos, :span] = legal_masks[seg_idx][start:seg_end]
                if not active_mask.any():
                    break
                header, entities, entity_mask = adapter(raw_chunk)
                ht = torch.as_tensor(header, device=device)
                et = torch.as_tensor(entities, device=device)
                emt = torch.as_tensor(entity_mask, device=device)
                tmt = torch.as_tensor(active_mask, device=device)
                with _amp_context(device, precision):
                    if hasattr(model, "learned_placement") or hasattr(model, "slot_actor"):
                        lt = (
                            None
                            if legal_chunk is None
                            else torch.as_tensor(legal_chunk, device=device)
                        )
                        hdt = torch.as_tensor(hand_chunk, device=device)
                        _, _, state = model.forward_state(
                            ht, et, emt, lt, state=state, hand_card_ids=hdt, time_mask=tmt, compute_value=False
                        )
                    else:
                        _, state = model.forward_state(ht, et, emt, state=state, time_mask=tmt)
                state = model.detach_state(state)
            for pos, seg_idx in enumerate(group):
                results[seg_idx] = slice_memory(state, [pos], device=out_dev, detach=True, trim_gqa=True)
    if was_training:
        model.train()
    return [res for res in results if res is not None]


def _segment_opp_context(seg: dict) -> np.ndarray:
    """Build 4-dim [is_anchor, is_historical, is_current, opp_ema_centered] vector."""
    role = str(seg.get("opponent_role") or "current").lower()
    is_anchor = 1.0 if role == "anchor" else 0.0
    is_hist = 1.0 if role == "historical" else 0.0
    is_curr = 1.0 if role == "current" else 0.0
    raw_ema = seg.get("opponent_ema")
    ema = 0.5 if raw_ema is None else float(raw_ema)
    return np.array([is_anchor, is_hist, is_curr, ema - 0.5], dtype=np.float32)


def _evaluate_critic_slice(
    critic,
    adapter,
    segments: list[dict],
    *,
    device: torch.device,
    precision: str,
    batch_size: int,
    chunk_size: int,
) -> list[PolicyMemory]:
    """Evaluate a shard of segments on one device and write `old_values`/`h0_critic` in place."""
    if not segments:
        return []
    was_training = critic.training
    critic.eval()
    prefixes = [
        seg.get("prefix_raw", np.zeros((0, adapter.schema.seat_ints), dtype=np.int32))
        for seg in segments
    ]
    h0_list = burn_in_memory(
        critic,
        adapter,
        prefixes,
        device=device,
        precision=precision,
        batch_size=batch_size,
        chunk_size=chunk_size,
    )
    order = sorted(range(len(segments)), key=lambda i: len(segments[i]["raw_obs"]), reverse=True)
    with torch.inference_mode():
        for left in range(0, len(order), max(1, batch_size)):
            group = order[left : left + max(1, batch_size)]
            group_seqs = []
            group_privs = []
            has_tail = []
            for idx in group:
                seg = segments[idx]
                obs = seg["raw_obs"]
                tail = seg.get("bootstrap_raw")
                ep = seg.get("enemy_priv")
                ep_tail = seg.get("bootstrap_enemy_priv")
                if tail is not None:
                    group_seqs.append(np.concatenate([obs, tail[None]], axis=0))
                    if ep is not None and ep_tail is not None:
                        group_privs.append(np.concatenate([ep, ep_tail[None]], axis=0))
                    elif ep is not None:
                        group_privs.append(np.concatenate([ep, ep[-1:]], axis=0))
                    else:
                        group_privs.append(None)
                    has_tail.append(True)
                else:
                    group_seqs.append(obs)
                    group_privs.append(ep)
                    has_tail.append(False)
            use_priv = bool(group_privs) and all(p is not None for p in group_privs)
            opp_ctx_np = np.stack([_segment_opp_context(segments[idx]) for idx in group])
            opp_ctx_t = torch.as_tensor(opp_ctx_np, dtype=torch.float32, device=device)
            max_len = max(len(x) for x in group_seqs)
            state = rebind_memory(stack_memories([h0_list[idx] for idx in group], device=device), critic)
            pred_gpu_chunks = []
            for start in range(0, max_len, max(1, chunk_size)):
                end = min(max_len, start + max(1, chunk_size))
                span_max = end - start
                raw_chunk = np.zeros((len(group), span_max, group_seqs[0].shape[-1]), dtype=np.int32)
                priv_chunk = (
                    np.zeros((len(group), span_max, group_privs[0].shape[-1]), dtype=np.int32)
                    if use_priv
                    else None
                )
                active_mask = np.zeros((len(group), span_max), dtype=bool)
                for pos, seq in enumerate(group_seqs):
                    if start < len(seq):
                        seg_end = min(len(seq), end)
                        span = seg_end - start
                        raw_chunk[pos, :span] = seq[start:seg_end]
                        if priv_chunk is not None:
                            priv_chunk[pos, :span] = group_privs[pos][start:seg_end]
                        active_mask[pos, :span] = True
                if not active_mask.any():
                    break
                gad = _get_gpu_adapter(adapter, device)
                if gad is not None:
                    b_g, t_g, f_g = raw_chunk.shape
                    max_e = int(np.clip(raw_chunk[..., adapter._count_index], 0, adapter.schema.max_entities).max())
                    lim = min(int(adapter.schema.max_entities), max(1, max_e))
                    raw_g = torch.as_tensor(raw_chunk, dtype=torch.int32).to(device=device, non_blocking=True).reshape(b_g * t_g, f_g)
                    h_g, e_g, m_g, _ = gad(raw_g, lim)
                    ht_c = h_g.reshape(b_g, t_g, -1)
                    et_c = e_g.reshape(b_g, t_g, lim, -1)
                    mt_c = m_g.reshape(b_g, t_g, lim)
                else:
                    header, entities, entity_mask = adapter(raw_chunk)
                    ht_c = torch.as_tensor(header, device=device)
                    et_c = torch.as_tensor(entities, device=device)
                    mt_c = torch.as_tensor(entity_mask, device=device)
                with _amp_context(device, precision):
                    values, state = critic.forward_state(
                        ht_c,
                        et_c,
                        mt_c,
                        state=state,
                        time_mask=torch.as_tensor(active_mask, device=device),
                        enemy_priv=(
                            torch.as_tensor(priv_chunk, device=device)
                            if priv_chunk is not None
                            else None
                        ),
                        opp_context=opp_ctx_t,
                    )
                state = critic.detach_state(state)
                pred_gpu_chunks.append(values.float())
            vals_all_np = (
                (pred_gpu_chunks[0] if len(pred_gpu_chunks) == 1 else torch.cat(pred_gpu_chunks, dim=1))
                .cpu()
                .numpy()
                if pred_gpu_chunks
                else None
            )
            for pos, idx in enumerate(group):
                seq_len = len(group_seqs[pos])
                full_vals = (
                    vals_all_np[pos, :seq_len]
                    if vals_all_np is not None and seq_len > 0
                    else np.zeros(0, dtype=np.float32)
                )
                t_len = len(segments[idx]["raw_obs"])
                segments[idx]["old_values"] = full_vals[:t_len].astype(np.float32)
                segments[idx]["h0_critic"] = (
                    clone_memory(h0_list[idx], device=device, detach=True, trim_gqa=True)
                    if len(segments[idx].get("prefix_raw", ())) > 0
                    else None
                )
                if has_tail[pos]:
                    segments[idx]["bootstrap_value"] = float(full_vals[t_len])
                else:
                    segments[idx]["bootstrap_value"] = float(segments[idx].get("bootstrap_value", 0.0))
    if was_training:
        critic.train()
    return h0_list


def evaluate_critic_segments(
    critic,
    adapter,
    segments: list[dict],
    *,
    device: torch.device | str,
    precision: str = "fp16",
    batch_size: int = 8,
    chunk_size: int = 64,
    peer_critic=None,
    peer_device: torch.device | str | None = None,
) -> tuple[list[PolicyMemory], float]:
    """Evaluate `old_values`, optional truncation/tail `bootstrap_value`, and cache `h0_critic`."""
    device = torch.device(device)
    if not segments:
        return [], 0.0
    began = time.perf_counter()
    if peer_critic is not None and peer_device is not None and len(segments) >= 2:
        peer_dev = torch.device(peer_device)
        ensure_cuda_linalg_initialized(device)
        ensure_cuda_linalg_initialized(peer_dev)
        with torch.no_grad():
            for dst, src in zip(peer_critic.parameters(), critic.parameters(), strict=True):
                dst.data.copy_(src.data, non_blocking=True)
        if peer_dev.type == "cuda":
            torch.cuda.synchronize(peer_dev)
        left_segs = segments[0::2]
        right_segs = segments[1::2]
        right_h0: list[PolicyMemory] = []
        peer_err: list[BaseException] = []

        def run_peer_eval():
            try:
                ctx = torch.cuda.device(peer_dev) if peer_dev.type == "cuda" else nullcontext()
                with ctx:
                    right_h0.extend(
                        _evaluate_critic_slice(
                            peer_critic,
                            adapter,
                            right_segs,
                            device=peer_dev,
                            precision=precision,
                            batch_size=batch_size,
                            chunk_size=chunk_size,
                        )
                    )
            except BaseException as exc:  # pragma: no cover - propagated cleanly
                peer_err.append(exc)

        thread = threading.Thread(target=run_peer_eval)
        thread.start()
        left_ctx = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
        with left_ctx:
            left_h0 = _evaluate_critic_slice(
                critic,
                adapter,
                left_segs,
                device=device,
                precision=precision,
                batch_size=batch_size,
                chunk_size=chunk_size,
            )
        thread.join()
        if peer_err:
            raise peer_err[0]
        h0_merged: list[PolicyMemory] = [None] * len(segments)  # type: ignore[list-item]
        for idx, h0 in enumerate(left_h0):
            h0_merged[2 * idx] = h0
        for idx, h0 in enumerate(right_h0):
            h0_merged[2 * idx + 1] = h0
        return h0_merged, time.perf_counter() - began

    h0_list = _evaluate_critic_slice(
        critic,
        adapter,
        segments,
        device=device,
        precision=precision,
        batch_size=batch_size,
        chunk_size=chunk_size,
    )
    return h0_list, time.perf_counter() - began


def prepare_state_rollout_targets(
    segments: list[dict],
    *,
    gamma: float,
    gae_lambda: float,
    critic_gae_lambda: float | None = None,
    choice_only: bool = False,
    critic_warmup: bool = False,
    per_role_advantage_norm: bool = False,
    upgo_coef: float = 0.0,
    rnd_adv_ratio: float = 0.0,
    critic_mc_mix: float = 0.0,
    critic_short_gamma: float = 0.975,
) -> dict:
    """Compute per-segment GAE / MC value targets and normalize actor advantages."""
    if not segments:
        return {
            "actor_eligible_count": 0,
            "critic_eligible_count": 0,
            "explained_variance": float("nan"),
            "ev_mc": float("nan"),
            "ev_mc_games": 0,
            "role_explained_variance": {},
            "role_ev_mc": {},
            "role_mc_bias": {},
            "role_mc_bias_span": 0.0,
            "phase_ev_mc": {},
            "advantage_std": 0.0,
            "warmup_mc_games": 0,
        }
    all_raw_adv: list[torch.Tensor] = []
    actor_masks: list[np.ndarray] = []
    critic_masks: list[np.ndarray] = []
    all_old_values: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_mc_old_values: list[np.ndarray] = []
    all_mc_targets: list[np.ndarray] = []
    mc_games_total = 0
    role_val_pairs: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    role_mc_pairs: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    phase_mc_pairs: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {
        "early_0_60s": ([], []),
        "mid_60_120s": ([], []),
        "late_120s_plus": ([], []),
    }
    seg_roles: list[str] = []
    warmup_games = 0

    nonempty_indices = [i for i, s in enumerate(segments) if len(s["raw_obs"]) > 0]
    batched_adv: dict[int, torch.Tensor] = {}
    batched_ret: dict[int, np.ndarray] = {}
    if nonempty_indices and all("step_ticks" not in segments[i] for i in nonempty_indices):
        m_cnt = len(nonempty_indices)
        lens = [len(segments[i]["raw_obs"]) for i in nonempty_indices]
        t_max = max(lens)
        rew_b = np.zeros((t_max, m_cnt), dtype=np.float32)
        val_b = np.zeros((t_max, m_cnt), dtype=np.float32)
        term_b = np.ones((t_max, m_cnt), dtype=np.float32)
        done_b = np.ones((t_max, m_cnt), dtype=np.float32)
        next_b = np.zeros((t_max, m_cnt), dtype=np.float32)
        last_b = np.zeros((m_cnt,), dtype=np.float32)
        for col, seg_i in enumerate(nonempty_indices):
            seg = segments[seg_i]
            tl = lens[col]
            rew_b[:tl, col] = seg["rewards"]
            val_b[:tl, col] = seg["old_values"]
            term_b[:tl, col] = seg["terminated"]
            if "dones" in seg:
                done_b[:tl, col] = seg["dones"]
            else:
                done_b[:tl, col] = np.logical_or(seg["terminated"], seg.get("truncated", False))
            bv = float(seg.get("bootstrap_value", 0.0))
            last_b[col] = bv
            if tl > 1:
                next_b[: tl - 1, col] = val_b[1:tl, col]
            next_b[tl - 1, col] = bv
        adv_b, ret_b = compute_actor_critic_targets(
            torch.from_numpy(rew_b),
            torch.from_numpy(val_b),
            torch.from_numpy(term_b),
            torch.from_numpy(last_b),
            gamma=gamma,
            gae_lambda=gae_lambda,
            critic_gae_lambda=critic_gae_lambda,
            upgo_coef=upgo_coef,
            next_values=torch.from_numpy(next_b),
            episode_ends=torch.from_numpy(done_b),
        )
        ret_b_np = ret_b.numpy()
        for col, seg_i in enumerate(nonempty_indices):
            tl = lens[col]
            batched_adv[seg_i] = adv_b[:tl, col].clone()
            batched_ret[seg_i] = ret_b_np[:tl, col].astype(np.float32, copy=True)

    all_td_sq: list[np.ndarray] = []
    for seg_idx, seg in enumerate(segments):
        t_len = len(seg["raw_obs"])
        role_name = str(seg.get("opponent_role", "default") or "default")
        seg_roles.append(role_name)
        if t_len == 0:
            seg["advantages"] = np.zeros(0, dtype=np.float32)
            seg["returns"] = np.zeros(0, dtype=np.float32)
            seg["short_returns"] = np.zeros(0, dtype=np.float32)
            seg["actor_mask"] = np.zeros(0, dtype=bool)
            seg["critic_mask"] = np.zeros(0, dtype=bool)
            all_raw_adv.append(torch.zeros(0, dtype=torch.float32))
            actor_masks.append(seg["actor_mask"])
            critic_masks.append(seg["critic_mask"])
            continue
        if seg_idx in batched_adv:
            adv_1d = batched_adv[seg_idx]
            seg_targets = batched_ret[seg_idx]
        else:
            rewards = torch.as_tensor(seg["rewards"], dtype=torch.float32).unsqueeze(-1)
            values = torch.as_tensor(seg["old_values"], dtype=torch.float32).unsqueeze(-1)
            terminated = torch.as_tensor(seg["terminated"], dtype=torch.float32).unsqueeze(-1)
            dones_arr = (
                seg["dones"]
                if "dones" in seg
                else np.logical_or(seg["terminated"], seg.get("truncated", False))
            )
            dones = torch.as_tensor(dones_arr, dtype=torch.float32).unsqueeze(-1)
            last_val = torch.tensor([float(seg.get("bootstrap_value", 0.0))], dtype=torch.float32)
            next_vals = torch.cat([values[1:, 0], last_val], dim=0).unsqueeze(-1)
            adv, returns = compute_actor_critic_targets(
                rewards,
                values,
                terminated,
                last_val,
                gamma=gamma,
                gae_lambda=gae_lambda,
                critic_gae_lambda=critic_gae_lambda,
                upgo_coef=upgo_coef,
                next_values=next_vals,
                episode_ends=dones,
                step_ticks=(torch.as_tensor(seg['step_ticks'],dtype=torch.float32).unsqueeze(-1)
                            if 'step_ticks' in seg else None),
                reference_ticks=int(seg.get('decision_ticks',8)),
            )
            adv_1d = adv[:, 0]
            seg_targets = returns[:, 0].numpy().astype(np.float32)
        valid = np.asarray(seg["valid"], dtype=bool)
        learner = np.asarray(seg.get("learner_mask", np.ones(t_len, dtype=bool)), dtype=bool)
        legal = np.asarray(seg["legal_masks"], dtype=bool)
        eligible = valid & learner
        if choice_only:
            if legal[:, 0].all():
                actor_mask = eligible & legal[:, 1:].any(axis=-1)
            else:
                actor_mask = eligible & (legal.sum(axis=-1) > 1)
        else:
            actor_mask = eligible.copy()
        if 'policy_loss_mask' in seg:
            actor_mask &= np.asarray(seg['policy_loss_mask'], dtype=bool)

        critic_mask = eligible.copy()
        if 'critic_loss_mask' in seg:
            critic_mask &= np.asarray(seg['critic_loss_mask'], dtype=bool)
        truncated = np.asarray(seg.get("truncated", np.zeros(t_len, dtype=bool)), dtype=bool)
        # A complete fault-free episode starts with episode_start[0]=True (no missing prefix)
        # and ends with terminated[-1]=True.
        is_complete = (
            bool(seg.get("has_complete_prefix", len(seg.get("prefix_raw", ())) == 0))
            and t_len > 0
            and bool(seg["terminated"][-1])
            and not bool(truncated.any())
            and bool(valid.all())
        )
        short_targets: np.ndarray | None = None
        if is_complete:
            mc_ret, mc_sel, games = complete_episode_returns(
                seg["rewards"][:, None],
                seg["terminated"][:, None],
                truncated[:, None],
                eligible[:, None],
                gamma,
            )
            short_mc_ret, _, _ = complete_episode_returns(
                seg["rewards"][:, None],
                seg["terminated"][:, None],
                truncated[:, None],
                eligible[:, None],
                float(critic_short_gamma),
            )
            short_targets = short_mc_ret[:, 0].astype(np.float32)
            if games > 0:
                mc_games_total += games
                mc_mask = mc_sel[:, 0] & eligible
                if mc_mask.any():
                    ov_mc = np.asarray(seg["old_values"], dtype=np.float32)[mc_mask]
                    tg_mc = mc_ret[:, 0].astype(np.float32)[mc_mask]
                    all_mc_old_values.append(ov_mc)
                    all_mc_targets.append(tg_mc)
                    rm_ov, rm_tg = role_mc_pairs.setdefault(role_name, ([], []))
                    rm_ov.append(ov_mc)
                    rm_tg.append(tg_mc)
                    step_idx = np.flatnonzero(mc_mask)
                    for ph_name, ph_sel in (
                        ("early_0_60s", step_idx < 150),
                        ("mid_60_120s", (step_idx >= 150) & (step_idx < 300)),
                        ("late_120s_plus", step_idx >= 300),
                    ):
                        if ph_sel.any():
                            phase_mc_pairs[ph_name][0].append(ov_mc[ph_sel])
                            phase_mc_pairs[ph_name][1].append(tg_mc[ph_sel])
                seg["mc_returns"] = mc_ret[:, 0].astype(np.float32)
        else:
            mc_ret, mc_sel, games = None, None, 0
        if critic_warmup:
            if is_complete and games > 0:
                warmup_games += games
                seg_targets = mc_ret[:, 0].astype(np.float32)
                critic_mask = mc_sel[:, 0] & critic_mask
            else:
                critic_mask = np.zeros(t_len, dtype=bool)
        elif is_complete and games > 0 and float(critic_mc_mix) > 0.0:
            mc_w = min(1.0, max(0.0, float(critic_mc_mix)))
            mc_1d = mc_ret[:, 0].astype(np.float32)
            seg_targets = np.where(
                mc_sel[:, 0],
                ((1.0 - mc_w) * seg_targets + mc_w * mc_1d).astype(np.float32),
                seg_targets,
            )

        seg["advantages"] = adv_1d.numpy().astype(np.float32)
        seg["returns"] = seg_targets
        seg["short_returns"] = short_targets if short_targets is not None else seg_targets.copy()
        seg["actor_mask"] = actor_mask
        seg["critic_mask"] = critic_mask

        vine_ov = seg.get("_vine_adv_overrides")
        if vine_ov:
            adv_1d = adv_1d.clone()
            for v_step_idx, v_raw_adv in vine_ov.items():
                if 0 <= int(v_step_idx) < t_len:
                    adv_1d[int(v_step_idx)] = float(v_raw_adv)
        all_raw_adv.append(adv_1d)
        actor_masks.append(actor_mask)
        critic_masks.append(critic_mask)
        if critic_mask.any():
            ov_sel = np.asarray(seg["old_values"], dtype=np.float32)[critic_mask]
            tg_sel = seg_targets[critic_mask]
            all_old_values.append(ov_sel)
            all_targets.append(tg_sel)
            rp_ov, rp_tg = role_val_pairs.setdefault(role_name, ([], []))
            rp_ov.append(ov_sel)
            rp_tg.append(tg_sel)
            ov_full = np.asarray(seg["old_values"], dtype=np.float32)
            rw_full = np.asarray(seg["rewards"], dtype=np.float32)
            dn_full = (
                np.asarray(seg["dones"], dtype=bool)
                if "dones" in seg
                else np.logical_or(seg["terminated"], seg.get("truncated", False))
            )
            nxt_full = np.empty_like(ov_full)
            if t_len > 1:
                nxt_full[:-1] = ov_full[1:]
            nxt_full[-1] = float(seg.get("bootstrap_value", 0.0))
            td_1d = rw_full + float(gamma) * (~dn_full).astype(np.float32) * nxt_full - ov_full
            all_td_sq.append(np.square(td_1d[critic_mask]))

    flat_adv = torch.cat(all_raw_adv, dim=0)
    flat_actor_mask = np.concatenate(actor_masks, axis=0)
    actor_indices = np.flatnonzero(flat_actor_mask)
    ext_raw_np = flat_adv.numpy().copy()
    rnd_blend_stats: dict[str, float] = {}
    if len(actor_indices) and float(rnd_adv_ratio) > 0.0:
        from cr_rl.training.tactical_rnd import blend_extrinsic_and_rnd_advantages

        flat_adv, rnd_blend_stats = blend_extrinsic_and_rnd_advantages(
            flat_adv,
            segments,
            actor_indices,
            rnd_adv_ratio=float(rnd_adv_ratio),
        )
    if len(actor_indices):
        if per_role_advantage_norm:
            normalized = normalize_actor_advantages(flat_adv, actor_indices)
            role_idx_lists: dict[str, list[np.ndarray]] = {}
            cur_off = 0
            for seg, r_name, a_mask in zip(segments, seg_roles, actor_masks):
                t_len = len(seg["raw_obs"])
                if t_len > 0:
                    local_nz = np.flatnonzero(a_mask)
                    if len(local_nz):
                        role_idx_lists.setdefault(r_name, []).append(local_nz + cur_off)
                cur_off += t_len
            for r_name, chunks in role_idx_lists.items():
                r_idx = np.concatenate(chunks, axis=0)
                if len(r_idx) >= 64:
                    r_norm = normalize_actor_advantages(flat_adv, r_idx)
                    r_idx_t = torch.as_tensor(r_idx, dtype=torch.long)
                    normalized[r_idx_t] = r_norm[r_idx_t]
        else:
            normalized = normalize_actor_advantages(flat_adv, actor_indices)
        adv_std = float(flat_adv[actor_indices].std(unbiased=False)) if len(actor_indices) > 1 else 0.0
    else:
        normalized = torch.zeros_like(flat_adv)
        adv_std = 0.0

    offset = 0
    raw_np = flat_adv.numpy()
    norm_np = normalized.numpy()
    play_raw_list: list[np.ndarray] = []
    wait_raw_list: list[np.ndarray] = []
    play_norm_list: list[np.ndarray] = []
    wait_norm_list: list[np.ndarray] = []
    play_mc_agree_hits = 0
    play_mc_agree_tot = 0
    for seg in segments:
        t_len = len(seg["raw_obs"])
        seg_norm = norm_np[offset : offset + t_len].astype(np.float32)
        seg_raw = raw_np[offset : offset + t_len]
        seg_ext_raw = ext_raw_np[offset : offset + t_len]
        seg["advantages"] = seg_norm
        if t_len > 0 and "actions" in seg and "actor_mask" in seg:
            am = np.asarray(seg["actor_mask"], dtype=bool)
            is_play = am & (np.asarray(seg["actions"]) > 0)
            is_wait = am & (np.asarray(seg["actions"]) == 0)
            if is_play.any():
                play_raw_list.append(seg_raw[is_play])
                play_norm_list.append(seg_norm[is_play])
                if seg.get("mc_returns") is not None and "old_values" in seg:
                    mc_a = np.asarray(seg["mc_returns"], dtype=np.float32)[is_play] - np.asarray(seg["old_values"], dtype=np.float32)[is_play]
                    nz = (np.abs(seg_ext_raw[is_play]) > 1e-6) & (np.abs(mc_a) > 1e-6)
                    if nz.any():
                        play_mc_agree_hits += int((np.sign(seg_ext_raw[is_play][nz]) == np.sign(mc_a[nz])).sum())
                        play_mc_agree_tot += int(nz.sum())
            if is_wait.any():
                wait_raw_list.append(seg_raw[is_wait])
                wait_norm_list.append(seg_norm[is_wait])
        offset += t_len

    p_raw_all = np.concatenate(play_raw_list) if play_raw_list else np.zeros(0, dtype=np.float32)
    w_raw_all = np.concatenate(wait_raw_list) if wait_raw_list else np.zeros(0, dtype=np.float32)
    p_nrm_all = np.concatenate(play_norm_list) if play_norm_list else np.zeros(0, dtype=np.float32)
    w_nrm_all = np.concatenate(wait_norm_list) if wait_norm_list else np.zeros(0, dtype=np.float32)
    tot_pw = len(p_raw_all) + len(w_raw_all)
    play_raw_adv_std = float(np.std(p_raw_all)) if len(p_raw_all) > 1 else 0.0
    wait_raw_adv_std = float(np.std(w_raw_all)) if len(w_raw_all) > 1 else 0.0
    play_norm_adv_mean = float(np.mean(p_nrm_all)) if len(p_nrm_all) > 0 else 0.0
    wait_norm_adv_mean = float(np.mean(w_nrm_all)) if len(w_nrm_all) > 0 else 0.0
    play_frac = float(len(p_raw_all) / tot_pw) if tot_pw > 0 else 0.0
    play_adv_mc_sign_agree = float(play_mc_agree_hits / play_mc_agree_tot) if play_mc_agree_tot > 0 else float("nan")

    explained_var = float("nan")
    if all_targets:
        y_true = np.concatenate(all_targets)
        y_pred = np.concatenate(all_old_values)
        var_y = float(np.var(y_true))
        if var_y > 1e-8:
            explained_var = float(1.0 - np.var(y_true - y_pred) / var_y)

    role_ev: dict[str, float] = {}
    for r_name, (ov_list, tg_list) in role_val_pairs.items():
        if tg_list:
            ry_true = np.concatenate(tg_list)
            ry_pred = np.concatenate(ov_list)
            rvar = float(np.var(ry_true))
            if rvar > 1e-8:
                role_ev[r_name] = float(1.0 - np.var(ry_true - ry_pred) / rvar)

    ev_mc = float("nan")
    mc_rmse = float("nan")
    mc_mae = float("nan")
    mc_corr = float("nan")
    mc_spearman = float("nan")
    mc_calib_slope = float("nan")
    mc_bias = float("nan")
    mc_sign_acc = float("nan")
    td_err_rms = float(np.sqrt(np.mean(np.concatenate(all_td_sq)))) if all_td_sq else float("nan")
    if all_mc_targets:
        mc_y_true = np.concatenate(all_mc_targets)
        mc_y_pred = np.concatenate(all_mc_old_values)
        mc_err = mc_y_pred - mc_y_true
        mc_rmse = float(np.sqrt(np.mean(np.square(mc_err))))
        mc_mae = float(np.mean(np.abs(mc_err)))
        mc_bias = float(np.mean(mc_err))
        mc_var = float(np.var(mc_y_true))
        pred_var = float(np.var(mc_y_pred))
        if mc_var > 1e-8:
            ev_mc = float(1.0 - np.var(mc_y_true - mc_y_pred) / mc_var)
        if mc_var > 1e-8 and pred_var > 1e-8:
            cov_yp = float(np.mean((mc_y_true - np.mean(mc_y_true)) * (mc_y_pred - np.mean(mc_y_pred))))
            mc_corr = float(cov_yp / np.sqrt(mc_var * pred_var))
            mc_calib_slope = float(cov_yp / pred_var)
            if len(mc_y_true) >= 4:
                ord_t = np.argsort(mc_y_true, kind="mergesort")
                rk_t = np.empty(len(mc_y_true), dtype=np.float64)
                rk_t[ord_t] = np.arange(len(mc_y_true), dtype=np.float64)
                ord_p = np.argsort(mc_y_pred, kind="mergesort")
                rk_p = np.empty(len(mc_y_pred), dtype=np.float64)
                rk_p[ord_p] = np.arange(len(mc_y_pred), dtype=np.float64)
                vt_r = float(np.var(rk_t))
                vp_r = float(np.var(rk_p))
                if vt_r > 1e-8 and vp_r > 1e-8:
                    mc_spearman = float(
                        np.mean((rk_t - np.mean(rk_t)) * (rk_p - np.mean(rk_p))) / np.sqrt(vt_r * vp_r)
                    )
        decisive = (np.abs(mc_y_pred) >= 0.10) & (np.abs(mc_y_true) >= 0.10)
        if decisive.any():
            mc_sign_acc = float(np.mean(np.sign(mc_y_pred[decisive]) == np.sign(mc_y_true[decisive])))

    role_ev_mc: dict[str, float] = {}
    role_mc_bias: dict[str, float] = {}
    for r_name, (ov_list, tg_list) in role_mc_pairs.items():
        if tg_list:
            ry_true = np.concatenate(tg_list)
            ry_pred = np.concatenate(ov_list)
            role_mc_bias[r_name] = float(np.mean(ry_pred - ry_true))
            rvar = float(np.var(ry_true))
            if rvar > 1e-8:
                role_ev_mc[r_name] = float(1.0 - np.var(ry_true - ry_pred) / rvar)
    bias_vals = list(role_mc_bias.values())
    role_mc_bias_span = float(max(bias_vals) - min(bias_vals)) if len(bias_vals) >= 2 else 0.0

    phase_ev_mc: dict[str, float] = {}
    for ph_name, (ov_list, tg_list) in phase_mc_pairs.items():
        if tg_list:
            py_true = np.concatenate(tg_list)
            py_pred = np.concatenate(ov_list)
            pvar = float(np.var(py_true))
            if pvar > 1e-8:
                phase_ev_mc[ph_name] = float(1.0 - np.var(py_true - py_pred) / pvar)

    return {
        "actor_eligible_count": int(flat_actor_mask.sum()),
        "critic_eligible_count": int(sum(int(m.sum()) for m in critic_masks)),
        "explained_variance": explained_var,
        "ev_mc": ev_mc,
        "ev_mc_games": int(mc_games_total),
        "mc_rmse": mc_rmse,
        "mc_mae": mc_mae,
        "mc_corr": mc_corr,
        "mc_spearman": mc_spearman,
        "mc_calib_slope": mc_calib_slope,
        "mc_bias": mc_bias,
        "mc_sign_acc": mc_sign_acc,
        "td_err_rms": td_err_rms,
        "role_explained_variance": role_ev,
        "role_ev_mc": role_ev_mc,
        "role_mc_bias": role_mc_bias,
        "role_mc_bias_span": role_mc_bias_span,
        "phase_ev_mc": phase_ev_mc,
        "advantage_std": adv_std,
        "play_raw_adv_std": play_raw_adv_std,
        "wait_raw_adv_std": wait_raw_adv_std,
        "play_norm_adv_mean": play_norm_adv_mean,
        "wait_norm_adv_mean": wait_norm_adv_mean,
        "play_frac": play_frac,
        "play_adv_mc_sign_agree": play_adv_mc_sign_agree,
        "warmup_mc_games": int(warmup_games),
        **rnd_blend_stats,
    }


def _build_microbatch_groups(
    segments: list[dict],
    *,
    mask_key: str,
    batch_segments: int,
    tbptt_chunk: int,
    effective_batch_samples: int,
    rng: np.random.Generator,
    merge_small_tail_group: bool = False,
) -> list[list[tuple[list[dict], int, int, int, int]]]:
    """Group `(segment_batch, start, end, effective_max, eligible_count)` chunks into step groups."""
    eligible_segs = [seg for seg in segments if int(seg[mask_key].sum()) > 0]
    if not eligible_segs:
        return []
    # Shuffle segment order across epochs, then bucket similar lengths inside sliding windows
    # to preserve stochasticity while cutting right-padding waste.
    perm = rng.permutation(len(eligible_segs))
    shuffled = [eligible_segs[i] for i in perm]
    window = max(batch_segments * 4, batch_segments)
    ordered: list[dict] = []
    for w_start in range(0, len(shuffled), window):
        chunk = shuffled[w_start : w_start + window]
        chunk.sort(key=lambda s: len(s["raw_obs"]), reverse=True)
        ordered.extend(chunk)

    chunk_items: list[tuple[list[dict], int, int, int, int]] = []
    for left in range(0, len(ordered), max(1, batch_segments)):
        batch_segs = ordered[left : left + max(1, batch_segments)]
        max_len = max(len(s["raw_obs"]) for s in batch_segs)
        last_needed = 0
        for s in batch_segs:
            nz = np.flatnonzero(s[mask_key])
            if len(nz):
                last_needed = max(last_needed, int(nz[-1]) + 1)
        effective_max = min(max_len, last_needed)
        chunk_length = effective_max if tbptt_chunk == 0 else max(1, tbptt_chunk)
        for start in range(0, effective_max, max(1, chunk_length)):
            end = min(effective_max, start + chunk_length)
            cnt = sum(int(s[mask_key][start:end].sum()) for s in batch_segs)
            chunk_items.append((batch_segs, start, end, effective_max, cnt))

    groups: list[list[tuple[list[dict], int, int, int, int]]] = []
    cur_group: list[tuple[list[dict], int, int, int, int]] = []
    cur_count = 0
    for item in chunk_items:
        cur_group.append(item)
        cur_count += item[4]
        if cur_count >= effective_batch_samples:
            groups.append(cur_group)
            cur_group = []
            cur_count = 0
    if cur_group and cur_count > 0:
        if (
            merge_small_tail_group
            and groups
            and cur_count < max(1, effective_batch_samples // 2)
            and {id(s) for item in groups[-1] for s in item[0]}.isdisjoint(
                {id(s) for item in cur_group for s in item[0]}
            )
        ):
            groups[-1].extend(cur_group)
        else:
            groups.append(cur_group)
    return groups


def _sync_peer_weights(
    dst_model, src_model, dst_device: torch.device, src_device: torch.device
) -> None:
    if src_device.type == "cuda":
        torch.cuda.synchronize(src_device)
    with torch.no_grad():
        for p_dst, p_src in zip(dst_model.parameters(), src_model.parameters(), strict=True):
            p_dst.data.copy_(p_src.data, non_blocking=True)
    if hasattr(dst_model, "mark_weights_updated"):
        dst_model.mark_weights_updated()
    if dst_device.type == "cuda":
        torch.cuda.synchronize(dst_device)


def _reduce_peer_grads(
    dst_model, src_model, dst_device: torch.device, src_device: torch.device
) -> None:
    if src_device.type == "cuda":
        torch.cuda.synchronize(src_device)
    with torch.no_grad():
        for p_dst, p_src in zip(dst_model.parameters(), src_model.parameters(), strict=True):
            if p_src.grad is not None:
                transferred = p_src.grad.to(device=dst_device)
                if p_dst.grad is None:
                    p_dst.grad = transferred
                else:
                    p_dst.grad.add_(transferred)
    src_model.zero_grad(set_to_none=True)


def _shard_group_items(
    group: list[tuple[list[dict], int, int, int, int]],
    seg_last: dict[int, int],
    *,
    can_shard: bool,
) -> tuple[list[tuple[list[dict], int, int, int]], list[tuple[list[dict], int, int, int]]]:
    primary_items: list[tuple[list[dict], int, int, int]] = []
    peer_items: list[tuple[list[dict], int, int, int]] = []
    for item_index, (batch_segs, start, end, eff_max, _) in enumerate(group):
        if can_shard and len(batch_segs) >= 2:
            left_segs = batch_segs[0::2]
            right_segs = batch_segs[1::2]
            left_eff = max((seg_last[id(s)] for s in left_segs), default=0)
            right_eff = max((seg_last[id(s)] for s in right_segs), default=0)
            if start < left_eff:
                primary_items.append((left_segs, start, min(end, left_eff), left_eff))
            if start < right_eff:
                peer_items.append((right_segs, start, min(end, right_eff), right_eff))
        elif can_shard and start == 0 and end == eff_max and item_index % 2:
            # An entire one-episode item has no recurrent state dependency on
            # another item; distribute these too when using memory-light B=1.
            peer_items.append((batch_segs, start, end, eff_max))
        else:
            primary_items.append((batch_segs, start, end, eff_max))
    return primary_items, peer_items


def _macro_logp_from_joint(joint_logp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized joint logp `[N, 2307]` and 7-way macro logp `[N, 7]` (`WAIT, slot0..3, abil0..1`)."""
    joint = torch.log_softmax(joint_logp.float(), dim=-1)
    tiles_j = joint[..., 1:2305].reshape(*joint.shape[:-1], 4, 576)
    slot_legal = (tiles_j > -1e5).any(dim=-1, keepdim=True)
    safe_tiles_j = torch.where(slot_legal, tiles_j, torch.zeros_like(tiles_j))
    slot_lp = torch.where(
        slot_legal.squeeze(-1),
        safe_tiles_j.logsumexp(-1),
        torch.full_like(joint[..., 1:5], float("-inf")),
    )
    return joint, torch.cat((joint[..., :1], slot_lp, joint[..., 2305:2307]), dim=-1)


def _dual_asymmetric_surrogate(
    log_ratio: torch.Tensor,
    adv: torch.Tensor,
    clip_low: float,
    clip_high: float,
    dual_c: float | None = None,
) -> torch.Tensor:
    """Clipped PPO objective term (`+surr` to maximize) with DAPO Clip-Higher and Ye et al. Dual-Clip."""
    ratio = log_ratio.clamp(-20.0, 20.0).exp()
    unclipped = ratio * adv
    clipped = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv
    surr = torch.minimum(unclipped, clipped)
    if dual_c is not None and dual_c > 1.0:
        surr = torch.where(adv < 0, torch.maximum(surr, float(dual_c) * adv), surr)
    return surr


def _cfg_needs_reference_dist(cfg: StatePPOConfig, lr_controller=None) -> bool:
    return bool(
        cfg.reference_kl_coef > 0
        or (cfg.target_card_kl is not None and cfg.target_tile_kl is not None)
        or lr_controller is not None
        or getattr(cfg, "decoupled_action_clip", False)
    )


def _actor_run_items(
    actor,
    behavior,
    optimizer,
    adapter,
    items: list[tuple[list[dict], int, int, int]],
    seg_states: dict[int, tuple[object, object | None]],
    seg_last: dict[int, int],
    seg_actor_prefix: dict[int, np.ndarray],
    cfg: StatePPOConfig,
    *,
    device: torch.device,
    hand_indices: np.ndarray,
    ref_cache_per_seg: dict[int, object] | None,
    anchor_cache_per_seg: dict[int, object] | None = None,
    seg_play_prefix: dict[int, np.ndarray] | None = None,
    shared_critic: bool,
    actor_enabled: bool,
    val_weight: float,
    loss_scale: float = 1.0,
    check_init_logp: bool = False,
    force_need_ref: bool = False,
) -> dict:
    """Run actor (+ optional shared value) forward/backward for `(segs, start, end, eff_max)` items."""
    raw_actor = actor.module if hasattr(actor, "module") else actor
    need_inline_behavior = (
        actor_enabled
        and ref_cache_per_seg is None
        and (force_need_ref or _cfg_needs_reference_dist(cfg))
        and behavior is not None
    )
    grp_samples = 0
    grp_val_samples = 0
    # Accumulate all 14 scalar metrics on GPU; 1 single `.tolist()` sync at end of `_actor_run_items`!
    acc_gpu = torch.zeros(14, dtype=torch.float64, device=device)
    init_errs: list[float] = []

    for batch_segs, start, end, _eff_max in items:
        h0_a_list = []
        h0_b_list = []
        for s in batch_segs:
            cached = seg_states.get(id(s))
            if cached is not None:
                a_s, b_s = cached
            else:
                a_s = (
                    s["h0_actor"]
                    if s.get("h0_actor") is not None
                    else raw_actor.initial_state(1, device=device)
                )
                b_s = (
                    (
                        s["h0_behavior"]
                        if s.get("h0_behavior") is not None
                        else behavior.initial_state(1, device=device)
                    )
                    if need_inline_behavior
                    else None
                )
            h0_a_list.append(a_s)
            if need_inline_behavior:
                h0_b_list.append(b_s)

        a_state = rebind_memory(stack_memories(h0_a_list, device=device), raw_actor)
        b_state = (
            rebind_memory(stack_memories(h0_b_list, device=device), behavior)
            if need_inline_behavior
            else None
        )

        ht, et, emt, tmt, hdt, _ = _adapt_segment_batch(
            batch_segs, adapter, start=start, end=end, device=device, hand_indices=hand_indices
        )
        span_max = end - start
        lt_cached = _gpu_legal_batch(batch_segs, start, end, device, raw_actor.cfg.action_count)
        legal_np = None if lt_cached is not None else np.zeros((len(batch_segs), span_max, raw_actor.cfg.action_count), dtype=bool)
        if legal_np is not None:
            legal_np[..., 0] = True
        actor_mask_np = np.zeros((len(batch_segs), span_max), dtype=bool)
        critic_mask_np = np.zeros((len(batch_segs), span_max), dtype=bool)
        actions_np = np.zeros((len(batch_segs), span_max), dtype=np.int64)
        old_lp_np = np.zeros((len(batch_segs), span_max), dtype=np.float32)
        adv_np = np.zeros((len(batch_segs), span_max), dtype=np.float32)
        ret_np = np.zeros((len(batch_segs), span_max), dtype=np.float32)

        ref_slices = []
        ref_tile_slices = []
        anchor_slices = []
        anchor_tile_slices = []
        compact_ref_mode = False
        compact_anc_mode = False
        for pos, seg in enumerate(batch_segs):
            if start < len(seg["raw_obs"]):
                seg_end = min(len(seg["raw_obs"]), end)
                span = seg_end - start
                if legal_np is not None:
                    legal_np[pos, :span] = seg["legal_masks"][start:seg_end]
                if actor_enabled:
                    actor_mask_np[pos, :span] = seg["actor_mask"][start:seg_end]
                critic_mask_np[pos, :span] = seg["critic_mask"][start:seg_end]
                actions_np[pos, :span] = seg["actions"][start:seg_end]
                old_lp_np[pos, :span] = seg["old_log_probs"][start:seg_end]
                adv_np[pos, :span] = seg["advantages"][start:seg_end]
                ret_np[pos, :span] = seg["returns"][start:seg_end]
                if actor_enabled and (
                    (ref_cache_per_seg is not None and id(seg) in ref_cache_per_seg)
                    or (anchor_cache_per_seg is not None and id(seg) in anchor_cache_per_seg)
                ):
                    pref = seg_actor_prefix[id(seg)]
                    lo = int(pref[start - 1]) if start > 0 else 0
                    hi = int(pref[seg_end - 1])
                    if hi > lo:
                        p_lo = p_hi = 0
                        if seg_play_prefix is not None and id(seg) in seg_play_prefix:
                            ppref = seg_play_prefix[id(seg)]
                            p_lo = int(ppref[start - 1]) if start > 0 else 0
                            p_hi = int(ppref[seg_end - 1])
                        if ref_cache_per_seg is not None and id(seg) in ref_cache_per_seg:
                            rc_item = ref_cache_per_seg[id(seg)]
                            if isinstance(rc_item, tuple):
                                compact_ref_mode = True
                                ref_slices.append(rc_item[0][lo:hi])
                                if p_hi > p_lo:
                                    ref_tile_slices.append(rc_item[1][p_lo:p_hi])
                            else:
                                ref_slices.append(rc_item[lo:hi])
                        if anchor_cache_per_seg is not None and id(seg) in anchor_cache_per_seg:
                            ac_item = anchor_cache_per_seg[id(seg)]
                            if isinstance(ac_item, tuple):
                                compact_anc_mode = True
                                anchor_slices.append(ac_item[0][lo:hi])
                                if p_hi > p_lo:
                                    anchor_tile_slices.append(ac_item[1][p_lo:p_hi])
                            else:
                                anchor_slices.append(ac_item[lo:hi])

        has_actor = actor_enabled and bool(actor_mask_np.any())
        has_value_loss = shared_critic and bool(critic_mask_np.any())

        if not has_actor and not has_value_loss:
            # Only advance temporal state; zero tile legals so placement head is skipped.
            lt = torch.zeros((len(batch_segs), span_max, raw_actor.cfg.action_count), dtype=torch.bool, device=device)
            lt[..., 0] = True
            with torch.no_grad(), _amp_context(device, cfg.precision):
                _, _, next_a = actor.forward_state(
                    ht, et, emt, lt, state=a_state, hand_card_ids=hdt, time_mask=tmt, compute_value=False
                )
                if b_state is not None:
                    _, _, b_state = behavior.forward_state(
                        ht, et, emt, lt, state=b_state, hand_card_ids=hdt, time_mask=tmt, compute_value=False
                    )
                    b_state = behavior.detach_state(b_state)
            next_a_det = raw_actor.detach_state(next_a)
            for pos, seg in enumerate(batch_segs):
                if end < seg_last[id(seg)]:
                    seg_states[id(seg)] = (
                        slice_memory(next_a_det, [pos], device=device, detach=True, trim_gqa=True),
                        slice_memory(b_state, [pos], device=device, detach=True, trim_gqa=True)
                        if b_state is not None
                        else None,
                    )
                else:
                    seg_states.pop(id(seg), None)
            continue

        if lt_cached is not None:
            lt = lt_cached
            if (~actor_mask_np).any():
                non_act_t = torch.as_tensor(~actor_mask_np, device=device)
                lt = lt.clone()
                lt[non_act_t, 1:] = False
                lt[non_act_t, 0] = True
        else:
            if (~actor_mask_np).any():
                # Non-actor frames only advance temporal state; never read placement logits there.
                legal_np[~actor_mask_np, 1:] = False
                legal_np[~actor_mask_np, 0] = True
            lt = torch.as_tensor(legal_np, device=device)
        use_play_only = bool(getattr(cfg, "play_only_placement", False)) and hasattr(raw_actor, "learned_placement")
        use_compact = (
            use_play_only
            and hasattr(raw_actor, "forward_state_compact")
            and (actor is raw_actor)
            and (b_state is None)
            and (not ref_slices or compact_ref_mode)
            and (not anchor_slices or compact_anc_mode)
        )
        place_kwargs: dict[str, Any] = {}
        play_mask_np = None
        play_slots_np = None
        if use_play_only:
            play_mask_np = actor_mask_np & (actions_np >= 1) & (actions_np < 2305)
            play_slots_np = np.where(play_mask_np, (actions_np - 1) // 576, 0).astype(np.int64, copy=False)
            place_kwargs = {
                "placement_mask": torch.as_tensor(play_mask_np, device=device),
                "placement_slots": torch.as_tensor(play_slots_np, dtype=torch.long, device=device),
                "allow_selective_placement": True,
            }

        logp = None
        c_card_lp = c_card_leg = c_play_tile_lp = c_play_tile_leg = None
        with _amp_context(device, cfg.precision):
            if use_compact:
                c_card_lp, c_card_leg, c_play_tile_lp, c_play_tile_leg, values, next_a = (
                    raw_actor.forward_state_compact(
                        ht,
                        et,
                        emt,
                        lt,
                        state=a_state,
                        hand_card_ids=hdt,
                        time_mask=tmt,
                        compute_value=shared_critic,
                        play_mask=place_kwargs["placement_mask"],
                        play_slots=place_kwargs["placement_slots"],
                    )
                )
            else:
                logp, values, next_a = actor.forward_state(
                    ht,
                    et,
                    emt,
                    lt,
                    state=a_state,
                    hand_card_ids=hdt,
                    time_mask=tmt,
                    compute_value=shared_critic,
                    **place_kwargs,
                )
        next_a_det = raw_actor.detach_state(next_a)
        del next_a

        ref_logp_selected = None
        ref_compact_selected = None
        if b_state is not None:
            with torch.no_grad(), _amp_context(device, cfg.precision):
                ref_full, _, next_b = behavior.forward_state(
                    ht, et, emt, lt, state=b_state, hand_card_ids=hdt, time_mask=tmt, compute_value=False,
                    **place_kwargs,
                )
            b_state = behavior.detach_state(next_b)
            del next_b
            if has_actor:
                ref_logp_selected = ref_full[torch.as_tensor(actor_mask_np, device=device)].float()
            del ref_full
        elif ref_slices:
            if compact_ref_mode:
                rc_c = torch.cat(ref_slices, dim=0).to(device=device, dtype=torch.float32)
                rc_t = (
                    torch.cat(ref_tile_slices, dim=0).to(device=device, dtype=torch.float32)
                    if ref_tile_slices
                    else rc_c.new_zeros((0, 576))
                )
                ref_compact_selected = (rc_c, rc_t)
            else:
                ref_logp_selected = torch.cat(ref_slices, dim=0).to(device=device, dtype=torch.float32)

        chunk_loss = (c_card_lp if use_compact else logp).new_zeros(())
        c_actor = int(actor_mask_np.sum())
        if c_actor > 0:
            sel_t = torch.as_tensor(actor_mask_np, device=device)
            sel_actions = torch.as_tensor(actions_np[actor_mask_np], dtype=torch.long, device=device)
            sel_old_lp = torch.as_tensor(old_lp_np[actor_mask_np], dtype=torch.float32, device=device)
            sel_adv = torch.as_tensor(adv_np[actor_mask_np], dtype=torch.float32, device=device)
            separate_entropy = cfg.card_entropy_coef is not None and cfg.tile_entropy_coef is not None
            train_entropy = (cfg.card_entropy_coef or cfg.tile_entropy_coef) if separate_entropy else cfg.entropy_coef

            if use_compact:
                anc_compact_selected = None
                if anchor_slices:
                    ac_c = torch.cat(anchor_slices, dim=0).to(device=device, dtype=torch.float32)
                    ac_t = (
                        torch.cat(anchor_tile_slices, dim=0).to(device=device, dtype=torch.float32)
                        if anchor_tile_slices
                        else ac_c.new_zeros((0, 576))
                    )
                    anc_compact_selected = (ac_c, ac_t)
                fm = factorized_metrics_compact(
                    c_card_lp[sel_t],
                    c_card_leg[sel_t],
                    c_play_tile_lp,
                    c_play_tile_leg,
                    sel_actions,
                    ref_compact_selected,
                    anc_compact_selected,
                    anchor_card_forward_weight=float(getattr(cfg, "anchor_card_forward_weight", 0.5)),
                    detach_entropy=not bool(train_entropy),
                )
                new_chosen_lp = fm["new_chosen_lp"]
                has_ref = ref_compact_selected is not None
                has_anc = anc_compact_selected is not None
            else:
                sel_logp = logp[sel_t].float()
                new_chosen_lp = sel_logp.gather(-1, sel_actions[:, None]).squeeze(-1)
                anchor_logp_selected = (
                    torch.cat(anchor_slices, dim=0).to(device=device, dtype=torch.float32) if anchor_slices else None
                )
                fm = factorized_metrics_single_pass(
                    sel_logp,
                    ref_logp_selected,
                    anchor_logp_selected,
                    anchor_card_forward_weight=float(getattr(cfg, "anchor_card_forward_weight", 0.5)),
                    detach_entropy=not bool(train_entropy),
                    play_only_actions=sel_actions if use_play_only else None,
                )
                has_ref = ref_logp_selected is not None
                has_anc = anchor_logp_selected is not None

            if check_init_logp:
                init_err = float((new_chosen_lp - sel_old_lp).abs().max().detach().cpu())
                init_errs.append(init_err)
                if cfg.max_initial_logp_error is not None and (
                    not math.isfinite(init_err) or init_err > cfg.max_initial_logp_error
                ):
                    import os
                    debug_path = os.environ.get("CRRL_LOGP_DEBUG")
                    if debug_path:
                        torch.save({"header": ht.detach().cpu(), "entities": et.detach().cpu(),
                            "entity_mask": emt.detach().cpu(), "legal": lt.detach().cpu(),
                            "hands": hdt.detach().cpu(), "time_mask": tmt.detach().cpu(),
                            "actions": actions_np, "old_logp": old_lp_np, "actor_mask": actor_mask_np,
                            "start": start, "end": end,
                            "h0": clone_memory(a_state, device="cpu", detach=True, trim_gqa=True),
                            "episode_ids": [s["episode_id"] for s in batch_segs]}, debug_path+"."+str(device).replace(":","_")+".pt")
                    raise NonRetryableTrainingError(
                        f"Actor initial log-prob mismatch {init_err:.6f} exceeds limit {cfg.max_initial_logp_error}; "
                        f"device={device} chunk={start}:{end} episodes={[s['episode_id'] for s in batch_segs]}"
                    )

            log_ratio = new_chosen_lp - sel_old_lp
            ratio = log_ratio.clamp(-20.0, 20.0).exp()
            clip_low = float(cfg.clip_coef)
            clip_high = float(cfg.clip_coef if getattr(cfg, "clip_coef_high", None) is None else cfg.clip_coef_high)
            dual_c = getattr(cfg, "dual_clip_coef", None)

            if getattr(cfg, "decoupled_action_clip", False) and has_ref:
                if use_compact:
                    macro_log_ratio = fm["new_macro_chosen"] - fm["ref_macro_chosen"]
                    surr_macro = _dual_asymmetric_surrogate(
                        macro_log_ratio, sel_adv, clip_low, clip_high, dual_c
                    )
                    play_idx = fm["play_idx"]
                    if play_idx.numel() > 0:
                        tile_log_ratio = fm["new_tile_chosen"] - fm["ref_tile_chosen"]
                        surr_tile = _dual_asymmetric_surrogate(
                            tile_log_ratio, sel_adv[play_idx], clip_low, clip_high, dual_c
                        )
                        policy_loss = -(surr_macro.sum() + surr_tile.sum()) / float(c_actor)
                    else:
                        policy_loss = -surr_macro.mean()
                else:
                    new_norm_lp, new_macro_lp = fm["new_norm"], fm["new_card"]
                    old_norm_lp, old_macro_lp = fm["ref_norm"], fm["ref_card"]
                    macro_idx = torch.where(
                        sel_actions == 0,
                        torch.zeros_like(sel_actions),
                        torch.where(
                            sel_actions < 2305,
                            1 + torch.div(sel_actions - 1, 576, rounding_mode="floor"),
                            5 + (sel_actions - 2305),
                        ),
                    )
                    new_macro_chosen = new_macro_lp.gather(-1, macro_idx[:, None]).squeeze(-1)
                    old_macro_chosen = old_macro_lp.gather(-1, macro_idx[:, None]).squeeze(-1)
                    macro_log_ratio = new_macro_chosen - old_macro_chosen
                    surr_macro = _dual_asymmetric_surrogate(
                        macro_log_ratio, sel_adv, clip_low, clip_high, dual_c
                    )
                    play_idx = torch.nonzero((sel_actions >= 1) & (sel_actions < 2305), as_tuple=False).squeeze(-1)
                    if play_idx.numel() > 0:
                        new_play_joint = new_norm_lp[play_idx].gather(-1, sel_actions[play_idx, None]).squeeze(-1)
                        old_play_joint = old_norm_lp[play_idx].gather(-1, sel_actions[play_idx, None]).squeeze(-1)
                        tile_log_ratio = (new_play_joint - new_macro_chosen[play_idx]) - (
                            old_play_joint - old_macro_chosen[play_idx]
                        )
                        surr_tile = _dual_asymmetric_surrogate(
                            tile_log_ratio, sel_adv[play_idx], clip_low, clip_high, dual_c
                        )
                        policy_loss = -(surr_macro.sum() + surr_tile.sum()) / float(c_actor)
                    else:
                        policy_loss = -surr_macro.mean()
            else:
                surr = _dual_asymmetric_surrogate(log_ratio, sel_adv, clip_low, clip_high, dual_c)
                policy_loss = -surr.mean()

            card_h_mean = fm["card_h"].mean()
            tile_h_mean = fm["tile_h"].mean()
            entropy_mean = card_h_mean + tile_h_mean
            if separate_entropy:
                entropy_term = cfg.card_entropy_coef * card_h_mean + cfg.tile_entropy_coef * tile_h_mean
            else:
                entropy_term = cfg.entropy_coef * entropy_mean
            play_slot_ent_c = float(getattr(cfg, "play_slot_entropy_coef", 0.0) or 0.0)
            if play_slot_ent_c > 0.0:
                if use_compact:
                    slot_lp_raw = c_card_lp[sel_t][:, 1:5].float()
                    slot_leg_b = c_card_leg[sel_t][:, 1:5].bool()
                else:
                    slot_lp_raw = fm["new_card"][:, 1:5].float()
                    slot_leg_b = torch.isfinite(slot_lp_raw) & (slot_lp_raw > -1e8)
                multi_s = slot_leg_b.sum(dim=-1) >= 2
                if multi_s.any():
                    s_masked = slot_lp_raw[multi_s].masked_fill(~slot_leg_b[multi_s], -1e9)
                    s_cond_lp = torch.log_softmax(s_masked, dim=-1)
                    s_cond_p = torch.where(slot_leg_b[multi_s], s_cond_lp.exp(), torch.zeros_like(s_cond_lp))
                    s_cond_h = -(
                        s_cond_p * torch.where(slot_leg_b[multi_s], s_cond_lp, torch.zeros_like(s_cond_lp))
                    ).sum(dim=-1).mean()
                    entropy_term = entropy_term + play_slot_ent_c * s_cond_h

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                clipped_mask = (ratio < (1.0 - clip_low)) | (ratio > (1.0 + clip_high))
                clip_frac = clipped_mask.float().mean()
                ratio_mean = ratio.mean()

            if has_ref:
                card_kl_mean = fm["ref_card_kl"].mean()
                tile_kl_mean = fm["ref_tile_kl"].mean()
                ref_kl = card_kl_mean + tile_kl_mean
            else:
                card_kl_mean = torch.zeros_like(approx_kl)
                tile_kl_mean = torch.zeros_like(approx_kl)
                ref_kl = torch.zeros_like(approx_kl)

            if has_anc:
                anc_card_kl_t = fm["anc_card_kl"]
                cond_play_w = float(getattr(cfg, "anchor_cond_play_kl_weight", 0.0) or 0.0)
                if cond_play_w > 0.0 and "anc_cond_play_kl" in fm:
                    anc_card_kl_t = anc_card_kl_t + cond_play_w * fm["anc_cond_play_kl"]
                anc_tile_kl_t = fm["anc_tile_kl"]
                anc_card_kl_mean = anc_card_kl_t.mean()
                anc_tile_kl_mean = anc_tile_kl_t.mean()
                anchor_kl = anc_card_kl_mean + anc_tile_kl_mean
                wait_tile_w = float(getattr(cfg, "anchor_wait_tile_kl_weight", 1.0))
                if wait_tile_w != 1.0 and not use_play_only:
                    is_tile_play = (sel_actions >= 1) & (sel_actions < 2305)
                    eff_anc_tile_kl_t = torch.where(
                        is_tile_play, anc_tile_kl_t, anc_tile_kl_t * wait_tile_w
                    )
                else:
                    eff_anc_tile_kl_t = anc_tile_kl_t
            else:
                if cfg.anchor_kl_coef > 0 and actor_enabled:
                    raise NonRetryableTrainingError(
                        "anchor_kl_coef > 0 but anchor_slices is empty for active actor chunk"
                    )
                anc_card_kl_mean = torch.zeros_like(approx_kl)
                anc_tile_kl_mean = torch.zeros_like(approx_kl)
                anchor_kl = torch.zeros_like(approx_kl)
                eff_anc_tile_kl_t = None

            actor_chunk_loss = policy_loss - entropy_term
            if cfg.reference_kl_coef > 0 and has_ref:
                actor_chunk_loss = actor_chunk_loss + cfg.reference_kl_coef * ref_kl
            if cfg.anchor_kl_coef > 0 and anchor_slices and eff_anc_tile_kl_t is not None:
                dz = float(getattr(cfg, "anchor_kl_deadzone", 0.0) or 0.0)
                if getattr(cfg, "anchor_per_frame_deadzone", False):
                    per_frame_anc = anc_card_kl_t + eff_anc_tile_kl_t
                    eff_anchor_kl = (
                        torch.clamp_min(per_frame_anc - dz, 0.0).mean()
                        if dz > 0.0
                        else per_frame_anc.mean()
                    )
                else:
                    raw_eff_anc = anc_card_kl_mean + eff_anc_tile_kl_t.mean()
                    eff_anchor_kl = torch.clamp_min(raw_eff_anc - dz, 0.0) if dz > 0.0 else raw_eff_anc
                actor_chunk_loss = actor_chunk_loss + cfg.anchor_kl_coef * eff_anchor_kl
            chunk_loss = chunk_loss + actor_chunk_loss * float(c_actor)

            grp_samples += c_actor
            with torch.no_grad():
                step_vec = torch.stack((
                    policy_loss.detach(), entropy_mean.detach(), card_h_mean.detach(),
                    tile_h_mean.detach(), approx_kl.detach(), card_kl_mean.detach(),
                    tile_kl_mean.detach(), ref_kl.detach(), anchor_kl.detach(),
                    anc_card_kl_mean.detach(), anc_tile_kl_mean.detach(),
                    clip_frac.detach(), ratio_mean.detach(),
                )).to(torch.float64) * float(c_actor)
                acc_gpu[:13].add_(step_vec)

        c_val = int(critic_mask_np.sum()) if shared_critic else 0
        if shared_critic and c_val > 0:
            val_mask = torch.as_tensor(critic_mask_np, device=device)
            v_pred = values[val_mask].float()
            v_ret = torch.as_tensor(ret_np[critic_mask_np], dtype=torch.float32, device=device)
            v_loss = 0.5 * (v_pred - v_ret).square().mean()
            chunk_loss = chunk_loss + cfg.value_coef * v_loss * float(c_val) * val_weight
            acc_gpu[13].add_(v_loss.detach().to(torch.float64) * float(c_val))
            grp_val_samples += c_val

        if optimizer is not None:
            backward_loss(chunk_loss, optimizer)
        else:
            (chunk_loss * float(loss_scale)).backward()
        del chunk_loss, logp, c_card_lp, c_play_tile_lp, values

        # Slice next recurrent states only after backward frees forward activations.
        for pos, seg in enumerate(batch_segs):
            if end < seg_last[id(seg)]:
                seg_states[id(seg)] = (
                    slice_memory(next_a_det, [pos], device=device, detach=True, trim_gqa=True),
                    slice_memory(b_state, [pos], device=device, detach=True, trim_gqa=True)
                    if b_state is not None
                    else None,
                )
            else:
                seg_states.pop(id(seg), None)
        del next_a_det, b_state

    vals_cpu = acc_gpu.tolist()
    return {
        "samples": grp_samples,
        "val_samples": grp_val_samples,
        "policy_loss": vals_cpu[0],
        "value_loss": vals_cpu[13],
        "entropy": vals_cpu[1],
        "card_entropy": vals_cpu[2],
        "tile_entropy": vals_cpu[3],
        "approx_kl": vals_cpu[4],
        "card_kl": vals_cpu[5],
        "tile_kl": vals_cpu[6],
        "ref_kl": vals_cpu[7],
        "anchor_kl": vals_cpu[8],
        "anchor_card_kl": vals_cpu[9],
        "anchor_tile_kl": vals_cpu[10],
        "clip_frac": vals_cpu[11],
        "ratio": vals_cpu[12],
        "init_errs": init_errs,
    }


def _build_actor_logp_cache(
    model,
    adapter,
    segments: list[dict],
    cfg: StatePPOConfig,
    *,
    model_device: torch.device,
    store_device: torch.device,
    h0_key: str,
    hand_indices: np.ndarray,
    rollout_check: list[float] | None = None,
) -> dict[int, torch.Tensor]:
    """Precompute selected-step FP16 log-probs for a frozen reference or anchor policy."""
    cache_per_seg: dict[int, torch.Tensor] = {}
    eligible_segs = [seg for seg in segments if int(seg["actor_mask"].sum()) > 0]
    if not eligible_segs:
        return cache_per_seg
    raw_model = model.module if hasattr(model, "module") else model
    action_count = raw_model.cfg.action_count
    was_training = raw_model.training
    raw_model.eval()
    order = sorted(eligible_segs, key=lambda s: len(s["raw_obs"]), reverse=True)
    ctx = torch.cuda.device(model_device) if model_device.type == "cuda" else nullcontext()
    errors = []
    try:
        with ctx, torch.inference_mode():
            use_play_only_cache = bool(getattr(cfg, "play_only_placement", False)) and hasattr(raw_model, "learned_placement")
            use_compact_cache = use_play_only_cache and hasattr(raw_model, "forward_state_compact")
            cache_batch = (
                max(128, int(cfg.critic_batch_size or 32))
                if ((rollout_check is None or use_play_only_cache) and model_device.type == "cuda")
                else max(1, cfg.actor_batch_size)
            )
            cache_chunk = max(512, int(cfg.tbptt_chunk)) if model_device.type == "cuda" else max(1, cfg.tbptt_chunk)
            use_fp32_cache = (
                use_compact_cache
                or (
                    store_device.type == "cuda"
                    and torch.cuda.mem_get_info(store_device)[0] > 8 * 1024**3
                )
            )
            for left in range(0, len(order), cache_batch):
                batch_segs = order[left : left + cache_batch]
                h0s = [
                    seg[h0_key]
                    if seg.get(h0_key) is not None
                    else raw_model.initial_state(1, device=model_device)
                    for seg in batch_segs
                ]
                state = rebind_memory(stack_memories(h0s, device=model_device), raw_model)
                last_needed = max(int(np.flatnonzero(s["actor_mask"])[-1]) + 1 for s in batch_segs)
                seg_chunks = [[] for _ in batch_segs]
                seg_tile_chunks = [[] for _ in batch_segs] if use_compact_cache else None
                for start in range(0, last_needed, cache_chunk):
                    end = min(last_needed, start + cache_chunk)
                    ht, et, emt, tmt, hdt, _ = _adapt_segment_batch(
                        batch_segs, adapter, start=start, end=end, device=model_device, hand_indices=hand_indices
                    )
                    lt_c = _gpu_legal_batch(batch_segs, start, end, model_device, action_count)
                    legal_np = None if lt_c is not None else np.zeros((len(batch_segs), end - start, action_count), dtype=bool)
                    if legal_np is not None:
                        legal_np[..., 0] = True
                    non_act_np = np.zeros((len(batch_segs), end - start), dtype=bool)
                    play_mask_np = np.zeros((len(batch_segs), end - start), dtype=bool) if use_play_only_cache else None
                    play_slots_np = np.zeros((len(batch_segs), end - start), dtype=np.int64) if use_play_only_cache else None
                    seg_play_counts = [0] * len(batch_segs)
                    for pos, seg in enumerate(batch_segs):
                        if start < len(seg["legal_masks"]):
                            seg_end = min(len(seg["legal_masks"]), end)
                            span = seg_end - start
                            m_act = seg["actor_mask"][start:seg_end]
                            skip_tile = ~m_act
                            non_act_np[pos, :span] = skip_tile
                            if legal_np is not None:
                                seg_legal = seg["legal_masks"][start:seg_end].copy()
                                if skip_tile.any():
                                    seg_legal[skip_tile, 1:] = False
                                    seg_legal[skip_tile, 0] = True
                                legal_np[pos, :span] = seg_legal
                            if use_play_only_cache:
                                act_sl = seg["actions"][start:seg_end]
                                pm = m_act & (act_sl >= 1) & (act_sl < 2305)
                                play_mask_np[pos, :span] = pm
                                p_cnt = int(pm.sum())
                                seg_play_counts[pos] = p_cnt
                                if p_cnt > 0:
                                    play_slots_np[pos, :span] = np.where(pm, (act_sl - 1) // 576, 0)
                    if lt_c is not None:
                        lt = lt_c
                        if non_act_np.any():
                            lt = lt.clone()
                            na_t = torch.as_tensor(non_act_np, device=model_device)
                            lt[na_t, 1:] = False
                            lt[na_t, 0] = True
                    else:
                        lt = torch.as_tensor(legal_np, device=model_device)
                    if use_compact_cache:
                        pm_t = torch.as_tensor(play_mask_np, device=model_device)
                        ps_t = torch.as_tensor(play_slots_np, dtype=torch.long, device=model_device)
                        with _amp_context(model_device, cfg.precision):
                            c_lp, _, p_tile_lp, _, _, state = raw_model.forward_state_compact(
                                ht, et, emt, lt, state=state, hand_card_ids=hdt, time_mask=tmt,
                                compute_value=False, play_mask=pm_t, play_slots=ps_t,
                            )
                        state = raw_model.detach_state(state)
                        p_cursor = 0
                        for pos, seg in enumerate(batch_segs):
                            if start < len(seg["raw_obs"]):
                                seg_end = min(len(seg["raw_obs"]), end)
                                m_slice = seg["actor_mask"][start:seg_end]
                                p_cnt = seg_play_counts[pos]
                                tile_sl = p_tile_lp[p_cursor : p_cursor + p_cnt]
                                p_cursor += p_cnt
                                if m_slice.any():
                                    card_sl = c_lp[pos, : seg_end - start][
                                        torch.as_tensor(m_slice, device=model_device)
                                    ]
                                    if rollout_check is not None:
                                        selected = torch.as_tensor(
                                            seg["actions"][start:seg_end][m_slice],
                                            device=model_device, dtype=torch.long,
                                        )
                                        old = torch.as_tensor(
                                            seg["old_log_probs"][start:seg_end][m_slice],
                                            device=model_device, dtype=torch.float32,
                                        )
                                        macro_i = torch.where(
                                            selected == 0,
                                            torch.zeros_like(selected),
                                            torch.where(
                                                selected < 2305,
                                                1 + torch.div(selected - 1, 576, rounding_mode="floor"),
                                                5 + (selected - 2305),
                                            ),
                                        )
                                        chosen_lp = card_sl.gather(-1, macro_i[:, None]).squeeze(-1)
                                        if p_cnt > 0:
                                            p_idx = torch.nonzero(
                                                (selected >= 1) & (selected < 2305), as_tuple=False
                                            ).squeeze(-1)
                                            t_idx = (selected[p_idx] - 1) % 576
                                            chosen_lp = chosen_lp.index_add(
                                                0, p_idx, tile_sl.gather(-1, t_idx[:, None]).squeeze(-1)
                                            )
                                        errors.append((chosen_lp - old).abs().amax())
                                    card_out = card_sl.float() if use_fp32_cache else card_sl.to(torch.float16)
                                    tile_out = tile_sl.float() if use_fp32_cache else tile_sl.to(torch.float16)
                                    if store_device.type == "cuda":
                                        seg_chunks[pos].append(card_out.to(device=store_device, non_blocking=True))
                                        if p_cnt > 0:
                                            seg_tile_chunks[pos].append(tile_out.to(device=store_device, non_blocking=True))
                                    else:
                                        seg_chunks[pos].append(card_out.cpu())
                                        if p_cnt > 0:
                                            seg_tile_chunks[pos].append(tile_out.cpu())
                    else:
                        c_place_kwargs: dict[str, Any] = {}
                        if use_play_only_cache:
                            c_place_kwargs = {
                                "placement_mask": torch.as_tensor(play_mask_np, device=model_device),
                                "placement_slots": torch.as_tensor(play_slots_np, dtype=torch.long, device=model_device),
                                "allow_selective_placement": True,
                            }
                        with _amp_context(model_device, cfg.precision):
                            logp, _, state = model.forward_state(
                                ht, et, emt, lt, state=state, hand_card_ids=hdt, time_mask=tmt, compute_value=False,
                                **c_place_kwargs,
                            )
                        state = raw_model.detach_state(state)
                        for pos, seg in enumerate(batch_segs):
                            if start < len(seg["raw_obs"]):
                                seg_end = min(len(seg["raw_obs"]), end)
                                m_slice = seg["actor_mask"][start:seg_end]
                                if m_slice.any():
                                    ref_t = logp[pos, : seg_end - start][
                                        torch.as_tensor(m_slice, device=model_device)
                                    ]
                                    if rollout_check is not None:
                                        selected = torch.as_tensor(seg["actions"][start:seg_end][m_slice],
                                                                   device=model_device, dtype=torch.long)
                                        old = torch.as_tensor(seg["old_log_probs"][start:seg_end][m_slice],
                                                              device=model_device, dtype=torch.float32)
                                        errors.append((ref_t.gather(1, selected[:, None]).squeeze(1) - old).abs().amax())
                                    ref_t = ref_t.float() if use_fp32_cache else ref_t.to(torch.float16)
                                    if store_device.type == "cuda":
                                        seg_chunks[pos].append(ref_t.to(device=store_device, non_blocking=True))
                                    else:
                                        seg_chunks[pos].append(ref_t.cpu())
                for pos, seg in enumerate(batch_segs):
                    if seg_chunks[pos]:
                        if use_compact_cache:
                            c_cat = torch.cat(seg_chunks[pos], dim=0)
                            t_cat = (
                                torch.cat(seg_tile_chunks[pos], dim=0)
                                if seg_tile_chunks[pos]
                                else c_cat.new_zeros((0, 576))
                            )
                            cache_per_seg[id(seg)] = (c_cat, t_cat)
                        else:
                            cache_per_seg[id(seg)] = torch.cat(seg_chunks[pos], dim=0)
            if errors:
                max_error = float(torch.stack(errors).amax())
                rollout_check.append(max_error)
                if not math.isfinite(max_error) or max_error > cfg.max_initial_logp_error:
                    raise NonRetryableTrainingError(
                        f"Frozen behavior rollout log-prob mismatch {max_error:.6f} "
                        f"exceeds limit {cfg.max_initial_logp_error}; checked all actor rows before updating"
                    )
            if model_device.type == "cuda":
                torch.cuda.synchronize(model_device)
            if store_device != model_device and store_device.type == "cuda":
                torch.cuda.synchronize(store_device)
    finally:
        if was_training:
            raw_model.train()
    return cache_per_seg


def _run_actor_optimization(
    actor,
    behavior,
    actor_optimizer,
    adapter,
    segments: list[dict],
    cfg: StatePPOConfig,
    *,
    device: torch.device,
    rng: np.random.Generator,
    shared_critic: bool = False,
    actor_enabled: bool = True,
    lr_controller=None,
    peer_actor=None,
    peer_device: torch.device | None = None,
    peer_behavior=None,
    peer_ready_event: threading.Event | None = None,
    anchor_cache_per_seg: dict[int, torch.Tensor] | None = None,
) -> dict:
    raw_actor = actor.module if hasattr(actor, "module") else actor
    raw_peer = (peer_actor.module if hasattr(peer_actor, "module") else peer_actor) if peer_actor is not None else None
    raw_actor.detach_reserved_in_wait = bool(getattr(cfg, "detach_reserved_in_wait", False))
    if raw_peer is not None:
        raw_peer.detach_reserved_in_wait = bool(getattr(cfg, "detach_reserved_in_wait", False))
    hand_indices = np.asarray(adapter.schema.header["hand_card"], dtype=np.int64)
    began = time.perf_counter()
    actor.train()
    if peer_actor is not None and peer_device is not None:
        ensure_cuda_linalg_initialized(device)
        ensure_cuda_linalg_initialized(peer_device)
        peer_actor.train()
    behavior.eval()
    if peer_behavior is not None:
        peer_behavior.eval()

    ref_cache_per_seg: dict[int, torch.Tensor] | None = None
    ref_time = 0.0
    initial_logp_errors: list[float] = []
    need_ref_dist = _cfg_needs_reference_dist(cfg, lr_controller)
    if actor_enabled and cfg.cache_reference and need_ref_dist and behavior is not None:
        t0 = time.perf_counter()
        ref_cache_per_seg = _build_actor_logp_cache(
            behavior,
            adapter,
            segments,
            cfg,
            model_device=device,
            store_device=device,
            h0_key="h0_behavior",
            hand_indices=hand_indices,
            rollout_check=initial_logp_errors if (
                cfg.full_episode_bptt and cfg.max_initial_logp_error is not None
                and getattr(behavior, "ppo_actor_fp32", False)
            ) else None,
        )
        ref_time = time.perf_counter() - t0

    actor_steps = 0
    critic_steps = 0
    overflow_steps = 0
    kl_stops = 0
    rejected_groups = 0
    stopped_early = False
    actor_samples = 0
    critic_samples = 0

    sum_policy_loss = 0.0
    sum_value_loss = 0.0
    sum_entropy = 0.0
    sum_card_entropy = 0.0
    sum_tile_entropy = 0.0
    sum_approx_kl = 0.0
    sum_card_kl = 0.0
    sum_tile_kl = 0.0
    sum_ref_kl = 0.0
    sum_anchor_kl = 0.0
    sum_anchor_card_kl = 0.0
    sum_anchor_tile_kl = 0.0
    sum_clip_frac = 0.0
    sum_ratio = 0.0
    stat_count = 0
    stat_val_count = 0
    grad_norms: list[float] = []

    seg_actor_prefix: dict[int, np.ndarray] = {}
    seg_play_prefix: dict[int, np.ndarray] = {}
    for seg in segments:
        am = seg["actor_mask"]
        acts = seg["actions"]
        seg_actor_prefix[id(seg)] = np.cumsum(am.astype(np.int64))
        seg_play_prefix[id(seg)] = np.cumsum((am & (acts >= 1) & (acts < 2305)).astype(np.int64))

    mask_key = "actor_mask" if actor_enabled else "critic_mask"
    seg_last = {
        id(s): (
            max(
                int(np.flatnonzero(s[mask_key])[-1]) + 1 if s[mask_key].any() else 0,
                int(np.flatnonzero(s["critic_mask"])[-1]) + 1 if (shared_critic and s["critic_mask"].any()) else 0,
            )
        )
        for s in segments
    }
    need_inline_behavior = (
        actor_enabled and ref_cache_per_seg is None and need_ref_dist and behavior is not None
    )
    peer_capable = (
        peer_actor is not None
        and peer_device is not None
        and (not need_inline_behavior or peer_behavior is not None)
    )
    scaler = getattr(actor_optimizer, "amp_scaler", None)
    peer_synced = False
    epochs = cfg.epochs if actor_enabled else cfg.critic_epochs
    for _epoch in range(epochs):
        groups = _build_microbatch_groups(
            segments,
            mask_key=mask_key,
            batch_segments=cfg.actor_batch_size,
            tbptt_chunk=0 if cfg.full_episode_bptt else cfg.tbptt_chunk,
            effective_batch_samples=cfg.actor_effective_batch_size,
            rng=rng,
            merge_small_tail_group=bool(getattr(cfg, "merge_small_tail_group", False)),
        )
        if not groups:
            break

        # Epoch-scoped TBPTT state maps so recurrent states flow cleanly across effective-batch splits.
        primary_states: dict[int, tuple[object, object | None]] = {}
        peer_states: dict[int, tuple[object, object | None]] = {}

        for group in groups:
            actor_optimizer.zero_grad(set_to_none=True)
            grp_actor_total = 0
            grp_val_total = 0
            for batch_segs, start, end, _eff_max, _ in group:
                for seg in batch_segs:
                    if start < len(seg["raw_obs"]):
                        seg_end = min(len(seg["raw_obs"]), end)
                        if actor_enabled:
                            grp_actor_total += int(seg["actor_mask"][start:seg_end].sum())
                        if shared_critic:
                            grp_val_total += int(seg["critic_mask"][start:seg_end].sum())

            scale_base = float(grp_actor_total if (actor_enabled and grp_actor_total > 0) else max(1, grp_val_total))
            val_weight = (scale_base / float(grp_val_total)) if (shared_critic and grp_val_total > 0) else 0.0
            check_init_logp = actor_steps == 0

            can_shard = peer_capable and (peer_ready_event is None or peer_ready_event.is_set())
            primary_items, peer_items = _shard_group_items(group, seg_last, can_shard=can_shard)

            for segs, _, _, _ in primary_items:
                for s in segs:
                    sid = id(s)
                    if sid in peer_states and sid not in primary_states:
                        primary_states[sid] = peer_states.pop(sid)

            if peer_items and raw_peer is not None and peer_device is not None:
                moved_states = False
                for segs, _, _, _ in peer_items:
                    for s in segs:
                        sid = id(s)
                        if sid in primary_states and sid not in peer_states:
                            peer_states[sid] = primary_states.pop(sid)
                            moved_states = True
                if not peer_synced:
                    _sync_peer_weights(raw_peer, raw_actor, peer_device, device)
                    peer_synced = True
                elif moved_states and device.type == "cuda":
                    torch.cuda.synchronize(device)

                raw_peer.zero_grad(set_to_none=True)
                peer_out: dict = {}
                peer_err: list[BaseException] = []
                peer_scale = float(scaler.get_scale()) if scaler is not None and scaler.is_enabled() else 1.0

                def run_peer(
                    items=peer_items,
                    p_scale=peer_scale,
                    chk_init=check_init_logp,
                    out_buf=peer_out,
                    err_buf=peer_err,
                ):
                    try:
                        p_ctx = torch.cuda.device(peer_device) if peer_device.type == "cuda" else nullcontext()
                        with p_ctx:
                            out_buf.update(
                                _actor_run_items(
                                    peer_actor,
                                    peer_behavior,
                                    None,
                                    adapter,
                                    items,
                                    peer_states,
                                    seg_last,
                                    seg_actor_prefix,
                                    cfg,
                                    device=peer_device,
                                    hand_indices=hand_indices,
                                    ref_cache_per_seg=ref_cache_per_seg,
                                    anchor_cache_per_seg=anchor_cache_per_seg,
                                    seg_play_prefix=seg_play_prefix,
                                    shared_critic=shared_critic,
                                    actor_enabled=actor_enabled,
                                    val_weight=val_weight,
                                    loss_scale=p_scale,
                                    check_init_logp=chk_init,
                                )
                            )
                    except BaseException as exc:  # pragma: no cover - re-raised on main thread
                        err_buf.append(exc)

                thread = threading.Thread(target=run_peer)
                thread.start()
                try:
                    m_ctx = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
                    with m_ctx:
                        main_out = _actor_run_items(
                            actor,
                            behavior,
                            actor_optimizer,
                            adapter,
                            primary_items,
                            primary_states,
                            seg_last,
                            seg_actor_prefix,
                            cfg,
                            device=device,
                            hand_indices=hand_indices,
                            ref_cache_per_seg=ref_cache_per_seg,
                            anchor_cache_per_seg=anchor_cache_per_seg,
                            seg_play_prefix=seg_play_prefix,
                            shared_critic=shared_critic,
                            actor_enabled=actor_enabled,
                            val_weight=val_weight,
                            check_init_logp=check_init_logp,
                            force_need_ref=need_ref_dist,
                        )
                finally:
                    thread.join()
                if peer_err:
                    raise peer_err[0]
                _reduce_peer_grads(raw_actor, raw_peer, device, peer_device)

                grp_samples = main_out["samples"] + peer_out["samples"]
                grp_val_samples = main_out["val_samples"] + peer_out["val_samples"]
                grp_policy_loss = main_out["policy_loss"] + peer_out["policy_loss"]
                grp_value_loss = main_out["value_loss"] + peer_out["value_loss"]
                grp_entropy = main_out["entropy"] + peer_out["entropy"]
                grp_card_entropy = main_out["card_entropy"] + peer_out["card_entropy"]
                grp_tile_entropy = main_out["tile_entropy"] + peer_out["tile_entropy"]
                grp_approx_kl = main_out["approx_kl"] + peer_out["approx_kl"]
                grp_card_kl = main_out["card_kl"] + peer_out["card_kl"]
                grp_tile_kl = main_out["tile_kl"] + peer_out["tile_kl"]
                grp_ref_kl = main_out["ref_kl"] + peer_out["ref_kl"]
                grp_anchor_kl = main_out["anchor_kl"] + peer_out["anchor_kl"]
                grp_anchor_card_kl = main_out["anchor_card_kl"] + peer_out["anchor_card_kl"]
                grp_anchor_tile_kl = main_out["anchor_tile_kl"] + peer_out["anchor_tile_kl"]
                grp_clip_frac = main_out["clip_frac"] + peer_out["clip_frac"]
                grp_ratio = main_out["ratio"] + peer_out["ratio"]
                initial_logp_errors.extend(main_out["init_errs"])
                initial_logp_errors.extend(peer_out["init_errs"])
            else:
                main_out = _actor_run_items(
                    actor,
                    behavior,
                    actor_optimizer,
                    adapter,
                    primary_items,
                    primary_states,
                    seg_last,
                    seg_actor_prefix,
                    cfg,
                    device=device,
                    hand_indices=hand_indices,
                    ref_cache_per_seg=ref_cache_per_seg,
                    anchor_cache_per_seg=anchor_cache_per_seg,
                    seg_play_prefix=seg_play_prefix,
                    shared_critic=shared_critic,
                    actor_enabled=actor_enabled,
                    val_weight=val_weight,
                    check_init_logp=check_init_logp,
                    force_need_ref=need_ref_dist,
                )
                grp_samples = main_out["samples"]
                grp_val_samples = main_out["val_samples"]
                grp_policy_loss = main_out["policy_loss"]
                grp_value_loss = main_out["value_loss"]
                grp_entropy = main_out["entropy"]
                grp_card_entropy = main_out["card_entropy"]
                grp_tile_entropy = main_out["tile_entropy"]
                grp_approx_kl = main_out["approx_kl"]
                grp_card_kl = main_out["card_kl"]
                grp_tile_kl = main_out["tile_kl"]
                grp_ref_kl = main_out["ref_kl"]
                grp_anchor_kl = main_out["anchor_kl"]
                grp_anchor_card_kl = main_out["anchor_card_kl"]
                grp_anchor_tile_kl = main_out["anchor_tile_kl"]
                grp_clip_frac = main_out["clip_frac"]
                grp_ratio = main_out["ratio"]
                initial_logp_errors.extend(main_out["init_errs"])

            if grp_samples == 0 and grp_val_samples == 0:
                actor_optimizer.zero_grad(set_to_none=True)
                continue

            rejected = False
            if actor_enabled and grp_samples > 0:
                reduced = _rank_allreduce_scalars(
                    [float(grp_samples), grp_card_kl, grp_tile_kl, grp_approx_kl], device
                )
                total_grp_samples = max(1.0, reduced[0])
                mean_card_kl = reduced[1] / total_grp_samples
                mean_tile_kl = reduced[2] / total_grp_samples
                mean_approx_kl = reduced[3] / total_grp_samples

                use_factorized_kl = cfg.target_card_kl is not None and cfg.target_tile_kl is not None
                if use_factorized_kl:
                    rejected = stop_for_factorized_kl(
                        actor_optimizer, mean_card_kl, mean_tile_kl, cfg.target_card_kl, cfg.target_tile_kl
                    )
                else:
                    rejected = stop_for_kl(actor_optimizer, mean_approx_kl, cfg.target_kl)

                if lr_controller is not None:
                    t_card = cfg.target_card_kl if cfg.target_card_kl is not None else cfg.target_kl
                    t_tile = cfg.target_tile_kl if cfg.target_tile_kl is not None else cfg.target_kl
                    lr_controller.observe(
                        card_kl=mean_card_kl if use_factorized_kl else mean_approx_kl,
                        tile_kl=mean_tile_kl if use_factorized_kl else 0.0,
                        target_card_kl=t_card,
                        target_tile_kl=t_tile,
                        samples=int(round(total_grp_samples)),
                        rejected=rejected,
                    )

            if rejected:
                kl_stops += 1
                rejected_groups += 1
                if cfg.continue_after_kl_reject:
                    continue
                stopped_early = True
                break

            grad_norm = _optimizer_step(raw_actor, actor_optimizer, scale_base, cfg.max_grad_norm)
            if grad_norm is None:
                overflow_steps += 1
                continue

            raw_actor.mark_weights_updated()
            peer_synced = False
            if actor_enabled:
                actor_steps += 1
                actor_samples += grp_samples
            if shared_critic:
                critic_steps += 1
                critic_samples += grp_val_samples
            grad_norms.append(float(grad_norm))
            sum_policy_loss += grp_policy_loss
            sum_value_loss += grp_value_loss
            sum_entropy += grp_entropy
            sum_card_entropy += grp_card_entropy
            sum_tile_entropy += grp_tile_entropy
            sum_approx_kl += grp_approx_kl
            sum_card_kl += grp_card_kl
            sum_tile_kl += grp_tile_kl
            sum_ref_kl += grp_ref_kl
            sum_anchor_kl += grp_anchor_kl
            sum_anchor_card_kl += grp_anchor_card_kl
            sum_anchor_tile_kl += grp_anchor_tile_kl
            sum_clip_frac += grp_clip_frac
            sum_ratio += grp_ratio
            stat_count += grp_samples
            stat_val_count += grp_val_samples

        if stopped_early:
            primary_states.clear()
            peer_states.clear()
            break
        primary_states.clear()
        peer_states.clear()

    if ref_cache_per_seg is not None:
        ref_cache_per_seg.clear()
        ref_cache_per_seg = None
    if anchor_cache_per_seg is not None:
        anchor_cache_per_seg.clear()
        anchor_cache_per_seg = None

    denom = float(max(1, stat_count))
    val_denom = float(max(1, stat_val_count))
    actor_lr_event = None
    if lr_controller is not None:
        actor_lr_event = lr_controller.finish_update(
            actor_optimizer,
            actor_enabled=actor_enabled,
            committed_steps=actor_steps,
            overflow_steps=overflow_steps,
        )

    return {
        "actor_steps": actor_steps,
        "critic_steps": critic_steps,
        "actor_overflow_steps": overflow_steps,
        "actor_samples": actor_samples,
        "critic_samples": critic_samples,
        "kl_stops": kl_stops,
        "rejected_groups": rejected_groups,
        "stopped_early": stopped_early,
        "initial_logp_errors": initial_logp_errors,
        "actor_lr_event": actor_lr_event,
        "actor_update_seconds": time.perf_counter() - began,
        "reference_seconds": ref_time,
        "metrics": {
            "policy_loss": sum_policy_loss / denom if stat_count else 0.0,
            "shared_value_loss": sum_value_loss / val_denom if (shared_critic and stat_val_count) else 0.0,
            "entropy": sum_entropy / denom if stat_count else 0.0,
            "card_entropy": sum_card_entropy / denom if stat_count else 0.0,
            "tile_entropy": sum_tile_entropy / denom if stat_count else 0.0,
            "approx_kl": sum_approx_kl / denom if stat_count else 0.0,
            "card_kl": sum_card_kl / denom if stat_count else 0.0,
            "tile_kl": sum_tile_kl / denom if stat_count else 0.0,
            "reference_kl": sum_ref_kl / denom if stat_count else 0.0,
            "anchor_kl": sum_anchor_kl / denom if stat_count else 0.0,
            "anchor_card_kl": sum_anchor_card_kl / denom if stat_count else 0.0,
            "anchor_tile_kl": sum_anchor_tile_kl / denom if stat_count else 0.0,
            "clip_fraction": sum_clip_frac / denom if stat_count else 0.0,
            "mean_ratio": sum_ratio / denom if stat_count else 1.0,
            "actor_grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        },
    }


def _gae_1d_np(
    rewards: np.ndarray,
    values: np.ndarray,
    terminated: np.ndarray,
    gamma: float,
    lam: float,
    bootstrap_val: float = 0.0,
) -> np.ndarray:
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    last = 0.0
    for t in range(T - 1, -1, -1):
        nt = 0.0 if terminated[t] else 1.0
        if terminated[t]:
            nv = 0.0
        elif t == T - 1:
            nv = float(bootstrap_val)
        else:
            nv = float(values[t + 1])
        delta = float(rewards[t]) + gamma * nt * nv - float(values[t])
        last = delta + gamma * lam * nt * last
        adv[t] = last
    return (adv + values.astype(np.float64)).astype(np.float32)


@torch.no_grad()
def _populate_multi_head_segment_targets(
    raw_critic,
    adapter,
    segments: list[dict],
    *,
    gamma: float,
    device: torch.device,
    precision: str,
    hand_indices: np.ndarray,
) -> None:
    """Populate per-channel multi-lambda `(win, tower, combat, elixir)` targets on each segment."""
    from cr_rl.models.unit_physics_v4 import get_unit_worth_tensor
    from cr_rl.training.multitask_targets import compute_decomposed_rewards
    from cr_rl.training.rewards import RewardConfig, tower_potentials

    active_segs = [s for s in segments if len(s.get("raw_obs", ())) > 0 and s["critic_mask"].any()]
    if not active_segs:
        return

    schema = adapter.schema
    vocab_size = int(raw_critic.cfg.vocab_size)
    worth_np = get_unit_worth_tensor(vocab_size).numpy()
    phi_w = getattr(raw_critic, "tower_phi_weights", (0.15, 0.20, 0.15))
    rcfg = RewardConfig(
        enabled=True,
        princess=float(phi_w[0]),
        king=float(phi_w[1]),
        crown=float(phi_w[2]),
        overflow=0.0,
        army_potential_weight=0.0,
    )

    # 1) Cache exact zero-sum decomposed rewards once per segment (0 ms on replay reuse!)
    for seg in active_segs:
        if seg.get("_dec_rewards") is not None:
            continue
        raw_obs = np.asarray(seg["raw_obs"], dtype=np.int32)
        if seg.get("terminated") is not None:
            term_b = np.asarray(seg["terminated"], dtype=bool)
        else:
            term_b = np.zeros(len(raw_obs), dtype=bool)
            if len(term_b) > 0:
                term_b[-1] = True
        rew_arr = np.asarray(seg.get("rewards", np.zeros(len(raw_obs), dtype=np.float32)), dtype=np.float32)
        ep_arr = seg.get("enemy_priv")
        rc = seg.get("reward_components")
        if seg.get("raw_rewards") is not None and isinstance(rc, dict) and "hp" in rc and "crown" in rc:
            r_win_rec = np.asarray(seg["raw_rewards"], dtype=np.float32)
            r_tower_exact = (np.asarray(rc["hp"], dtype=np.float32) + np.asarray(rc["crown"], dtype=np.float32)).astype(np.float32)
        else:
            hp_pot, cr_pot = tower_potentials(raw_obs, schema, rcfg)
            phi_t = (hp_pot + cr_pot).astype(np.float64)
            phi_n = np.zeros_like(phi_t)
            if len(phi_t) > 1:
                phi_n[:-1] = phi_t[1:]
            r_tower_exact = (float(gamma) * np.where(term_b, 0.0, phi_n) - phi_t).astype(np.float32)
            r_win_rec = (rew_arr - r_tower_exact).astype(np.float32)
        dec_d = compute_decomposed_rewards(
            raw_obs, r_win_rec, term_b, schema, worth_np, enemy_priv=ep_arr, gamma=gamma, reward_cfg=rcfg
        )
        dec_d["r_tower"] = r_tower_exact
        seg["_dec_rewards"] = dec_d

    # 2) Single no-grad forward pass to obtain current multi-head baselines for multi-lambda TD(lambda) targets
    was_train = raw_critic.training
    raw_critic.eval()
    lam_map = {"win": 0.99, "tower": 0.96, "combat": 0.92, "elixir": 0.96}
    bs = 16
    chunk = 128
    for off in range(0, len(active_segs), bs):
        sub = active_segs[off : off + bs]
        b_sz = len(sub)
        lens = [len(s["raw_obs"]) for s in sub]
        max_l = max(lens)
        v_buf = {ch: np.zeros((b_sz, max_l), dtype=np.float32) for ch in lam_map}
        mem = rebind_memory(
            stack_memories(
                [s["h0_critic"] if s.get("h0_critic") is not None else raw_critic.initial_state(1, device=device) for s in sub],
                device=device,
            ),
            raw_critic,
        )
        opp_ctx_t = torch.as_tensor(np.stack([_segment_opp_context(s) for s in sub]), dtype=torch.float32, device=device)
        use_priv = all(s.get("enemy_priv") is not None for s in sub)
        for t0 in range(0, max_l, chunk):
            t1 = min(max_l, t0 + chunk)
            ht, et, emt, tmt, _, _ = _adapt_segment_batch(
                sub, adapter, start=t0, end=t1, device=device, hand_indices=hand_indices
            )
            ep_t = None
            if use_priv:
                ep_np = np.zeros((b_sz, t1 - t0, sub[0]["enemy_priv"].shape[-1]), dtype=np.int32)
                for j, s in enumerate(sub):
                    if t0 < lens[j]:
                        sp = min(lens[j], t1) - t0
                        ep_np[j, :sp] = s["enemy_priv"][t0 : t0 + sp]
                ep_t = torch.as_tensor(ep_np, dtype=torch.int32, device=device)
            with _amp_context(device, precision):
                mh_out, mem = raw_critic.forward_state(
                    ht, et, emt, state=mem, time_mask=tmt, enemy_priv=ep_t, opp_context=opp_ctx_t, return_multi_head=True
                )
            for ch in lam_map:
                v_buf[ch][:, t0:t1] = mh_out[ch].float().cpu().numpy()
        for j, seg in enumerate(sub):
            ln = lens[j]
            if seg.get("terminated") is not None:
                term_b = np.asarray(seg["terminated"], dtype=bool)
            else:
                term_b = np.zeros(ln, dtype=bool)
                if ln > 0:
                    term_b[-1] = True
            dec_r = seg["_dec_rewards"]
            seg["mh_returns"] = {
                ch: _gae_1d_np(
                    dec_r[f"r_{ch}"],
                    v_buf[ch][j, :ln],
                    term_b,
                    gamma,
                    lam,
                    bootstrap_val=(0.0 if (ln == 0 or bool(term_b[-1])) else float(v_buf[ch][j, ln - 1])),
                )
                for ch, lam in lam_map.items()
            }
    if was_train:
        raw_critic.train()


def _critic_run_items(
    model,
    optimizer,
    adapter,
    items: list[tuple[list[dict], int, int, int]],
    batch_states: dict[tuple[int, ...], object],
    *,
    device: torch.device,
    precision: str,
    loss_scale: float = 1.0,
    hand_indices: np.ndarray | None = None,
    use_hl_gauss: bool = True,
    short_coef: float = 0.25,
) -> tuple[int, float, float]:
    """Run forward/backward on a list of `(segs, start, end, eff_max)` items on `device`."""
    samples = 0
    sum_mse_t = torch.zeros((), dtype=torch.float64, device=device)
    sum_obj_t = torch.zeros((), dtype=torch.float64, device=device)
    raw_model = model.module if hasattr(model, "module") else model
    dev_key = str(device)
    can_multi_head = (
        bool(getattr(raw_model, "use_multi_head_critic", False))
        and hasattr(raw_model, "critic_multi_head")
    )
    can_dual_hl = (
        (not can_multi_head)
        and bool(use_hl_gauss)
        and bool(getattr(raw_model, "use_dual_distributional_head", False))
        and hasattr(raw_model, "critic_dual_head")
    )
    for batch_segs, start, end, eff_max in items:
        b_key = tuple(id(s) for s in batch_segs)
        if b_key not in batch_states:
            batch_states[b_key] = rebind_memory(
                stack_memories(
                    [
                        s["h0_critic"]
                        if s.get("h0_critic") is not None
                        else raw_model.initial_state(1, device=device)
                        for s in batch_segs
                    ],
                    device=device,
                ),
                raw_model,
            )

        c_state = rebind_memory(batch_states[b_key], raw_model)
        ht, et, emt, tmt, _, _ = _adapt_segment_batch(
            batch_segs, adapter, start=start, end=end, device=device, hand_indices=hand_indices
        )
        span_max = end - start
        mask_np = np.zeros((len(batch_segs), span_max), dtype=bool)
        ret_np = np.zeros((len(batch_segs), span_max), dtype=np.float32)
        short_np = np.zeros((len(batch_segs), span_max), dtype=np.float32) if can_dual_hl else None
        use_priv = bool(batch_segs) and all(s.get("enemy_priv") is not None for s in batch_segs)
        ep_rows = [s.get("_enemy_priv_cache", {}).get(dev_key) for s in batch_segs] if use_priv else []
        ep_from_gpu = use_priv and all(r is not None for r in ep_rows)
        priv_np = (
            np.zeros((len(batch_segs), span_max, batch_segs[0]["enemy_priv"].shape[-1]), dtype=np.int32)
            if (use_priv and not ep_from_gpu)
            else None
        )
        for pos, seg in enumerate(batch_segs):
            if start < len(seg["raw_obs"]):
                seg_end = min(len(seg["raw_obs"]), end)
                span = seg_end - start
                mask_np[pos, :span] = seg["critic_mask"][start:seg_end]
                ret_np[pos, :span] = seg["returns"][start:seg_end]
                if short_np is not None:
                    s_arr = seg.get("short_returns")
                    short_np[pos, :span] = (s_arr if s_arr is not None else seg["returns"])[start:seg_end]
                if priv_np is not None:
                    priv_np[pos, :span] = seg["enemy_priv"][start:seg_end]

        opp_ctx_t = torch.as_tensor(
            np.stack([_segment_opp_context(s) for s in batch_segs]),
            dtype=torch.float32,
            device=device,
        )
        c_cnt = int(mask_np.sum())
        if c_cnt == 0:
            with torch.no_grad(), _amp_context(device, precision):
                _, next_c = model.forward_state(ht, et, emt, state=c_state, time_mask=tmt, opp_context=opp_ctx_t)
            if end >= eff_max:
                batch_states.pop(b_key, None)
            else:
                batch_states[b_key] = raw_model.detach_state(next_c)
            continue

        if ep_from_gpu:
            lengths = [max(0, min(end, int(r.shape[0])) - start) for r in ep_rows]
            if min(lengths) == span_max:
                ep_t = torch.stack([r[start:end] for r in ep_rows], dim=0)
            else:
                ep_t = torch.zeros((len(ep_rows), span_max, ep_rows[0].shape[-1]), dtype=torch.int32, device=device)
                for pos, (r, ln) in enumerate(zip(ep_rows, lengths, strict=True)):
                    if ln > 0:
                        ep_t[pos, :ln] = r[start : start + ln]
        else:
            ep_t = torch.as_tensor(priv_np, device=device) if priv_np is not None else None

        val_mask = torch.as_tensor(mask_np, device=device)
        v_ret = torch.as_tensor(ret_np[mask_np], dtype=torch.float32, device=device)
        if can_multi_head:
            with _amp_context(device, precision):
                mh_out, next_c = model.forward_state(
                    ht,
                    et,
                    emt,
                    state=c_state,
                    time_mask=tmt,
                    enemy_priv=ep_t,
                    opp_context=opp_ctx_t,
                    return_multi_head=True,
                )
            if end >= eff_max:
                batch_states.pop(b_key, None)
            else:
                batch_states[b_key] = raw_model.detach_state(next_c)
            ch_names = ("win", "tower", "combat", "elixir")
            v_obj = ht.new_zeros((), dtype=torch.float32)
            ch_tgts: dict[str, torch.Tensor] = {}
            for ch in ch_names:
                ch_np = np.zeros((len(batch_segs), span_max), dtype=np.float32)
                for pos, seg in enumerate(batch_segs):
                    if start < len(seg["raw_obs"]):
                        seg_end = min(len(seg["raw_obs"]), end)
                        span = seg_end - start
                        mh_d = seg.get("mh_returns")
                        if mh_d is not None and ch in mh_d:
                            ch_np[pos, :span] = mh_d[ch][start:seg_end]
                        elif ch == "win":
                            ch_np[pos, :span] = seg["returns"][start:seg_end]
                ch_tgt = torch.as_tensor(ch_np[mask_np], dtype=torch.float32, device=device)
                ch_tgts[ch] = ch_tgt
                pred_ch = mh_out[ch][val_mask].float()
                if ch in ("win", "tower"):
                    v_obj = v_obj + 0.5 * (pred_ch - ch_tgt).square().mean()
                else:
                    v_obj = v_obj + 0.5 * torch.nn.functional.smooth_l1_loss(pred_ch, ch_tgt, beta=0.5)
            v_pred_tot = (mh_out["win"] + mh_out["tower"])[val_mask].float()
            v_tot_tgt = ch_tgts["win"] + ch_tgts["tower"]
            v_obj = v_obj + 0.5 * (v_pred_tot - v_tot_tgt).square().mean()
            v_mse = 0.5 * (v_pred_tot - v_tot_tgt).square().mean()
        elif can_dual_hl:
            with _amp_context(device, precision):
                (values, logits_l, phi_t, v_short), next_c = model.forward_state(
                    ht,
                    et,
                    emt,
                    state=c_state,
                    time_mask=tmt,
                    enemy_priv=ep_t,
                    opp_context=opp_ctx_t,
                    return_aux=True,
                )
            if end >= eff_max:
                batch_states.pop(b_key, None)
            else:
                batch_states[b_key] = raw_model.detach_state(next_c)
            v_short_ret = (
                torch.as_tensor(short_np[mask_np], dtype=torch.float32, device=device)
                if short_np is not None
                else None
            )
            v_obj, v_mse = raw_model.critic_dual_head.compute_loss(
                values[val_mask],
                logits_l[val_mask],
                phi_t[val_mask],
                v_short[val_mask],
                v_ret,
                v_short_ret,
                short_coef=float(short_coef),
            )
        else:
            with _amp_context(device, precision):
                values, next_c = model.forward_state(
                    ht, et, emt, state=c_state, time_mask=tmt, enemy_priv=ep_t, opp_context=opp_ctx_t
                )
            if end >= eff_max:
                batch_states.pop(b_key, None)
            else:
                batch_states[b_key] = raw_model.detach_state(next_c)
            v_pred = values[val_mask].float()
            v_mse = 0.5 * (v_pred - v_ret).square().mean()
            v_obj = v_mse

        loss_scaled = v_obj * float(c_cnt)
        if optimizer is not None:
            backward_loss(loss_scaled, optimizer)
        else:
            (loss_scaled * float(loss_scale)).backward()
        samples += c_cnt
        sum_mse_t = sum_mse_t + v_mse.detach().to(torch.float64) * float(c_cnt)
        sum_obj_t = sum_obj_t + v_obj.detach().to(torch.float64) * float(c_cnt)
    return samples, float(sum_mse_t.item()), float(sum_obj_t.item())


def _run_frozen_encoder_dual_head_optimization(
    critic,
    raw_critic,
    critic_optimizer,
    adapter,
    segments: list[dict],
    cfg: StatePPOConfig,
    *,
    device: torch.device,
    rng: np.random.Generator,
    hand_indices: np.ndarray,
    short_coef: float,
    began: float,
) -> dict:
    """Single-pass frozen-encoder feature extraction + multi-epoch i.i.d. frame-shuffled dual-head optimization."""
    cached_segs = [s for s in segments if s.get("_frozen_dual_cache") is not None]
    fresh_segs = [s for s in segments if s.get("_frozen_dual_cache") is None]
    extract_groups = (
        _build_microbatch_groups(
            fresh_segs,
            mask_key="critic_mask",
            batch_segments=cfg.critic_batch_size,
            tbptt_chunk=0 if cfg.full_episode_bptt else cfg.tbptt_chunk,
            effective_batch_samples=max(1, cfg.critic_effective_batch_size),
            rng=rng,
        )
        if fresh_segs
        else []
    )
    if not extract_groups and not cached_segs:
        return {
            "critic_steps": 0,
            "critic_overflow_steps": 0,
            "critic_samples": 0,
            "critic_update_seconds": time.perf_counter() - began,
            "metrics": {"value_loss": 0.0, "critic_dist_loss": 0.0, "critic_grad_norm": 0.0},
        }

    raw_critic.eval()
    dev_key = str(device)
    batch_states: dict[tuple[int, ...], object] = {}
    ctx_parts: list[torch.Tensor] = []
    sb_parts: list[torch.Tensor] = []
    mid_parts: list[torch.Tensor] = []
    tg_parts: list[torch.Tensor] = []
    phi_parts: list[torch.Tensor] = []
    ret_parts: list[torch.Tensor] = []
    short_parts: list[torch.Tensor] = []

    buf_dev = device
    if device.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(device)
        est_frames = sum(int(s["critic_mask"].sum()) for s in segments)
        if est_frames * 3000 + (4 * 1024**3) > int(free_b):
            buf_dev = torch.device("cpu")

    for cs in cached_segs:
        c_ctx, c_sb, c_mid, c_tg, c_phi, c_ret, c_short = cs["_frozen_dual_cache"]
        if int(c_ctx.shape[0]) > 0:
            ctx_parts.append(c_ctx.to(buf_dev, non_blocking=True))
            sb_parts.append(c_sb.to(buf_dev, non_blocking=True))
            mid_parts.append(c_mid.to(buf_dev, non_blocking=True))
            tg_parts.append(c_tg.to(buf_dev, non_blocking=True))
            phi_parts.append(c_phi.to(buf_dev, non_blocking=True))
            ret_parts.append(c_ret.to(buf_dev, non_blocking=True))
            short_parts.append(c_short.to(buf_dev, non_blocking=True))

    per_seg_chunks: dict[int, tuple[dict, list[tuple[torch.Tensor, ...]]]] = {}

    with torch.no_grad():
        for group in extract_groups:
            for batch_segs, start, end, eff_max, _ in group:
                b_key = tuple(id(s) for s in batch_segs)
                if b_key not in batch_states:
                    batch_states[b_key] = rebind_memory(
                        stack_memories(
                            [
                                s["h0_critic"]
                                if s.get("h0_critic") is not None
                                else raw_critic.initial_state(1, device=device)
                                for s in batch_segs
                            ],
                            device=device,
                        ),
                        raw_critic,
                    )
                c_state = rebind_memory(batch_states[b_key], raw_critic)
                ht, et, emt, tmt, _, _ = _adapt_segment_batch(
                    batch_segs, adapter, start=start, end=end, device=device, hand_indices=hand_indices
                )
                span_max = end - start
                mask_np = np.zeros((len(batch_segs), span_max), dtype=bool)
                ret_np = np.zeros((len(batch_segs), span_max), dtype=np.float32)
                mc_np = np.zeros((len(batch_segs), span_max), dtype=np.float32)
                short_np = np.zeros((len(batch_segs), span_max), dtype=np.float32)
                use_priv = bool(batch_segs) and all(s.get("enemy_priv") is not None for s in batch_segs)
                ep_rows = [s.get("_enemy_priv_cache", {}).get(dev_key) for s in batch_segs] if use_priv else []
                ep_from_gpu = use_priv and all(r is not None for r in ep_rows)
                priv_np = (
                    np.zeros((len(batch_segs), span_max, batch_segs[0]["enemy_priv"].shape[-1]), dtype=np.int32)
                    if (use_priv and not ep_from_gpu)
                    else None
                )
                for pos, seg in enumerate(batch_segs):
                    if start < len(seg["raw_obs"]):
                        seg_end = min(len(seg["raw_obs"]), end)
                        span = seg_end - start
                        mask_np[pos, :span] = seg["critic_mask"][start:seg_end]
                        ret_np[pos, :span] = seg["returns"][start:seg_end]
                        mc_arr = seg.get("mc_returns")
                        mc_np[pos, :span] = (mc_arr if mc_arr is not None else seg["returns"])[start:seg_end]
                        s_arr = seg.get("short_returns")
                        short_np[pos, :span] = (s_arr if s_arr is not None else seg["returns"])[start:seg_end]
                        if priv_np is not None:
                            priv_np[pos, :span] = seg["enemy_priv"][start:seg_end]

                opp_ctx_t = torch.as_tensor(
                    np.stack([_segment_opp_context(s) for s in batch_segs]),
                    dtype=torch.float32,
                    device=device,
                )
                c_cnt = int(mask_np.sum())
                if c_cnt == 0:
                    with _amp_context(device, cfg.precision):
                        _, next_c = raw_critic.forward_state(
                            ht, et, emt, state=c_state, time_mask=tmt, opp_context=opp_ctx_t
                        )
                    if end >= eff_max:
                        batch_states.pop(b_key, None)
                    else:
                        batch_states[b_key] = raw_critic.detach_state(next_c)
                    continue

                if ep_from_gpu:
                    lengths = [max(0, min(end, int(r.shape[0])) - start) for r in ep_rows]
                    if min(lengths) == span_max:
                        ep_t = torch.stack([r[start:end] for r in ep_rows], dim=0)
                    else:
                        ep_t = torch.zeros(
                            (len(ep_rows), span_max, ep_rows[0].shape[-1]), dtype=torch.int32, device=device
                        )
                        for pos, (r, ln) in enumerate(zip(ep_rows, lengths, strict=True)):
                            if ln > 0:
                                ep_t[pos, :ln] = r[start : start + ln]
                else:
                    ep_t = torch.as_tensor(priv_np, device=device) if priv_np is not None else None

                val_mask = torch.as_tensor(mask_np, device=device)
                with _amp_context(device, cfg.precision):
                    ctx_s, sb_s, mid_s, tg_s, phi_s, sel_2d, next_c = raw_critic.extract_frozen_dual_head_features(
                        ht,
                        et,
                        emt,
                        val_mask=val_mask,
                        state=c_state,
                        time_mask=tmt,
                        enemy_priv=ep_t,
                        opp_context=opp_ctx_t,
                    )
                if end >= eff_max:
                    batch_states.pop(b_key, None)
                else:
                    batch_states[b_key] = raw_critic.detach_state(next_c)
                if ctx_s is None or sel_2d is None or int(ctx_s.shape[0]) == 0:
                    continue
                sel_cpu = sel_2d.cpu().numpy()
                ctx_parts.append(ctx_s.to(buf_dev, non_blocking=True))
                sb_parts.append(sb_s.to(buf_dev, non_blocking=True))
                mid_parts.append(mid_s.to(buf_dev, non_blocking=True))
                tg_parts.append(tg_s.to(buf_dev, non_blocking=True))
                phi_parts.append(phi_s.to(buf_dev, non_blocking=True))
                ret_parts.append(torch.as_tensor(ret_np[sel_cpu], dtype=torch.float32, device=buf_dev))
                short_parts.append(torch.as_tensor(short_np[sel_cpu], dtype=torch.float32, device=buf_dev))

                row_off = 0
                row_counts = sel_cpu.sum(axis=1)
                for pos, seg in enumerate(batch_segs):
                    rc = int(row_counts[pos])
                    if rc > 0 and seg.get("mc_returns") is not None:
                        _, ch_list = per_seg_chunks.setdefault(id(seg), (seg, []))
                        ch_list.append(
                            (
                                ctx_s[row_off : row_off + rc].to("cpu", dtype=torch.float16),
                                sb_s[row_off : row_off + rc].to("cpu", dtype=torch.float32),
                                mid_s[row_off : row_off + rc].to("cpu", dtype=torch.float32),
                                tg_s[row_off : row_off + rc].to("cpu", dtype=torch.float32),
                                phi_s[row_off : row_off + rc].to("cpu", dtype=torch.float32),
                                torch.as_tensor(mc_np[pos, sel_cpu[pos]], dtype=torch.float32),
                                torch.as_tensor(short_np[pos, sel_cpu[pos]], dtype=torch.float32),
                            )
                        )
                    row_off += rc

    for seg, ch_list in per_seg_chunks.values():
        if len(ch_list) == 1:
            seg["_frozen_dual_cache"] = ch_list[0]
        elif len(ch_list) > 1:
            seg["_frozen_dual_cache"] = tuple(torch.cat([c[f] for c in ch_list], dim=0) for f in range(7))
    per_seg_chunks.clear()

    batch_states.clear()
    if not ctx_parts:
        critic.train()
        return {
            "critic_steps": 0,
            "critic_overflow_steps": 0,
            "critic_samples": 0,
            "critic_update_seconds": time.perf_counter() - began,
            "metrics": {"value_loss": 0.0, "critic_dist_loss": 0.0, "critic_grad_norm": 0.0},
        }

    ctx_all = ctx_parts[0] if len(ctx_parts) == 1 else torch.cat(ctx_parts, dim=0)
    sb_all = sb_parts[0] if len(sb_parts) == 1 else torch.cat(sb_parts, dim=0)
    mid_all = mid_parts[0] if len(mid_parts) == 1 else torch.cat(mid_parts, dim=0)
    tg_all = tg_parts[0] if len(tg_parts) == 1 else torch.cat(tg_parts, dim=0)
    phi_all = phi_parts[0] if len(phi_parts) == 1 else torch.cat(phi_parts, dim=0)
    ret_all = ret_parts[0] if len(ret_parts) == 1 else torch.cat(ret_parts, dim=0)
    short_all = short_parts[0] if len(short_parts) == 1 else torch.cat(short_parts, dim=0)
    del ctx_parts, sb_parts, mid_parts, tg_parts, phi_parts, ret_parts, short_parts

    n_total = int(ctx_all.shape[0])
    frame_bs = max(64, int(cfg.critic_effective_batch_size))
    critic.train()
    dual_head = raw_critic.critic_dual_head
    critic_steps = 0
    overflow_steps = 0
    critic_samples = 0
    sum_value_loss = 0.0
    sum_critic_obj = 0.0
    grad_norms: list[float] = []

    try:
        for _epoch in range(cfg.critic_epochs):
            perm = torch.as_tensor(rng.permutation(n_total), dtype=torch.long, device=buf_dev)
            for s_idx in range(0, n_total, frame_bs):
                idx = perm[s_idx : min(n_total, s_idx + frame_bs)]
                c_cnt = int(idx.numel())
                if c_cnt == 0:
                    continue
                critic_optimizer.zero_grad(set_to_none=True)
                vl, log_l, phi_b, vs = dual_head.forward_from_extracted(
                    ctx_all.index_select(0, idx).to(device=device, dtype=torch.float32),
                    sb_all.index_select(0, idx).to(device=device),
                    mid_all.index_select(0, idx).to(device=device),
                    tg_all.index_select(0, idx).to(device=device),
                    phi_all.index_select(0, idx).to(device=device),
                )
                v_obj, v_mse = dual_head.compute_loss(
                    vl,
                    log_l,
                    phi_b,
                    vs,
                    ret_all.index_select(0, idx).to(device=device),
                    short_all.index_select(0, idx).to(device=device),
                    short_coef=float(short_coef),
                )
                backward_loss(v_obj * float(c_cnt), critic_optimizer)
                grad_norm = _optimizer_step(
                    dual_head, critic_optimizer, float(c_cnt), cfg.critic_max_grad_norm
                )
                if grad_norm is None:
                    overflow_steps += 1
                    continue
                raw_critic.mark_weights_updated()
                critic_steps += 1
                critic_samples += c_cnt
                sum_value_loss += float(v_mse.detach().item()) * float(c_cnt)
                sum_critic_obj += float(v_obj.detach().item()) * float(c_cnt)
                grad_norms.append(float(grad_norm))
    finally:
        del ctx_all, sb_all, mid_all, tg_all, phi_all, ret_all, short_all

    return {
        "critic_steps": critic_steps,
        "critic_overflow_steps": overflow_steps,
        "critic_samples": critic_samples,
        "critic_update_seconds": time.perf_counter() - began,
        "metrics": {
            "value_loss": sum_value_loss / float(max(1, critic_samples)) if critic_samples else 0.0,
            "critic_dist_loss": sum_critic_obj / float(max(1, critic_samples)) if critic_samples else 0.0,
            "critic_grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        },
    }


def _run_critic_optimization(
    critic,
    critic_optimizer,
    adapter,
    segments: list[dict],
    cfg: StatePPOConfig,
    *,
    device: torch.device,
    rng: np.random.Generator,
    peer_critic=None,
    peer_device: torch.device | None = None,
) -> dict:
    raw_critic = critic.module if hasattr(critic, "module") else critic
    raw_peer = (peer_critic.module if hasattr(peer_critic, "module") else peer_critic) if peer_critic is not None else None
    hand_indices = np.asarray(adapter.schema.header["hand_card"], dtype=np.int64)
    began = time.perf_counter()
    use_hl_gauss = bool(getattr(cfg, "critic_hl_gauss", True))
    short_coef = float(getattr(cfg, "critic_short_coef", 0.25) or 0.0)
    if (
        peer_critic is None
        and not (dist.is_available() and dist.is_initialized())
        and use_hl_gauss
        and not bool(getattr(raw_critic, "use_multi_head_critic", False))
        and bool(getattr(raw_critic, "use_dual_distributional_head", False))
        and bool(getattr(raw_critic, "freeze_encoder_for_dual_head", False))
        and hasattr(raw_critic, "extract_frozen_dual_head_features")
        and hasattr(raw_critic, "critic_dual_head")
    ):
        return _run_frozen_encoder_dual_head_optimization(
            critic,
            raw_critic,
            critic_optimizer,
            adapter,
            segments,
            cfg,
            device=device,
            rng=rng,
            hand_indices=hand_indices,
            short_coef=short_coef,
            began=began,
        )

    critic.train()
    if raw_peer is not None and peer_device is not None:
        ensure_cuda_linalg_initialized(device)
        ensure_cuda_linalg_initialized(peer_device)
        peer_critic.train()
        _sync_peer_weights(raw_peer, raw_critic, peer_device, device)

    seg_last_critic = {
        id(s): (int(np.flatnonzero(s["critic_mask"])[-1]) + 1 if s["critic_mask"].any() else 0)
        for s in segments
    }
    critic_steps = 0
    overflow_steps = 0
    critic_samples = 0
    sum_value_loss = 0.0
    sum_critic_obj = 0.0
    grad_norms: list[float] = []
    scaler = getattr(critic_optimizer, "amp_scaler", None)
    use_hl_gauss = bool(getattr(cfg, "critic_hl_gauss", True))
    short_coef = float(getattr(cfg, "critic_short_coef", 0.25) or 0.0)
    if bool(getattr(raw_critic, "use_multi_head_critic", False)) and hasattr(raw_critic, "critic_multi_head"):
        _populate_multi_head_segment_targets(
            raw_critic, adapter, segments, gamma=float(cfg.gamma), device=device, precision=cfg.precision, hand_indices=hand_indices
        )

    for _epoch in range(cfg.critic_epochs):
        groups = _build_microbatch_groups(
            segments,
            mask_key="critic_mask",
            batch_segments=cfg.critic_batch_size,
            tbptt_chunk=0 if cfg.full_episode_bptt else cfg.tbptt_chunk,
            effective_batch_samples=cfg.critic_effective_batch_size,
            rng=rng,
        )
        if not groups:
            break

        primary_states: dict[tuple[int, ...], object] = {}
        peer_states: dict[tuple[int, ...], object] = {}

        for group in groups:
            critic_optimizer.zero_grad(set_to_none=True)
            primary_items, peer_items = _shard_group_items(
                group,
                seg_last_critic,
                can_shard=peer_critic is not None and peer_device is not None,
            )

            if peer_critic is not None and peer_device is not None and peer_items:
                peer_critic.zero_grad(set_to_none=True)
                peer_out: dict[str, float | int] = {"samples": 0, "loss": 0.0, "obj": 0.0}
                peer_err: list[BaseException] = []
                peer_scale = float(scaler.get_scale()) if scaler is not None and scaler.is_enabled() else 1.0

                def run_peer(
                    items=peer_items,
                    p_scale=peer_scale,
                    out_buf=peer_out,
                    err_buf=peer_err,
                ):
                    try:
                        p_ctx = torch.cuda.device(peer_device) if peer_device.type == "cuda" else nullcontext()
                        with p_ctx:
                            s_p, l_p, o_p = _critic_run_items(
                                peer_critic,
                                None,
                                adapter,
                                items,
                                peer_states,
                                device=peer_device,
                                precision=cfg.precision,
                                loss_scale=p_scale,
                                hand_indices=hand_indices,
                                use_hl_gauss=use_hl_gauss,
                                short_coef=short_coef,
                            )
                        out_buf["samples"] = s_p
                        out_buf["loss"] = l_p
                        out_buf["obj"] = o_p
                    except BaseException as exc:  # pragma: no cover - re-raised on main thread
                        err_buf.append(exc)

                thread = threading.Thread(target=run_peer)
                thread.start()
                m_ctx = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
                with m_ctx:
                    grp_s_main, grp_loss_main, grp_obj_main = _critic_run_items(
                        critic,
                        critic_optimizer,
                        adapter,
                        primary_items,
                        primary_states,
                        device=device,
                        precision=cfg.precision,
                        hand_indices=hand_indices,
                        use_hl_gauss=use_hl_gauss,
                        short_coef=short_coef,
                    )
                thread.join()
                if peer_err:
                    raise peer_err[0]
                _reduce_peer_grads(raw_critic, raw_peer, device, peer_device)
                grp_samples = grp_s_main + int(peer_out["samples"])
                grp_loss = grp_loss_main + float(peer_out["loss"])
                grp_obj = grp_obj_main + float(peer_out["obj"])
            else:
                grp_samples, grp_loss, grp_obj = _critic_run_items(
                    critic,
                    critic_optimizer,
                    adapter,
                    primary_items,
                    primary_states,
                    device=device,
                    precision=cfg.precision,
                    hand_indices=hand_indices,
                    use_hl_gauss=use_hl_gauss,
                    short_coef=short_coef,
                )

            if grp_samples == 0:
                critic_optimizer.zero_grad(set_to_none=True)
                continue

            grad_norm = _optimizer_step(
                raw_critic, critic_optimizer, float(grp_samples), cfg.critic_max_grad_norm
            )
            if grad_norm is None:
                overflow_steps += 1
                continue

            raw_critic.mark_weights_updated()
            if raw_peer is not None and peer_device is not None:
                _sync_peer_weights(raw_peer, raw_critic, peer_device, device)
            critic_steps += 1
            critic_samples += grp_samples
            sum_value_loss += grp_loss
            sum_critic_obj += grp_obj
            grad_norms.append(float(grad_norm))

    return {
        "critic_steps": critic_steps,
        "critic_overflow_steps": overflow_steps,
        "critic_samples": critic_samples,
        "critic_update_seconds": time.perf_counter() - began,
        "metrics": {
            "value_loss": sum_value_loss / float(max(1, critic_samples)) if critic_samples else 0.0,
            "critic_dist_loss": sum_critic_obj / float(max(1, critic_samples)) if critic_samples else 0.0,
            "critic_grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        },
    }


def optimize_state_separate(
    actor,
    critic,
    behavior,
    actor_optimizer,
    critic_optimizer,
    adapter,
    segments: list[dict],
    cfg: StatePPOConfig,
    *,
    rng: np.random.Generator,
    actor_device: torch.device | str,
    critic_device: torch.device | str | None = None,
    peer_critic=None,
    peer_device: torch.device | str | None = None,
    peer_actor=None,
    peer_actor_device: torch.device | str | None = None,
    peer_behavior=None,
    anchor=None,
    anchor_device: torch.device | str | None = None,
    actor_enabled: bool = True,
    lr_controller=None,
    critic_extra_segments: list[dict] | None = None,
) -> dict:
    """Run full v3 PPO optimization with separate/concurrent Actor and Critic updates."""
    actor_device = torch.device(actor_device)
    critic_device = actor_device if critic_device is None else torch.device(critic_device)
    peer_device = None if peer_device is None else torch.device(peer_device)
    peer_actor_device = None if peer_actor_device is None else torch.device(peer_actor_device)
    shared_critic = critic is None or critic is actor

    if cfg.full_episode_bptt:
        versions = {seg.get("behavior_version") for seg in segments}
        if None in versions or len(versions) > 1:
            raise ValueError("Full-episode BPTT cannot mix behavior policy versions")
        for seg in segments:
            if not seg.get("full_episode", False) or not seg.get("has_complete_prefix", False):
                raise ValueError("Full-episode BPTT requires complete, single-version episodes from reset")
            if len(seg["raw_obs"]) and not (seg["terminated"][-1] or seg["truncated"][-1]):
                raise ValueError("Full-episode BPTT requires an actual episode boundary")
            if seg.get("h0_actor") is not None:
                raise ValueError("Full-episode BPTT must start from empty Actor memory")

    targets_info = prepare_state_rollout_targets(
        segments,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        critic_gae_lambda=cfg.critic_gae_lambda,
        choice_only=cfg.actor_choice_only,
        critic_warmup=not actor_enabled,
        per_role_advantage_norm=bool(getattr(cfg, "per_role_advantage_norm", False)),
        upgo_coef=float(getattr(cfg, "upgo_coef", 0.0) or 0.0),
        rnd_adv_ratio=float(getattr(cfg, "rnd_adv_ratio", 0.0) or 0.0),
        critic_mc_mix=float(getattr(cfg, "critic_mc_mix", 0.0) or 0.0),
        critic_short_gamma=float(getattr(cfg, "critic_short_gamma", 0.975) or 0.975),
    )

    anchor_cache_per_seg: dict[int, torch.Tensor] | None = None
    if actor_enabled and cfg.anchor_kl_coef > 0:
        has_active_actor_rows = any(int(seg["actor_mask"].sum()) > 0 for seg in segments)
        if anchor is None and has_active_actor_rows:
            raise NonRetryableTrainingError("anchor_kl_coef > 0 requires a non-None anchor model")
        if anchor is not None and has_active_actor_rows:
            anchor_dev = actor_device if anchor_device is None else torch.device(anchor_device)
            hand_indices = np.asarray(adapter.schema.header["hand_card"], dtype=np.int64)
            anchor_cache_per_seg = _build_actor_logp_cache(
                anchor,
                adapter,
                segments,
                cfg,
                model_device=anchor_dev,
                store_device=actor_device,
                h0_key="h0_anchor",
                hand_indices=hand_indices,
            )
            for seg in segments:
                seg.pop("h0_anchor", None)
                expected_rows = int(seg["actor_mask"].sum())
                if expected_rows > 0:
                    cached_t = anchor_cache_per_seg.get(id(seg))
                    if isinstance(cached_t, tuple):
                        expected_plays = int((seg["actor_mask"] & (seg["actions"] >= 1) & (seg["actions"] < 2305)).sum())
                        if cached_t[0].shape != (expected_rows, 7) or cached_t[1].shape != (expected_plays, 576):
                            raise NonRetryableTrainingError(
                                f"Compact anchor cache mismatch: expected ({expected_rows}, 7)/({expected_plays}, 576), "
                                f"got {tuple(cached_t[0].shape)}/{tuple(cached_t[1].shape)}"
                            )
                    elif cached_t is None or cached_t.shape != (expected_rows, 2307):
                        raise NonRetryableTrainingError(
                            f"Anchor cache coverage mismatch: expected ({expected_rows}, 2307), "
                            f"got {None if cached_t is None else tuple(cached_t.shape)}"
                        )

    if shared_critic:
        actor_result = _run_actor_optimization(
            actor,
            behavior,
            actor_optimizer,
            adapter,
            segments,
            cfg,
            device=actor_device,
            rng=rng,
            shared_critic=True,
            actor_enabled=actor_enabled,
            lr_controller=lr_controller,
            peer_actor=peer_actor,
            peer_device=peer_actor_device,
            peer_behavior=peer_behavior,
            anchor_cache_per_seg=anchor_cache_per_seg,
        )
        metrics = {
            **actor_result["metrics"],
            "value_loss": actor_result["metrics"].get("shared_value_loss", 0.0),
            "critic_grad_norm": actor_result["metrics"]["actor_grad_norm"],
            "explained_variance": targets_info["explained_variance"],
            "ev_mc": targets_info.get("ev_mc", float("nan")),
            "ev_mc_games": targets_info.get("ev_mc_games", 0),
            "mc_rmse": targets_info.get("mc_rmse", float("nan")),
            "mc_mae": targets_info.get("mc_mae", float("nan")),
            "mc_corr": targets_info.get("mc_corr", float("nan")),
            "mc_spearman": targets_info.get("mc_spearman", float("nan")),
            "mc_calib_slope": targets_info.get("mc_calib_slope", float("nan")),
            "mc_bias": targets_info.get("mc_bias", float("nan")),
            "mc_sign_acc": targets_info.get("mc_sign_acc", float("nan")),
            "td_err_rms": targets_info.get("td_err_rms", float("nan")),
            "advantage_std": targets_info["advantage_std"],
        }
        metrics["loss"] = (
            metrics["policy_loss"]
            + cfg.value_coef * metrics["value_loss"]
            - cfg.entropy_coef * metrics["entropy"]
        )
        return {
            **actor_result,
            "critic_steps": actor_result["critic_steps"],
            "critic_overflow_steps": actor_result["actor_overflow_steps"],
            "critic_samples": actor_result["critic_samples"],
            "critic_update_seconds": actor_result["actor_update_seconds"],
            "actor_choice_samples": targets_info["actor_eligible_count"],
            "warmup_mc_games": targets_info["warmup_mc_games"],
            "metrics": metrics,
        }

    critic_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
    critic_out: dict = {}
    critic_error: list[BaseException] = []
    concurrent = critic_device != actor_device
    critic_done_event = threading.Event() if concurrent else None

    critic_train_segments = list(segments) + list(critic_extra_segments) if critic_extra_segments else segments

    def run_critic():
        try:
            c_ctx = torch.cuda.device(critic_device) if critic_device.type == "cuda" else nullcontext()
            with c_ctx:
                critic_out.update(
                    _run_critic_optimization(
                        critic,
                        critic_optimizer,
                        adapter,
                        critic_train_segments,
                        cfg,
                        device=critic_device,
                        rng=critic_rng,
                        peer_critic=peer_critic,
                        peer_device=peer_device,
                    )
                )
                critic_optimizer.zero_grad(set_to_none=True)
                if critic_device.type == "cuda":
                    torch.cuda.synchronize(critic_device)
            if critic_done_event is not None:
                critic_done_event.set()
        except BaseException as exc:  # pragma: no cover - propagated immediately
            critic_error.append(exc)

    critic_thread = None
    if concurrent:
        ensure_cuda_linalg_initialized(actor_device)
        ensure_cuda_linalg_initialized(critic_device)
        ensure_cuda_linalg_initialized(peer_device)
        ensure_cuda_linalg_initialized(peer_actor_device)
        critic_thread = threading.Thread(target=run_critic)
        critic_thread.start()

    if actor_enabled:
        peer_ready_event = (
            critic_done_event
            if (concurrent and peer_actor_device is not None and peer_actor_device in (critic_device, peer_device))
            else None
        )
        actor_result = _run_actor_optimization(
            actor,
            behavior,
            actor_optimizer,
            adapter,
            segments,
            cfg,
            device=actor_device,
            rng=rng,
            shared_critic=False,
            lr_controller=lr_controller,
            peer_actor=peer_actor,
            peer_device=peer_actor_device,
            peer_behavior=peer_behavior,
            peer_ready_event=peer_ready_event,
            anchor_cache_per_seg=anchor_cache_per_seg,
        )
    else:
        actor_lr_event = None
        if lr_controller is not None:
            actor_lr_event = lr_controller.finish_update(
                actor_optimizer, actor_enabled=False, committed_steps=0
            )
        actor_result = {
            "actor_steps": 0,
            "actor_overflow_steps": 0,
            "actor_samples": 0,
            "kl_stops": 0,
            "rejected_groups": 0,
            "stopped_early": False,
            "initial_logp_errors": [],
            "actor_lr_event": actor_lr_event,
            "actor_update_seconds": 0.0,
            "reference_seconds": 0.0,
            "metrics": {
                "policy_loss": 0.0,
                "entropy": 0.0,
                "card_entropy": 0.0,
                "tile_entropy": 0.0,
                "approx_kl": 0.0,
                "card_kl": 0.0,
                "tile_kl": 0.0,
                "reference_kl": 0.0,
                "anchor_kl": 0.0,
                "anchor_card_kl": 0.0,
                "anchor_tile_kl": 0.0,
                "clip_fraction": 0.0,
                "mean_ratio": 1.0,
                "actor_grad_norm": 0.0,
            },
        }

    if concurrent and critic_thread is not None:
        critic_thread.join()
    else:
        run_critic()

    if critic_error:
        raise critic_error[0]

    combined_metrics = {
        **actor_result["metrics"],
        **critic_out["metrics"],
        "explained_variance": targets_info["explained_variance"],
        "ev_mc": targets_info.get("ev_mc", float("nan")),
        "ev_mc_games": targets_info.get("ev_mc_games", 0),
        "mc_rmse": targets_info.get("mc_rmse", float("nan")),
        "mc_mae": targets_info.get("mc_mae", float("nan")),
        "mc_corr": targets_info.get("mc_corr", float("nan")),
        "mc_spearman": targets_info.get("mc_spearman", float("nan")),
        "mc_calib_slope": targets_info.get("mc_calib_slope", float("nan")),
        "mc_bias": targets_info.get("mc_bias", float("nan")),
        "mc_sign_acc": targets_info.get("mc_sign_acc", float("nan")),
        "td_err_rms": targets_info.get("td_err_rms", float("nan")),
        "role_explained_variance": targets_info.get("role_explained_variance", {}),
        "role_ev_mc": targets_info.get("role_ev_mc", {}),
        "role_mc_bias": targets_info.get("role_mc_bias", {}),
        "role_mc_bias_span": targets_info.get("role_mc_bias_span", 0.0),
        "phase_ev_mc": targets_info.get("phase_ev_mc", {}),
        "critic_replay_segments": len(critic_extra_segments) if critic_extra_segments else 0,
        "advantage_std": targets_info["advantage_std"],
        "play_raw_adv_std": targets_info.get("play_raw_adv_std", 0.0),
        "wait_raw_adv_std": targets_info.get("wait_raw_adv_std", 0.0),
        "play_norm_adv_mean": targets_info.get("play_norm_adv_mean", 0.0),
        "wait_norm_adv_mean": targets_info.get("wait_norm_adv_mean", 0.0),
        "play_frac": targets_info.get("play_frac", 0.0),
        "play_adv_mc_sign_agree": targets_info.get("play_adv_mc_sign_agree", float("nan")),
        **{k: targets_info[k] for k in ("rnd_adv_ratio_target", "rnd_adv_ratio_achieved", "rnd_raw_adv_std", "rnd_scaled_adv_std", "rnd_ext_adv_corr") if k in targets_info},
    }
    combined_metrics["loss"] = (
        combined_metrics["policy_loss"]
        + cfg.value_coef * combined_metrics["value_loss"]
        - cfg.entropy_coef * combined_metrics["entropy"]
    )
    return {
        "actor_steps": actor_result["actor_steps"],
        "critic_steps": critic_out["critic_steps"],
        "actor_overflow_steps": actor_result["actor_overflow_steps"],
        "critic_overflow_steps": critic_out["critic_overflow_steps"],
        "actor_samples": actor_result["actor_samples"],
        "critic_samples": critic_out["critic_samples"],
        "actor_choice_samples": targets_info["actor_eligible_count"],
        "kl_stops": actor_result["kl_stops"],
        "rejected_groups": actor_result["rejected_groups"],
        "stopped_early": actor_result["stopped_early"],
        "initial_logp_errors": actor_result["initial_logp_errors"],
        "actor_lr_event": actor_result["actor_lr_event"],
        "actor_update_seconds": actor_result["actor_update_seconds"],
        "critic_update_seconds": critic_out["critic_update_seconds"],
        "reference_seconds": actor_result["reference_seconds"],
        "warmup_mc_games": targets_info["warmup_mc_games"],
        "metrics": combined_metrics,
    }


def state_ppo_update(model, optimizer, sequences: Iterable[dict], *, config=None, scaler=None):
    """Sequence PPO update API preserved for smoke tests and shared-critic callers."""
    cfg = config or StatePPOConfig()
    seq_list = list(sequences)
    if not seq_list:
        raise ValueError("Expected at least one trajectory sequence")
    device = next(model.parameters()).device
    raw_model = model.module if hasattr(model, "module") else model
    model.train()
    if scaler is not None and getattr(optimizer, "amp_scaler", None) is None:
        optimizer.amp_scaler = scaler
    tbptt = max(1, int(getattr(cfg, "tbptt_chunk", 64)))
    epochs = max(1, int(getattr(cfg, "epochs", 1)))
    totals = {
        "loss": 0.0,
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "mean_ratio": 0.0,
        "grad_norm": 0.0,
        "samples": 0,
        "sequences": len(seq_list),
    }
    updates = 0
    overflow_steps = 0

    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        epoch_samples = 0
        sum_loss = 0.0
        sum_pol = 0.0
        sum_val = 0.0
        sum_ent = 0.0
        sum_ratio = 0.0
        sum_kl = 0.0

        for seq in seq_list:
            t_len = int(seq["header"].shape[0])
            if t_len == 0:
                continue
            valid = seq.get("valid")
            if valid is None:
                valid = torch.ones(t_len, dtype=torch.bool, device=device)
            else:
                valid = torch.as_tensor(valid, dtype=torch.bool, device=device)
            if not valid.any():
                continue

            h0 = seq.get("initial_state")
            state = (
                raw_model.initial_state(1, device=device)
                if h0 is None
                else PolicyMemory(h0.temporal.detach(), id(raw_model), raw_model.memory_generation)
            )
            header = seq["header"].to(device)
            entities = seq["entities"].to(device)
            entity_mask = seq["entity_mask"].to(device)
            legal = seq["legal_action_mask"].to(device)
            hands = seq["hand_card_ids"].to(device)
            actions = seq["actions"].to(device)
            old_lp = (seq["old_log_probs"] if "old_log_probs" in seq else seq["old_logp"]).to(device)
            returns = seq["returns"].to(device)
            adv = seq["advantages"].to(device)

            for start in range(0, t_len, tbptt):
                end = min(t_len, start + tbptt)
                chunk_valid = valid[start:end]
                c_cnt = int(chunk_valid.sum().item())
                state = rebind_memory(state, raw_model)
                if c_cnt == 0:
                    with torch.no_grad(), _amp_context(device, cfg.precision):
                        _, _, state = model.forward_state(
                            header[start:end],
                            entities[start:end],
                            entity_mask[start:end],
                            legal[start:end],
                            state=state,
                            hand_card_ids=hands[start:end],
                            compute_value=True,
                        )
                    state = raw_model.detach_state(state)
                    continue

                with _amp_context(device, cfg.precision):
                    logp, values, state = model.forward_state(
                        header[start:end],
                        entities[start:end],
                        entity_mask[start:end],
                        legal[start:end],
                        state=state,
                        hand_card_ids=hands[start:end],
                        compute_value=True,
                    )
                state = raw_model.detach_state(state)
                sel_logp = logp[chunk_valid].float()
                sel_val = values[chunk_valid].float()
                sel_act = actions[start:end][chunk_valid]
                sel_old = old_lp[start:end][chunk_valid].float()
                sel_ret = returns[start:end][chunk_valid].float()
                sel_adv = adv[start:end][chunk_valid].float()

                new_lp = sel_logp.gather(-1, sel_act[:, None]).squeeze(-1)
                if epoch == 0 and updates == 0 and cfg.max_initial_logp_error is not None:
                    err = float((new_lp - sel_old).abs().max().detach().cpu())
                    if err > cfg.max_initial_logp_error:
                        raise RuntimeError(
                            f"Initial log-prob mismatch {err:.6f} > {cfg.max_initial_logp_error}"
                        )

                log_ratio = new_lp - sel_old
                ratio = log_ratio.exp()
                policy_loss = -torch.minimum(
                    ratio * sel_adv,
                    ratio.clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * sel_adv,
                ).mean()
                value_loss = 0.5 * (sel_val - sel_ret).square().mean()
                card_h, tile_h = factorized_entropy(sel_logp)
                entropy = (card_h + tile_h).mean()
                if cfg.card_entropy_coef is not None and cfg.tile_entropy_coef is not None:
                    entropy_term = cfg.card_entropy_coef * card_h.mean() + cfg.tile_entropy_coef * tile_h.mean()
                else:
                    entropy_term = cfg.entropy_coef * entropy
                loss = policy_loss + cfg.value_coef * value_loss - entropy_term
                backward_loss(loss * float(c_cnt), optimizer)

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    sum_kl += float(approx_kl) * c_cnt
                    sum_loss += float(loss.detach()) * c_cnt
                    sum_pol += float(policy_loss.detach()) * c_cnt
                    sum_val += float(value_loss.detach()) * c_cnt
                    sum_ent += float(entropy.detach()) * c_cnt
                    sum_ratio += float(ratio.mean().detach()) * c_cnt
                    epoch_samples += c_cnt

        if epoch_samples == 0:
            optimizer.zero_grad(set_to_none=True)
            continue

        mean_kl = sum_kl / float(epoch_samples)
        if cfg.target_kl is not None and mean_kl > cfg.target_kl:
            optimizer.zero_grad(set_to_none=True)
            break

        grad_norm = _optimizer_step(raw_model, optimizer, float(epoch_samples), cfg.max_grad_norm)
        if grad_norm is None:
            overflow_steps += 1
            continue

        raw_model.mark_weights_updated()
        updates += 1
        totals["samples"] = max(totals["samples"], epoch_samples)
        totals["loss"] += sum_loss / float(epoch_samples)
        totals["policy_loss"] += sum_pol / float(epoch_samples)
        totals["value_loss"] += sum_val / float(epoch_samples)
        totals["entropy"] += sum_ent / float(epoch_samples)
        totals["mean_ratio"] += sum_ratio / float(epoch_samples)
        totals["grad_norm"] += float(grad_norm)

    denom = max(1, updates)
    return {
        **{k: v / denom for k, v in totals.items() if k not in ("samples", "sequences")},
        "samples": totals["samples"],
        "sequences": totals["sequences"],
        "updates": updates,
        "overflow_steps": overflow_steps,
    }
