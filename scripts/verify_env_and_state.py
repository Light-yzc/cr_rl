#!/usr/bin/env python3
"""Step 1 Engineering Sanity Verification before Critic/Actor-Critic Benchmarks.

Verifies (per 6-point experimental protocol):
  1. Environment lock: simulator JAR SHA256, checkpoint SHA256, GPU/CUDA info.
  2. Simulator determinism and `E_ID` entity persistence across `H=20` (8.0s).
  3. Recurrent state (`KDA/GQA`) equivalence: step-by-step `critic.step()` vs chunked
     `critic.forward_state()` vs `burn_in_memory()` + `clone_memory()` + `slice_memory()`.
  4. Zero-sum reward & terminal mask integrity + exact `Phi_tower` cancellation match.
  5. Mathematical audit of Actor `reserve_to_wait` WAIT-frame gradient leak on real states.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CRRL_ALLOW_TF32", "0")
os.environ.setdefault("CRRL_VARLEN_ENTITY", "1")
os.environ.setdefault("CRRL_KDA_FUSED_PROJECTIONS", "1")
os.environ.setdefault("CRRL_KDA_FUSED_STEP", "1")
os.environ.setdefault("CRRL_GQA_FUSED_APPEND", "1")
os.environ.setdefault("CRRL_SPARSE_PLACEMENT", "1")

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch

from cr_rl.checkpoint_io import load_checkpoint
from cr_rl.client.schema_v4 import SchemaV4 as S
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.rollout_turbo import GPUObservationAdapter
from cr_rl.models.state_policy import (
    clone_memory,
    enemy_priv_indices,
    rebind_memory,
    slice_memory,
    state_model_from_checkpoint,
    state_value_model_from_checkpoint,
)
from cr_rl.training.rewards import RewardConfig, shaped_rewards, tower_potentials
from cr_rl.training.state_ppo import burn_in_memory


def sha256_short(path: Path) -> str:
    if not path.is_file():
        return "MISSING"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:16]


def main() -> None:
    run_dir = ROOT / "runs/longrun_plan_b_bc1264_v8_largebatch"
    ppo_ckpt_path = run_dir / "ppo_latest.safetensors"
    anc_ckpt_path = run_dir / "opponents/opponent_000000.safetensors"
    jar_path = ROOT / ".cache/vendor/crforge/env/build/install/env/lib/env-1.0-SNAPSHOT.jar"

    report: dict = {
        "env_lock": {
            "jar_sha256": sha256_short(jar_path),
            "ppo_latest_sha256": sha256_short(ppo_ckpt_path),
            "human_bc_sha256": sha256_short(anc_ckpt_path),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
            "allow_tf32": os.environ.get("CRRL_ALLOW_TF32"),
        }
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(ppo_ckpt_path, map_location="cpu")
    report["env_lock"]["ppo_updates"] = int(ckpt.get("updates", -1))

    actor = state_model_from_checkpoint(ckpt, device=device).eval()
    critic = state_value_model_from_checkpoint(ckpt, device=device).eval()
    critic.tower_phi_weights = (0.15, 0.20, 0.15)

    env = CrForgeVector(count=4, threads=4, independent=True, decision_ticks=8)
    env.set_autoreset(False)
    schema = env.vector.schema
    adapter = CrForgeObservationAdapter(schema, int(actor.cfg.vocab_size))
    gpu_adapter = GPUObservationAdapter(adapter, device)
    ep_idx = np.asarray(enemy_priv_indices(schema), dtype=np.int64)
    reward_cfg = RewardConfig(enabled=True, princess=0.15, king=0.20, crown=0.15, overflow=0.0, army_potential_weight=0.0)

    deck0 = ["Giant", "Sparky", "MinionHorde", "Wizard", "MiniPekka", "DarkPrince", "ElixirCollector", "Rage"]
    deck1 = ["Giant", "Balloon", "Wizard", "Arrows", "MiniPekka", "Minions", "Zap", "Fireball"]
    # Verify card names exist in deck pool or fall back to env.deck
    try:
        for lane in range(4):
            s_seed = 424242 if lane < 2 else (424242 + lane)
            env.vector.reset_env(lane, s_seed, deck0, deck1, [0] * 8, [0] * 8)
    except Exception:
        deck0 = list(env.deck)
        deck1 = list(env.deck)
        for lane in range(4):
            s_seed = 424242 if lane < 2 else (424242 + lane)
            env.vector.reset_env(lane, s_seed, deck0, deck1, [0] * 8, [0] * 8)

    obs = env.observations.copy()
    masks = env.masks.copy()
    det_init_diff = int(np.abs(obs[0] - obs[1]).max())

    T = 140
    raw_obs_l0 = []
    raw_obs_l1 = []
    ep_l0 = []
    rew_s0 = []
    rew_s1 = []
    step_vals_critic = []

    mem_a0 = actor.initial_state(4, device=device)
    mem_a1 = actor.initial_state(4, device=device)
    mem_c0 = critic.initial_state(4, device=device)
    rng = np.random.default_rng(12345)

    for t in range(T):
        raw_obs_l0.append(obs[0, 0].copy())
        raw_obs_l1.append(obs[1, 0].copy())
        ep0_step = obs[:, 1, ep_idx]  # [4, 24]
        ep_l0.append(ep0_step[0].copy())

        raw0_t = torch.as_tensor(obs[:, 0], dtype=torch.int32, device=device)
        raw1_t = torch.as_tensor(obs[:, 1], dtype=torch.int32, device=device)
        h0, e0, em0, hc0 = gpu_adapter(raw0_t, 64)
        h1, e1, em1, hc1 = gpu_adapter(raw1_t, 64)
        m0_t = torch.as_tensor(masks[:, 0], dtype=torch.bool, device=device)
        m1_t = torch.as_tensor(masks[:, 1], dtype=torch.bool, device=device)
        ep0_t = torch.as_tensor(ep0_step, dtype=torch.int32, device=device)

        u0 = rng.random(4)
        u0[1] = u0[0]
        u1 = rng.random(4)
        u1[1] = u1[0]

        with torch.no_grad():
            a0, _, mem_a0 = actor.step_factorized_sample_fast(
                h0, e0, em0, m0_t, state=mem_a0, hand_card_ids=hc0, macro_uniforms=u0, tile_mode="argmax"
            )
            a1, _, mem_a1 = actor.step_factorized_sample_fast(
                h1, e1, em1, m1_t, state=mem_a1, hand_card_ids=hc1, macro_uniforms=u1, tile_mode="argmax"
            )
            v_c0, mem_c0 = critic.step(h0, e0, em0, state=mem_c0, enemy_priv=ep0_t)
            step_vals_critic.append(float(v_c0[0].item()))

        acts = np.stack([a0.cpu().numpy(), a1.cpu().numpy()], axis=1).astype(np.int32)
        prev_obs = obs.copy()
        env.step(acts)
        next_obs = env.observations.copy()
        next_masks = env.masks.copy()
        term_r = env.rewards.copy()
        done = env.dones.copy()
        sr, _ = shaped_rewards(
            prev_obs[0:1], next_obs[0:1], acts[0:1], term_r[0:1], done[0:1], schema, 0.9997, reward_cfg
        )
        rew_s0.append(float(sr[0, 0]))
        rew_s1.append(float(sr[0, 1]))
        obs, masks = next_obs, next_masks
        if bool(done[0]):
            break

    env.close()
    T_act = len(raw_obs_l0)
    obs_arr0 = np.stack(raw_obs_l0, axis=0)
    obs_arr1 = np.stack(raw_obs_l1, axis=0)
    ep_arr0 = np.stack(ep_l0, axis=0)

    det_traj_diff = int(np.abs(obs_arr0 - obs_arr1).max())
    rew_sum_err = float(np.max(np.abs(np.asarray(rew_s0) + np.asarray(rew_s1))))

    # Check 3: E_ID persistence over H=20 (8.0s)
    e_id_col = schema.entity["id"]
    e_kind_col = schema.entity["kind"]
    e_hp_col = schema.entity["hp"]
    e_cnt_col = schema.header["entity_count"][0]
    h_ints = schema.header_ints
    e_ints = schema.entity_ints
    id_matches = 0
    id_total = 0
    unique_ids_seen = set()
    for t in range(max(0, T_act - 20)):
        c_t = int(obs_arr0[t, e_cnt_col])
        c_f = int(obs_arr0[t + 20, e_cnt_col])
        rows_t = obs_arr0[t, h_ints : h_ints + c_t * e_ints].reshape(c_t, e_ints)
        rows_f = obs_arr0[t + 20, h_ints : h_ints + c_f * e_ints].reshape(c_f, e_ints)
        fut_ids = set(int(r[e_id_col]) for r in rows_f if r[e_kind_col] == 1 and r[e_hp_col] > 0)
        for r in rows_t:
            if r[e_kind_col] == 1 and r[e_hp_col] > 0:
                eid = int(r[e_id_col])
                unique_ids_seen.add(eid)
                id_total += 1
                if eid in fut_ids:
                    id_matches += 1

    # Check 4: Recurrent KDA/GQA equivalence
    raw_seq_t = torch.as_tensor(obs_arr0, dtype=torch.int32, device=device)
    h_seq, e_seq, em_seq, _ = gpu_adapter(raw_seq_t, 64)
    ep_seq = torch.as_tensor(ep_arr0, dtype=torch.int32, device=device)
    with torch.no_grad():
        v_full, _ = critic.forward_state(h_seq[None], e_seq[None], em_seq[None], enemy_priv=ep_seq[None])
        v_full_np = v_full[0].float().cpu().numpy()
        split = min(40, T_act // 2)
        h_bi = burn_in_memory(
            critic,
            adapter,
            [obs_arr0[:split]],
            device=device,
            precision="fp32",
            chunk_size=16,
        )[0]
        h_bi_cloned = slice_memory(clone_memory(h_bi, device=device, trim_gqa=True), [0], device=device)
        v_tail, _ = critic.forward_state(
            h_seq[None, split:],
            e_seq[None, split:],
            em_seq[None, split:],
            state=rebind_memory(h_bi_cloned, critic),
            enemy_priv=ep_seq[None, split:],
        )
        v_tail_np = v_tail[0].float().cpu().numpy()
        (_, _, phi_head, _), _ = critic.forward_state(
            h_seq[None], e_seq[None], em_seq[None], enemy_priv=ep_seq[None], return_aux=True
        )
        hp_pot, crown_pot = tower_potentials(obs_arr0, schema, reward_cfg)
        phi_ref = (hp_pot + crown_pot).astype(np.float32)
        phi_diff = float(np.max(np.abs(phi_head[0].float().cpu().numpy() - phi_ref)))

    step_np = np.asarray(step_vals_critic, dtype=np.float32)
    step_vs_full_max = float(np.max(np.abs(step_np - v_full_np)))
    burnin_vs_full_max = float(np.max(np.abs(v_tail_np - v_full_np[split:])))

    # Check 5: reserve_to_wait WAIT-frame gradient leak on real states
    leak_frames = 0
    grad_reserved_pos = []
    grad_afford_neg = []
    for t in range(min(T_act, 140)):
        elix = obs_arr0[t, S.H_ELIXIR] / float(S.ELIXIR_SCALE)
        costs = obs_arr0[t, S.H_HAND_COST : S.H_HAND_COST + 4]
        cards = obs_arr0[t, S.H_HAND_CARD : S.H_HAND_CARD + 4]
        if any(c >= 0 and co <= elix for c, co in zip(cards, costs)) and any(c >= 0 and co > elix for c, co in zip(cards, costs)):
            afford_mask = torch.tensor([c >= 0 and co <= elix for c, co in zip(cards, costs)], dtype=torch.bool)
            present_mask = torch.tensor([c >= 0 for c in cards], dtype=torch.bool)
            reserved_mask = present_mask & (~afford_mask)
            slots = torch.zeros(1, 4, requires_grad=True)
            wait = torch.tensor([[2.5]], requires_grad=True)
            cards_l = torch.cat([wait, slots], dim=-1)
            lp = torch.log_softmax(cards_l, dim=-1)
            wait_lp = torch.cat([lp[:, :1], lp[:, 1:5].masked_fill(~reserved_mask[None], float("-inf"))], dim=-1).logsumexp(-1)
            wait_lp.backward()
            g = slots.grad[0].detach().numpy()
            grad_reserved_pos.append(float(g[reserved_mask.numpy()].mean()))
            grad_afford_neg.append(float(g[afford_mask.numpy()].mean()))
            leak_frames += 1

    report["checks"] = {
        "steps_rolled": T_act,
        "determinism_init_max_diff": det_init_diff,
        "determinism_traj_max_diff": det_traj_diff,
        "zero_sum_reward_max_err": rew_sum_err,
        "e_id_unique_troops": len(unique_ids_seen),
        "e_id_8s_samples": id_total,
        "e_id_8s_survive_rate": round(id_matches / max(1, id_total), 4),
        "kda_step_vs_full_max_diff": round(step_vs_full_max, 7),
        "kda_burnin_slice_vs_full_max_diff": round(burnin_vs_full_max, 7),
        "phi_tower_vs_rewards_max_diff": round(phi_diff, 7),
        "reserve_to_wait_leak_frames": leak_frames,
        "reserve_to_wait_mean_grad_on_unaffordable_slot_when_WAIT": round(float(np.mean(grad_reserved_pos)) if grad_reserved_pos else 0.0, 5),
        "reserve_to_wait_mean_grad_on_affordable_slot_when_WAIT": round(float(np.mean(grad_afford_neg)) if grad_afford_neg else 0.0, 5),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
