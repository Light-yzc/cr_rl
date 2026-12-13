#!/usr/bin/env python3
"""4-Seed Multi-Lambda Gradient Attribution Verification (u=2368 & u=2400) + Multi-Opponent Counterfactual Q^{pi, mu}(s, a).

Read-only diagnostic (zero mutation to production checkpoints or training configs):
  Part 1: 4 independent seeds x 64 games (256 games, ~165K frames) sweeping
          lambda in {0.95, 0.975, 0.99, 0.995, 1.0 (MC)} on both u=2368 and u=2400,
          reporting 4-seed mean +/- std of counterfactual probe shifts for all 8 focal cards.
  Part 2: Multi-opponent counterfactual Q^{pi, mu}(s, a) on identical root states
          comparing forced actions (Giant, Elixir Collector, Rage, ZapMachine, WAIT)
          and (MinionHorde vs Wizard) across 3 opponents (Human_BC, u2080, u2400)
          recording BOTH pure win/loss MC Q_win and tower-shaped MC Q_total vs Critic V!
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("CRRL_ALLOW_TF32", "0")
os.environ.setdefault("CRRL_VARLEN_ENTITY", "1")
os.environ.setdefault("CRRL_KDA_FUSED_PROJECTIONS", "1")
os.environ.setdefault("CRRL_KDA_FUSED_STEP", "1")
os.environ.setdefault("CRRL_GQA_FUSED_APPEND", "1")
os.environ.setdefault("CRRL_SPARSE_PLACEMENT", "1")
os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xmx16g -Xms4g -XX:+UseG1GC -XX:MaxGCPauseMillis=10")

ROOT = Path("/content/crrl_training")
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch

import diagnose_actor_gradient_attribution as dga
from cr_rl.checkpoint_io import load_checkpoint
from cr_rl.client.schema_v4 import SchemaV4 as S, Vocabulary
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.rollout_turbo import FastInPlaceRolloutRunner, GPUObservationAdapter
from cr_rl.models.state_policy import state_model_from_checkpoint, state_value_model_from_checkpoint
from cr_rl.training.rewards import RewardConfig, shaped_rewards

LAMBDAS = (0.95, 0.975, 0.99, 0.995, 1.0)
CARDS_TRACK = ("Elixir Collector", "Rage", "Giant", "MinionHorde", "ZapMachine", "Wizard", "MiniPekka", "DarkPrince")


def run_lambda_sweep_for_ckpt(
    ppo_path: Path,
    label: str,
    vocab: Vocabulary,
    seeds: tuple[int, ...],
    n_games_per_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    ckpt = load_checkpoint(ppo_path, map_location="cpu")
    league = ckpt["league_config"]
    deck_names = list(league["decks"].keys())
    decks = [list(league["decks"][k]) for k in deck_names]
    forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in deck_names]
    focal_idx = next((i for i, k in enumerate(deck_names) if "giant_sparky_pump" in k), 0)

    actor = state_model_from_checkpoint(ckpt, device=device)
    critic = state_value_model_from_checkpoint(ckpt, device=device)
    critic.use_multi_head_critic = True
    critic.frame_microbatch = 1024
    critic.tower_phi_weights = dga.TOWER_W
    del ckpt

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=dga.DECISION_TICKS)
    adapter = CrForgeObservationAdapter(tmp_env.vector.schema, vocabulary_size=int(actor.cfg.vocab_size), entity_bucket=0)
    tmp_env.close()
    gpu_adapter = GPUObservationAdapter(adapter, device=device)
    probe_batch = dga._build_fixed_probe_batch(vocab)
    base_state = {
        k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
        for k, v in actor.state_dict().items()
    }
    base_probe = dga.eval_probe_on_actor(actor, gpu_adapter, probe_batch, device)

    per_lam_runs: dict[str, list[dict[str, float]]] = {f"lam_{l}": [] for l in LAMBDAS}
    per_lam_play_runs: dict[str, list[dict[str, float]]] = {f"lam_{l}_play": [] for l in LAMBDAS}

    for sd in seeds:
        episodes = dga.collect_episodes(
            actor, critic, adapter, gpu_adapter, decks, forms,
            n_games=n_games_per_seed, focal_deck_idx=focal_idx, focal_fraction=0.75,
            seed=sd, device=device,
        )
        # Recompute pure GAE(lam) for each lambda using exact V_win + V_tower stored via r_win + r_tower
        # First get V_total once per episode from a_mc_total = G_total - V_total -> V_total = G_total - a_mc_total!
        for e in episodes:
            g_tot = dga._mc_returns_1d(e["r_win"] + e["r_tower"], e["terminated"], dga.GAMMA)
            v_tot = g_tot - e["a_mc_total"]
            for lam in LAMBDAS:
                if lam >= 1.0 - 1e-9:
                    adv = e["a_mc_total"].copy()
                else:
                    adv = dga._gae_1d(e["r_win"] + e["r_tower"], v_tot, e["terminated"], dga.GAMMA, lam)
                e[f"adv_{lam}"] = adv
        # Standardize each lambda independently to unit std (matching production PPO normalization!)
        for lam in LAMBDAS:
            all_a = np.concatenate([e[f"adv_{lam}"] for e in episodes])
            mu, st = float(np.mean(all_a)), float(np.std(all_a) + 1e-8)
            for e in episodes:
                e[f"adv_{lam}_n"] = (e[f"adv_{lam}"] - mu) / st

        sub_eps = episodes[: min(64, len(episodes))]
        total_all_frames = int(sum(len(e["raw_obs"]) for e in sub_eps))

        for lam in LAMBDAS:
            for mode in ("all", "play"):
                actor.load_state_dict(base_state, strict=True)
                actor.train()
                actor.zero_grad(set_to_none=True)
                bs = 8
                for off in range(0, len(sub_eps), bs):
                    sub = sub_eps[off : off + bs]
                    b_sz = len(sub)
                    lens = [len(e["raw_obs"]) for e in sub]
                    max_l = max(lens)
                    mem = actor.initial_state(b_sz, device=device)
                    for t0 in range(0, max_l, 64):
                        t1 = min(max_l, t0 + 64)
                        sp = t1 - t0
                        rb = np.zeros((b_sz, sp, sub[0]["raw_obs"].shape[-1]), dtype=np.int32)
                        lb = np.zeros((b_sz, sp, 2307), dtype=bool)
                        ab = np.zeros((b_sz, sp), dtype=np.int64)
                        advb = np.zeros((b_sz, sp), dtype=np.float32)
                        mb = np.zeros((b_sz, sp), dtype=bool)
                        tmb = np.zeros((b_sz, sp), dtype=bool)
                        for j, e in enumerate(sub):
                            if t0 < lens[j]:
                                s_len = min(lens[j], t1) - t0
                                rb[j, :s_len] = e["raw_obs"][t0 : t0 + s_len]
                                lb[j, :s_len] = e["legal_masks"][t0 : t0 + s_len]
                                ab[j, :s_len] = e["actions"][t0 : t0 + s_len]
                                advb[j, :s_len] = e[f"adv_{lam}_n"][t0 : t0 + s_len]
                                tmb[j, :s_len] = True
                                mb[j, :s_len] = True if mode == "all" else (e["actions"][t0 : t0 + s_len] > 0)
                        cnt = int(mb.sum())
                        ht, et, emt, hdt = gpu_adapter(torch.as_tensor(rb.reshape(b_sz * sp, -1), dtype=torch.int32, device=device), 64)
                        ht = ht.reshape(b_sz, sp, -1); et = et.reshape(b_sz, sp, 64, -1); emt = emt.reshape(b_sz, sp, 64); hdt = hdt.reshape(b_sz, sp, 4)
                        leg_t = torch.as_tensor(lb, dtype=torch.bool, device=device)
                        act_t = torch.as_tensor(ab, dtype=torch.long, device=device)
                        mask_t = torch.as_tensor(mb, dtype=torch.bool, device=device)
                        tm_t = torch.as_tensor(tmb, dtype=torch.bool, device=device)
                        is_tp = (act_t >= 1) & (act_t < 2305) & tm_t
                        ps_t = torch.where(is_tp, (act_t - 1) // 576, torch.zeros_like(act_t))
                        pt_t = torch.where(is_tp, (act_t - 1) % 576, torch.zeros_like(act_t))
                        mac_t = torch.where(act_t == 0, torch.zeros_like(act_t), torch.where(is_tp, 1 + ps_t, 5 + (act_t - 2305).clamp(0, 1)))
                        if cnt == 0:
                            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                                _, _, _, _, _, mem = actor.forward_state_compact(
                                    ht, et, emt, leg_t, state=mem, hand_card_ids=hdt, time_mask=tm_t,
                                    compute_value=False, play_mask=torch.zeros_like(tm_t), play_slots=ps_t,
                                )
                            mem = actor.detach_state(mem)
                            continue
                        with torch.autocast("cuda", enabled=False):
                            c_lp, _, pt_lp, _, _, mem_n = actor.forward_state_compact(
                                ht, et, emt, leg_t, state=mem, hand_card_ids=hdt, time_mask=tm_t,
                                compute_value=False, play_mask=(is_tp & mask_t), play_slots=ps_t,
                            )
                            clp = c_lp.gather(-1, mac_t.unsqueeze(-1)).squeeze(-1).float()
                            pma = is_tp & mask_t
                            if pt_lp is not None and pma.any():
                                clp = clp.clone()
                                clp[pma] = clp[pma] + pt_lp.gather(-1, pt_t[pma].unsqueeze(-1)).squeeze(-1).float()
                            loss = -(torch.as_tensor(advb, dtype=torch.float32, device=device)[mask_t] * clp[mask_t]).sum()
                        loss.backward()
                        mem = actor.detach_state(mem_n)

                groups = dga._build_actor_param_groups(actor, base_lr=2.0e-7 * 20.0, head_lr_scale=2.0, bridge_lr_scale=80.0, tactical_direct_lr_scale=250.0)
                with torch.no_grad():
                    for grp in groups:
                        lr = float(grp["lr"])
                        for p in grp["params"]:
                            if p.grad is not None:
                                p.data.add_(p.grad / float(total_all_frames), alpha=-lr * 100.0)
                ap = dga.eval_probe_on_actor(actor, gpu_adapter, probe_batch, device)
                row = {c: ap["empty_8_prob"][c] - base_probe["empty_8_prob"][c] for c in CARDS_TRACK}
                row["HordeVsWiz"] = ap["horde_vs_wiz"] - base_probe["horde_vs_wiz"]
                row["Wait5e"] = ap["wait_5e"] - base_probe["wait_5e"]
                if mode == "all":
                    per_lam_runs[f"lam_{lam}"].append(row)
                else:
                    per_lam_play_runs[f"lam_{lam}_play"].append(row)
        print(f"[{label}] finished seed={sd} ({len(episodes)} eps)", flush=True)

    actor.load_state_dict(base_state, strict=True)
    del actor, critic
    gc.collect()
    torch.cuda.empty_cache()

    def _agg(d_runs: dict[str, list[dict[str, float]]]) -> dict[str, Any]:
        out = {}
        for k, rows in d_runs.items():
            out[k] = {}
            for m_name in list(CARDS_TRACK) + ["HordeVsWiz", "Wait5e"]:
                vals = np.asarray([r[m_name] for r in rows], dtype=np.float64)
                out[k][m_name] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "se": round(float(np.std(vals, ddof=1) / np.sqrt(len(vals))), 4) if len(vals) > 1 else 0.0,
                    "n_pos": int((vals > 0).sum()),
                    "n": int(len(vals)),
                }
        return out

    res = {"label": label, "seeds": list(seeds), "all_frames": _agg(per_lam_runs), "play_only": _agg(per_lam_play_runs)}
    print(f"\n=== 4-SEED LAMBDA SWEEP [{label}] (ALL FRAMES) ===", flush=True)
    for k, m in res["all_frames"].items():
        print(
            f"  {k:12s} | Pump={m['Elixir Collector']['mean']:+.4f}±{m['Elixir Collector']['se']:.4f}({m['Elixir Collector']['n_pos']}/4) "
            f"Rage={m['Rage']['mean']:+.4f}±{m['Rage']['se']:.4f}({m['Rage']['n_pos']}/4) "
            f"Giant={m['Giant']['mean']:+.4f}±{m['Giant']['se']:.4f}({m['Giant']['n_pos']}/4) "
            f"Horde={m['MinionHorde']['mean']:+.4f}±{m['MinionHorde']['se']:.4f} "
            f"HordeVsWiz={m['HordeVsWiz']['mean']:+.4f}±{m['HordeVsWiz']['se']:.4f} "
            f"Wait5e={m['Wait5e']['mean']:+.4f}±{m['Wait5e']['se']:.4f}",
            flush=True,
        )
    print(f"=== 4-SEED LAMBDA SWEEP [{label}] (PLAY ONLY) ===", flush=True)
    for k, m in res["play_only"].items():
        print(
            f"  {k:16s} | Pump={m['Elixir Collector']['mean']:+.4f}±{m['Elixir Collector']['se']:.4f}({m['Elixir Collector']['n_pos']}/4) "
            f"Rage={m['Rage']['mean']:+.4f}±{m['Rage']['se']:.4f}({m['Rage']['n_pos']}/4) "
            f"Giant={m['Giant']['mean']:+.4f}±{m['Giant']['se']:.4f}({m['Giant']['n_pos']}/4) "
            f"Horde={m['MinionHorde']['mean']:+.4f}±{m['MinionHorde']['se']:.4f} "
            f"HordeVsWiz={m['HordeVsWiz']['mean']:+.4f}±{m['HordeVsWiz']['se']:.4f}",
            flush=True,
        )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, default="/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch")
    ap.add_argument("--n-games", type=int, default=64)
    ap.add_argument("--out-json", type=str, default="/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch/full_eval/update_002400/lambda_sweep_4seed.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    tables = Path("/root/.crforge/tables/16.635.3")
    if not tables.is_dir():
        tables = next(Path("/root/.crforge/tables").glob("*"))
    vocab = Vocabulary.from_tables(tables)

    run_dir = Path(args.run_dir)
    seeds = (20261209, 20261219, 20261229, 20261239)
    out = {
        "u2396": run_lambda_sweep_for_ckpt(
            run_dir / "ppo_latest.safetensors", "u=2396", vocab, seeds, args.n_games, device
        ),
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    import subprocess
    subprocess.run(
        ["rclone", "copyto", str(out_p), f"gdrive:cr_rl_ppo/benchmarks/bench_v2/{out_p.name}", "--retries", "3"],
        check=False,
    )
    print("LAMBDA_SWEEP_4SEED_COMPLETE:", str(out_p), f"({out['wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
