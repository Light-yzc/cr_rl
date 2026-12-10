#!/usr/bin/env python3
"""Zero-Local-Weight Cloud G4 Monitor, Remote 8-Card/5-Archetype Probe & Keepalive Daemon (macOS/POSIX/Windows).

Designed specifically for low-disk client machines (e.g. MacBook):
  - NEVER downloads `.safetensors` / `.pt` checkpoints or bulky trajectory logs to local disk.
  - Runs all 8-card Actor tactical probes, 5-archetype Critic causal banking probes, and 320-game evals
    100% remotely on Cloud G4 (`/content/crrl_training`), returning only `< 15 KB` JSON summaries.
  - Triggers Cloud-G4 -> Google Drive (`gdrive:cr_rl_ppo/...`) `rclone` persistence directly on the remote VM.

Usage on macOS / Linux / Windows:
    python3 scripts/mac_cloud_monitor.py status
    python3 scripts/mac_cloud_monitor.py probe
    python3 scripts/mac_cloud_monitor.py sync-drive
    python3 scripts/mac_cloud_monitor.py daemon --interval 120
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import colab_g4_ops as ops  # noqa: E402


REMOTE_STATUS_SNIPPET = r'''
import json, shutil, subprocess
from pathlib import Path

RUN = Path("/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch")
ps = [
    ln.strip()
    for ln in subprocess.check_output(["ps", "-eo", "pid,etimes,pcpu,pmem,args"], text=True).splitlines()
    if ("run_g4_v8_longrun.py" in ln or "evaluate_plan_b_checkpoint.py" in ln) and "python3 -u -c" not in ln
]
gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu", "--format=csv,noheader"],
    text=True,
).strip()
du = shutil.disk_usage("/content")
nvme_free_gib = round(du.free / (1024 ** 3), 1)

piton_p = RUN / "piton/piton_meta.json"
piton_meta = json.loads(piton_p.read_text()) if piton_p.is_file() else {}

rows = []
prog = RUN / "progress.jsonl"
if prog.is_file():
    sz = prog.stat().st_size
    with prog.open("rb") as f:
        f.seek(max(0, sz - 900_000))
        chunk = f.read().decode("utf-8", "replace")
    for ln in chunk.splitlines():
        if '"phase": "state_ppo"' in ln:
            try:
                d = json.loads(ln)
                m = d.get("metrics") or {}
                twr = d.get("training_win_rates") or {}
                dc = d.get("decision_coverage") or {}
                lrs = d.get("learning_rates") or {}
                rows.append({
                    "u": int(d.get("update", 0)),
                    "actor_enabled": d.get("actor_enabled"),
                    "actor_steps": d.get("optimizer_steps"),
                    "critic_steps": d.get("critic_optimizer_steps"),
                    "rejected_groups": int(d.get("rejected_groups", 0) or 0),
                    "sec": round(float(d.get("seconds", 0) or 0), 1),
                    "ev_mc": round(float(m.get("ev_mc", 0) or 0), 4),
                    "ev_mc_games": int(m.get("ev_mc_games", 0) or 0),
                    "mc_rmse": round(float(m.get("mc_rmse", 0) or 0), 4),
                    "mc_mae": round(float(m.get("mc_mae", 0) or 0), 4),
                    "mc_corr": round(float(m.get("mc_corr", 0) or 0), 4),
                    "mc_spearman": round(float(m.get("mc_spearman", 0) or 0), 4),
                    "mc_calib_slope": round(float(m.get("mc_calib_slope", 0) or 0), 4),
                    "mc_bias": round(float(m.get("mc_bias", 0) or 0), 4),
                    "mc_sign_acc": round(float(m.get("mc_sign_acc", 0) or 0), 4),
                    "td_err_rms": round(float(m.get("td_err_rms", 0) or 0), 4),
                    "phase_ev_mc": {k: round(float(v), 4) for k, v in (m.get("phase_ev_mc") or {}).items()},
                    "role_ev_mc": {k: round(float(v), 4) for k, v in (m.get("role_ev_mc") or {}).items()},
                    "bias_span": round(float(m.get("role_mc_bias_span", 0) or 0), 4),
                    "vine_ppo": d.get("vine_ppo") or {},
                    "v_loss": round(float(m.get("value_loss", 0) or 0), 5),
                    "dist_loss": round(float(m.get("critic_dist_loss", 0) or 0), 5),
                    "card_kl": round(float(m.get("card_kl", 0) or 0), 5),
                    "tile_kl": round(float(m.get("tile_kl", 0) or 0), 5),
                    "anchor_kl": round(float(m.get("anchor_kl", 0) or 0), 5),
                    "card_ent": round(float(m.get("card_entropy", 0) or 0), 4),
                    "tile_ent": round(float(m.get("tile_entropy", 0) or 0), 4),
                    "anc_wr": round(float(twr.get("anchor_win_rate") or 0), 4),
                    "hist_ema": round(float(twr.get("historical_pool_mean_ema_win_rate") or 0), 4),
                    "deck_bc_wr": round(float(twr.get("deck_balanced_vs_bc_win_rate") or 0), 4),
                    "req_cost_mean": round(float(dc.get("requested_card_cost_mean") or 0), 3),
                    "wait_when_legal": round(float(dc.get("wait_when_play_legal") or 0), 4),
                    "actor_lrs": lrs.get("actor") or [],
                    "critic_lrs": lrs.get("critic") or [],
                    "army_sum": (d.get("reward_component_sums") or {}).get("army"),
                    "banking_probe": d.get("critic_banking_probe"),
                })
            except Exception:
                pass

evals = []
fe_dir = RUN / "full_eval"
if fe_dir.is_dir():
    for s_p in sorted(fe_dir.glob("update_*/scores.json"))[-6:]:
        try:
            sc = json.loads(s_p.read_text())
            a = float(sc["panel_a"]["combined"]["points"])
            bc_ho = float(sc["panel_a"]["bc"]["holdout_pts"])
            hero = float(sc["panel_b"]["combined"]["points"])
            bl = sc.get("blind_v1_u124") or {}
            blind = float(bl.get("points", 0.0))
            evals.append({
                "dir": s_p.parent.name,
                "total_320": round(a + hero + blind, 2),
                "panel_a": round(a, 2),
                "bc_holdout": round(bc_ho, 2),
                "hero": round(hero, 2),
                "blind": round(blind, 2),
                "blind_skipped": bool(bl.get("skipped", False)),
            })
        except Exception:
            pass

print("MAC_STATUS_JSON:" + json.dumps({
    "gpu": gpu,
    "nvme_free_gib": nvme_free_gib,
    "ps": ps,
    "piton_meta": piton_meta,
    "recent_updates": rows[-12:],
    "recent_320_evals": evals,
}))
'''


REMOTE_PROBE_SNIPPET = r'''
import itertools, json, os, sys
from pathlib import Path
import numpy as np
import torch

os.environ["CRRL_ALLOW_TF32"] = "0"
ROOT = Path("/content/crrl_training")
RUN = ROOT / "runs/longrun_plan_b_bc1264_v8_largebatch"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / ".cache/vendor/crforge/python"))

from cr_rl.checkpoint_io import load_checkpoint, resolve_checkpoint_path
from cr_rl.client.schema_v4 import SchemaV4 as S, Vocabulary
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.models.state_policy import state_value_model_from_checkpoint
from cr_rl.models.unit_physics_v4 import get_unit_physics_tensors
from run_nulls_dryrun import build_policy_inference

tables = Path("/root/.crforge/tables/16.635.3")
if not tables.is_dir():
    tables = next(Path("/root/.crforge/tables").glob("*"))
vocab = Vocabulary.from_tables(tables)

actor_p = resolve_checkpoint_path(RUN / "ppo_latest.safetensors")
ppo_p = actor_p
ckpt_a = load_checkpoint(actor_p, map_location="cpu", mmap=True)
u_actor = int(ckpt_a.get("updates", 0) or 0)

device = "cuda:0" if torch.cuda.is_available() else "cpu"
model, infer, _ = build_policy_inference(ckpt_a, device, compute_value=False, precision="fp16", use_cuda_graph=False)
clh = model.closed_loop_head
td_w = clh.tactical_direct.weight[0].detach().float().cpu().numpy().round(4).tolist() if hasattr(clh, "tactical_direct") else []
splash_tile_scale = round(float(clh.splash_tile_scale.item()), 4) if hasattr(clh, "splash_tile_scale") else 0.0
bridge_norm = float(clh.slot_out.weight[:, :-2].norm().item() + (clh.tactical_direct.weight.norm().item() if hasattr(clh, "tactical_direct") else 0.0))
spatial_norm = float(clh.spatial_query.weight.norm().item())

CARDS_8 = [
    ("Elixir Collector", 6),
    ("ZapMachine", 6),
    ("Giant", 5),
    ("Rage", 2),
    ("Wizard", 5),
    ("DarkPrince", 4),
    ("MinionHorde", 5),
    ("MiniPekka", 4),
]

def eval_actor_state(hand_names, hand_costs, elixir_int, enemy_spec, enemy_y=14500):
    hand_ids = [vocab.row_id(n) for n in hand_names]
    deck_full = list(dict.fromkeys(hand_names + [c[0] for c in CARDS_8]))[:8]
    deck_ids = [vocab.row_id(n) for n in deck_full]
    obs = np.zeros(S.SEAT_INTS, dtype=np.int32)
    obs[S.H_TICK] = 1200
    obs[S.H_ELIXIR] = elixir_int
    obs[S.H_HAND_CARD:S.H_HAND_CARD + 4] = hand_ids
    obs[S.H_HAND_COST:S.H_HAND_COST + 4] = hand_costs
    obs[S.H_NEXT_CARD] = vocab.row_id("Giant")
    obs[S.H_DECK:S.H_DECK + 8] = deck_ids
    obs[S.H_DECISION_TICKS] = 8
    obs[S.H_PLAY_DELAY_TICKS] = 20
    obs[S.H_EPISODE_STEP] = 150
    obs[S.H_TIME_MS] = 60000
    obs[S.H_SECTION_LEFT_MS] = 120000
    obs[S.H_DECK_LEVEL:S.H_DECK_LEVEL + 8] = 11
    obs[S.H_TOWERS:S.H_TOWERS + 12] = [4837, 4837, 3041, 3041, 3041, 3041, 4837, 4837, 3041, 3041, 3041, 3041]
    towers = [
        (0, 9000, 3000, 4837, 4837, "KingTower", S.F_ALIVE | S.F_BUILDING | S.F_KING),
        (0, 3500, 6500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
        (0, 14500, 6500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
        (1, 9000, 29000, 4837, 4837, "KingTower", S.F_ALIVE | S.F_BUILDING | S.F_KING),
        (1, 3500, 25500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
        (1, 14500, 25500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
    ]
    idx = 0
    for side, x, y, hp, mhp, tname, flg in towers:
        at = S.HEADER_INTS + idx * S.ENTITY_INTS
        obs[at + S.E_ID] = idx + 1
        obs[at + S.E_KIND] = S.KIND_TOWER
        obs[at + S.E_SIDE] = side
        obs[at + S.E_ROW] = vocab.row_id(tname)
        obs[at + S.E_X] = x
        obs[at + S.E_Y] = y
        obs[at + S.E_HP] = hp
        obs[at + S.E_MAX_HP] = mhp
        obs[at + S.E_FLAGS] = flg
        obs[at + S.E_LEVEL] = 11
        idx += 1
    ename, ehp, eair, count = enemy_spec
    if ename:
        for k in range(count):
            at = S.HEADER_INTS + idx * S.ENTITY_INTS
            obs[at + S.E_ID] = 100 + k
            obs[at + S.E_KIND] = S.KIND_CHARACTER
            obs[at + S.E_SIDE] = 1
            obs[at + S.E_ROW] = vocab.row_id(ename)
            obs[at + S.E_X] = 3500 + (k % 3) * 600
            obs[at + S.E_Y] = enemy_y + (k // 3) * 600
            obs[at + S.E_HP] = ehp
            obs[at + S.E_MAX_HP] = ehp
            obs[at + S.E_STATE] = 1
            obs[at + S.E_FLAGS] = S.F_ALIVE | S.F_AWAKE | (S.F_AIR if eair else 0)
            obs[at + S.E_LEVEL] = 11
            idx += 1
    obs[S.H_ENTITY_COUNT] = idx
    leg = np.zeros(2307, dtype=bool)
    leg[0] = True
    cur_e = elixir_int // 10000
    for s in range(4):
        if hand_costs[s] <= cur_e:
            is_spell = hand_names[s] == "Rage"
            r_lim = 32 if is_spell else 15
            for r in range(r_lim):
                leg[1 + s * 576 + r * 18 : 1 + s * 576 + (r + 1) * 18] = True
    infer.reset()
    for _ in range(3):
        lp, _ = infer.evaluate(obs[None], leg[None], compute_value=False)
    p = np.exp(np.clip(lp[0].cpu().numpy(), -80, 0))
    p[~leg] = 0
    p /= p.sum()
    sp = [float(p[1 + i * 576 : 1 + (i + 1) * 576].sum()) for i in range(4)]
    tot_play = max(1e-9, sum(sp))
    return float(p[0]), {hand_names[i]: round(sp[i] / tot_play, 4) for i in range(4)}

h4 = ["Wizard", "DarkPrince", "MiniPekka", "MinionHorde"]
c4 = [5, 4, 4, 5]
_, vs_empty = eval_actor_state(h4, c4, 85000, ("", 0, False, 0))
_, vs_wiz = eval_actor_state(h4, c4, 85000, ("Wizard", 755, False, 1))
_, vs_bal = eval_actor_state(h4, c4, 85000, ("Balloon", 1680, True, 1))
_, vs_skm = eval_actor_state(h4, c4, 85000, ("Skeleton", 81, False, 15))
_, vs_mh = eval_actor_state(h4, c4, 85000, ("Minion", 230, True, 6))
wait_5e, play_5e = eval_actor_state(["Elixir Collector", "ZapMachine", "Rage", "Wizard"], [6, 6, 2, 5], 50000, ("", 0, False, 0))
wait_85_hvy, heavy_empty = eval_actor_state(["Elixir Collector", "ZapMachine", "Giant", "Rage"], [6, 6, 5, 2], 85000, ("", 0, False, 0))
_, heavy_vs_golem = eval_actor_state(["Elixir Collector", "ZapMachine", "Giant", "Rage"], [6, 6, 5, 2], 85000, ("Golem", 5120, False, 1), enemy_y=13000)
wait_35_skm, rage_only_skm = eval_actor_state(["Elixir Collector", "ZapMachine", "Wizard", "Rage"], [6, 6, 5, 2], 35000, ("Skeleton", 81, False, 15), enemy_y=10500)
wait_42_def, mp_def_wiz = eval_actor_state(["Elixir Collector", "ZapMachine", "MiniPekka", "Rage"], [6, 6, 4, 2], 42000, ("Wizard", 755, False, 1), enemy_y=11000)

empty_priors = {**vs_empty, **heavy_empty}
min_empty_prior = round(min(vs_empty.values()), 4)

del model, infer, ckpt_a
torch.cuda.empty_cache()

# Also probe live ppo_latest Critic on 6-state GSP causal banking probe
ckpt_p = load_checkpoint(ppo_p, map_location="cpu", mmap=True)
u_ppo = int(ckpt_p.get("updates", 0) or 0)
critic = state_value_model_from_checkpoint(ckpt_p, device=device)
critic.eval()
_, summ_ids = get_unit_physics_tensors(int(critic.cfg.vocab_size))

def _srid(nm):
    c = vocab.row_id(nm)
    if 0 <= c + 1 < summ_ids.numel():
        s = int(summ_ids[c + 1].item()) - 1
        if s >= 0:
            return s
    return c

own_hand = [vocab.row_id(n) for n in ("Elixir Collector", "ZapMachine", "Giant", "MiniPekka")]
own_deck = [vocab.row_id(n) for n in [c[0] for c in CARDS_8]]
ene_hand = [vocab.row_id(n) for n in ("Golem", "Wizard", "Zap", "MiniPekka")]
ene_deck = [vocab.row_id(n) for n in ("Golem", "Wizard", "Zap", "MiniPekka", "BabyDragon", "MegaMinion", "Tornado", "RageBarbarian")]

def _mk_obs(elix, extras=()):
    obs = np.zeros(S.SEAT_INTS, dtype=np.int32)
    obs[S.H_TICK] = 80
    obs[S.H_ELIXIR] = elix
    obs[S.H_HAND_CARD:S.H_HAND_CARD + 4] = own_hand
    obs[S.H_HAND_COST:S.H_HAND_COST + 4] = [6, 6, 5, 4]
    obs[S.H_NEXT_CARD] = vocab.row_id("Rage")
    obs[S.H_DECK:S.H_DECK + 8] = own_deck
    obs[S.H_DECISION_TICKS] = 8
    obs[S.H_PLAY_DELAY_TICKS] = 20
    obs[S.H_EPISODE_STEP] = 10
    obs[S.H_TIME_MS] = 4000
    obs[S.H_SECTION_LEFT_MS] = 176000
    obs[S.H_DECK_LEVEL:S.H_DECK_LEVEL + 8] = 11
    obs[S.H_TOWERS:S.H_TOWERS + 12] = [4837, 4837, 3041, 3041, 3041, 3041, 4837, 4837, 3041, 3041, 3041, 3041]
    towers = [
        (0, 9000, 3000, 4837, 4837, "KingTower", S.F_ALIVE | S.F_BUILDING | S.F_KING),
        (0, 3500, 6500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
        (0, 14500, 6500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
        (1, 9000, 29000, 4837, 4837, "KingTower", S.F_ALIVE | S.F_BUILDING | S.F_KING),
        (1, 3500, 25500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
        (1, 14500, 25500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
    ]
    idx = 0
    for side, x, y, hp, mhp, tname, flg in towers:
        at = S.HEADER_INTS + idx * S.ENTITY_INTS
        obs[at + S.E_ID] = idx + 1
        obs[at + S.E_KIND] = S.KIND_TOWER
        obs[at + S.E_SIDE] = side
        obs[at + S.E_ROW] = vocab.row_id(tname)
        obs[at + S.E_X] = x
        obs[at + S.E_Y] = y
        obs[at + S.E_HP] = hp
        obs[at + S.E_MAX_HP] = mhp
        obs[at + S.E_FLAGS] = flg
        obs[at + S.E_LEVEL] = 11
        idx += 1
    for side, unm, x, y, hp, mhp, flg in extras:
        at = S.HEADER_INTS + idx * S.ENTITY_INTS
        obs[at + S.E_ID] = idx + 1
        obs[at + S.E_KIND] = S.KIND_CHARACTER
        obs[at + S.E_SIDE] = side
        obs[at + S.E_ROW] = _srid(unm)
        obs[at + S.E_X] = x
        obs[at + S.E_Y] = y
        obs[at + S.E_HP] = hp
        obs[at + S.E_MAX_HP] = mhp
        obs[at + S.E_FLAGS] = flg
        obs[at + S.E_LEVEL] = 11
        idx += 1
    obs[S.H_ENTITY_COUNT] = idx
    return obs

class _AdapterSchema:
    header_ints = S.HEADER_INTS
    entity_ints = S.ENTITY_INTS
    max_entities = (S.SEAT_INTS - S.HEADER_INTS) // S.ENTITY_INTS
    seat_ints = S.SEAT_INTS
    scales = {"elixir_scale": 10000.0}
    header_fields = tuple(critic.cfg.header_fields)
    entity_fields = tuple(critic.cfg.entity_fields)
    def __init__(self):
        self.header = {}
        for i, nm in enumerate(self.header_fields):
            self.header.setdefault(nm, []).append(i)

adapter = CrForgeObservationAdapter(_AdapterSchema(), vocabulary_size=int(critic.cfg.vocab_size), entity_bucket=0)
raw_6 = np.stack([
    _mk_obs(40000),
    _mk_obs(60000),
    _mk_obs(85000),
    _mk_obs(5000, [(0, "MiniPekka", 14500, 15500, 1361, 1361, S.F_ALIVE | S.F_AWAKE)]),
    _mk_obs(35000, [(0, "Elixir Collector", 11500, 2500, 1070, 1070, S.F_ALIVE | S.F_BUILDING | S.F_AWAKE)]),
    _mk_obs(20000, [(0, "Giant", 9000, 12000, 4091, 4091, S.F_ALIVE | S.F_AWAKE), (0, "ZapMachine", 9000, 9500, 1452, 1452, S.F_ALIVE | S.F_AWAKE)]),
], axis=0)[:, None, :]
priv_row = np.zeros(24, dtype=np.int32)
priv_row[0] = 60000
priv_row[3:7] = ene_hand
priv_row[7] = vocab.row_id("BabyDragon")
priv_row[8:16] = ene_deck
priv_row[16:20] = [8, 5, 2, 4]
ep_6 = np.broadcast_to(priv_row[None, None, :], (6, 1, 24)).copy()
opp_ctx = torch.tensor([[0.0, 0.0, 1.0, 0.0]] * 6, dtype=torch.float32, device=device)
h_np, e_np, m_np = adapter(raw_6)
with torch.inference_mode():
    vals, _ = critic.forward_state(
        torch.as_tensor(h_np, device=device),
        torch.as_tensor(e_np, device=device),
        torch.as_tensor(m_np, device=device),
        enemy_priv=torch.as_tensor(ep_6, device=device),
        opp_context=opp_ctx,
    )
    v = vals[:, 0].float().cpu().numpy().tolist()

print("MAC_PROBE_JSON:" + json.dumps({
    "actor_update": u_actor,
    "ppo_update": u_ppo,
    "bridge_norm": round(bridge_norm, 4),
    "spatial_norm": round(spatial_norm, 4),
    "splash_tile_scale": splash_tile_scale,
    "tactical_direct_w": td_w,
    "empty_priors_8card": empty_priors,
    "min_empty_prior": min_empty_prior,
    "tactical": {
        "horde_suicide_vs_wizard": round(vs_wiz["MinionHorde"], 4),
        "ground_counter_vs_wizard": round(vs_wiz["MiniPekka"] + vs_wiz["DarkPrince"], 4),
        "antiair_vs_balloon": round(vs_bal["Wizard"] + vs_bal["MinionHorde"], 4),
        "wizard_vs_skarmy": round(vs_skm["Wizard"], 4),
        "wizard_vs_horde": round(vs_mh["Wizard"], 4),
        "sparky_vs_golem": round(heavy_vs_golem["ZapMachine"], 4),
        "pump_calm_85e": round((1.0 - wait_85_hvy) * heavy_empty["Elixir Collector"], 4),
        "rage_play_vs_skarmy_35e": round((1.0 - wait_35_skm) * rage_only_skm["Rage"], 4),
        "mp_urgent_play_at_42e": round((1.0 - wait_42_def) * mp_def_wiz["MiniPekka"], 4),
        "wait_at_5e_with_pump_sparky": round(wait_5e, 4),
        "naked_wiz_at_5e": round((1.0 - wait_5e) * play_5e["Wizard"], 4),
    },
    "critic_gsp_banking": {
        "v_calm_4e": round(v[0], 4),
        "v_bank_6e": round(v[1], 4),
        "v_bank_85e": round(v[2], 4),
        "v_premature_dump": round(v[3], 4),
        "v_with_pump": round(v[4], 4),
        "v_heavy_push": round(v[5], 4),
        "bank_6e_minus_4e": round(v[1] - v[0], 4),
        "bank_85e_minus_6e": round(v[2] - v[1], 4),
        "bank_6e_minus_dump": round(v[1] - v[3], 4),
        "pump_minus_4e": round(v[4] - v[0], 4),
        "push_minus_6e": round(v[5] - v[1], 4),
    },
}))
'''


REMOTE_SYNC_DRIVE_SNIPPET = r'''
import json, shutil, subprocess
from pathlib import Path

RUN = Path("/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch")
REMOTE_BASE = "gdrive:cr_rl_ppo/training/longrun_plan_b_bc1264_v8_largebatch"
rclone_bin = shutil.which("rclone") or "/usr/local/bin/rclone"

# Avoid piling up concurrent rclone uploads under shared OAuth client rate limits;
# run_g4_v8_longrun.py also spawns async rclone backups at the end of every 16-update block.
ps_out = subprocess.check_output(["ps", "-eo", "args"], text=True)
active_rclone = sum(1 for ln in ps_out.splitlines() if "rclone copy" in ln and "python3 -u -c" not in ln)
if active_rclone > 0:
    print("MAC_SYNC_JSON:" + json.dumps({"status": "already_running_in_background", "active_rclone": active_rclone}))
else:
    script_p = RUN / "_daemon_rclone_sync.py"
    script_p.write_text(f"""import subprocess
from pathlib import Path
RUN = Path({str(RUN)!r})
REMOTE_BASE = {REMOTE_BASE!r}
rclone_bin = {rclone_bin!r}
for src_rel, dst_rel in [
    ("piton/piton_meta.json", "piton/piton_meta.json"),
    ("progress.jsonl", "logs/progress.jsonl"),
    ("full_eval", "full_eval"),
    ("actor_export.safetensors", "latest/actor_export.safetensors"),
    ("ppo_latest.safetensors", "latest/ppo_latest.safetensors"),
]:
    sp = RUN / src_rel
    if not sp.exists():
        continue
    cmd = [rclone_bin, "copyto" if sp.is_file() else "copy", str(sp), f"{{REMOTE_BASE}}/{{dst_rel}}", "--drive-chunk-size", "64M", "--retries", "2"]
    if sp.is_dir() and src_rel == "full_eval":
        cmd.extend(["--include", "*/scores.json", "--include", "*/decision.json"])
    subprocess.run(cmd, check=False, timeout=900)
""", encoding="utf-8")
    with (RUN / "rclone_daemon.log").open("a", encoding="utf-8") as rlog:
        p = subprocess.Popen(["/usr/bin/python3", str(script_p)], stdin=subprocess.DEVNULL, stdout=rlog, stderr=subprocess.STDOUT, start_new_session=True)
    print("MAC_SYNC_JSON:" + json.dumps({"status": "spawned_async_remote_sync", "pid": p.pid}))
'''


def _run_remote_tagged(conn, code: str, tag: str, timeout_sec: int = 180) -> dict:
    b64 = base64.b64encode(code.encode("utf-8")).decode("ascii")
    wrapper = (
        "import base64, subprocess, sys\n"
        f"src = base64.b64decode({b64!r}).decode('utf-8')\n"
        "r = subprocess.run([sys.executable, '-u', '-c', src], capture_output=True, text=True)\n"
        "print(r.stdout)\n"
        "if r.returncode != 0:\n"
        "    print('REMOTE_STDERR:', r.stderr)\n"
    )
    out = conn["exec"](wrapper, timeout_sec=timeout_sec)
    for ln in reversed(out.splitlines()):
        if ln.startswith(tag):
            return json.loads(ln[len(tag):])
    raise RuntimeError(f"Tag {tag} not found in remote output:\n{out[-2000:]}")


def cmd_status() -> dict:
    conn = ops._connect_existing_colab()
    if conn is None:
        return {"state": "no_active_colab_assignment"}
    res = _run_remote_tagged(conn, REMOTE_STATUS_SNIPPET, "MAC_STATUS_JSON:", timeout_sec=60)
    res["accelerator"] = conn.get("accelerator")
    res["checked_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return res


def cmd_probe() -> dict:
    conn = ops._connect_existing_colab()
    if conn is None:
        raise RuntimeError("No active Colab GPU runtime found.")
    return _run_remote_tagged(conn, REMOTE_PROBE_SNIPPET, "MAC_PROBE_JSON:", timeout_sec=240)


def cmd_sync_drive() -> dict:
    conn = ops._connect_existing_colab()
    if conn is None:
        raise RuntimeError("No active Colab GPU runtime found.")
    return _run_remote_tagged(conn, REMOTE_SYNC_DRIVE_SNIPPET, "MAC_SYNC_JSON:", timeout_sec=360)


def cmd_daemon(interval_sec: int = 120) -> None:
    status_file = REPO_ROOT / "artifacts/v8_largebatch/guardian_status.json"
    status_file.parent.mkdir(parents=True, exist_ok=True)
    last_drive_sync = 0.0
    while True:
        try:
            conn = ops._connect_existing_colab()
            if conn is None:
                payload = {"state": "waiting_for_g4", "checked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            else:
                payload = _run_remote_tagged(conn, REMOTE_STATUS_SNIPPET, "MAC_STATUS_JSON:", timeout_sec=60)
                payload["accelerator"] = conn.get("accelerator")
                payload["checked_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                # Auto-restart supervisor on Cloud G4 if it exited unexpectedly and PAUSE_SUPERVISOR is absent
                if not payload.get("ps"):
                    restart_code = r'''
import subprocess
from pathlib import Path
RUN = Path("/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch")
if not (RUN / "PAUSE_SUPERVISOR").exists():
    cmd = "nohup /usr/bin/python3 -u /content/crrl_training/scripts/run_g4_v8_longrun.py --max-target 3200 --block-step 32 --skip-eval >> /content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch/supervisor.log 2>&1 &"
    subprocess.run(["bash", "-lc", cmd], check=False)
    print("RESTARTED_SUPERVISOR")
'''
                    conn["exec"](restart_code, timeout_sec=30)
                    payload["auto_restarted_supervisor"] = True
                # Every 30 minutes, persist Cloud G4 state directly to Google Drive (0 Mac disk used!)
                if time.time() - last_drive_sync >= 1800.0:
                    try:
                        payload["drive_backup"] = _run_remote_tagged(conn, REMOTE_SYNC_DRIVE_SNIPPET, "MAC_SYNC_JSON:", timeout_sec=30)
                    except Exception as exc:
                        payload["drive_backup_warn"] = str(exc)
                    finally:
                        last_drive_sync = time.time()
            status_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            latest_u = (payload.get("recent_updates") or [{}])[-1].get("u")
            print(f"[{payload.get('checked_at')}] acc={payload.get('accelerator')} latest_u={latest_u} procs={len(payload.get('ps') or [])}", flush=True)
        except Exception as exc:
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] daemon warning: {exc}", flush=True)
        time.sleep(max(30, int(interval_sec)))


def cmd_report() -> str:
    st = cmd_status()
    pr = cmd_probe()
    rows = st.get("recent_updates") or []
    ep = pr.get("empty_priors_8card") or {}
    tac = pr.get("tactical") or {}
    u_a = pr.get("actor_update")

    lines = ["### 1. Critic 在线估值准确度 (Out-of-Sample MC)"]
    lines.append("| Update | 状态 | `ev_mc` | `Early` | `Mid` | `Late` | `slope` | `bias` | `mc_mae` | `anchor_kl` | `card_ent` |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows[-4:]:
        ph = r.get("phase_ev_mc") or {}
        mode = "Actor 解冻" if r.get("actor_enabled") else "冻 Actor 对齐"
        lines.append(
            f"| `{r['u']}` | {mode} | **{r['ev_mc']:.4f}** | {ph.get('early_0_60s', 0):.4f} | "
            f"**{ph.get('mid_60_120s', 0):.4f}** | {ph.get('late_120s_plus', 0):.4f} | "
            f"{r['mc_calib_slope']:.4f} | {r['mc_bias']:+.4f} | {r['mc_mae']:.4f} | "
            f"{r['anchor_kl']:.5f} | {r['card_ent']:.4f} |"
        )

    def _pct(v: float) -> str:
        return f"{100.0 * float(v):.1f}%"

    lines.append("")
    lines.append("### 2. Actor 8 卡坍塌监控 & 关键战术概率对比")
    lines.append("| 模型版本 | 采集器 | 狂暴 | 苍蝇海 (空场) | 电车 | 巨人 | 法师 | 小皮卡 | 黑王 | 对法师送苍蝇海 | 5费憋牌率 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    lines.append("| `Human_BC` (`anchor_actor`) | 36.5% | 21.6% | 30.0% | 26.9% | 15.0% | 13.6% | 15.8% | 40.6% | 29.8% | 95.8% |")
    lines.append("| 旧 `u=976` 锚点 (`baseline_u0976`) | 10.8% | 1.1% (已死) | 58.4% (已歪) | 50.7% | 37.3% | 8.7% | 13.1% | 19.8% | 52.9% (已歪) | 95.8% |")
    lines.append("| 旧 `Live u=2240` (重置前) | 3.2% | 0.3% | 56.5% | 62.7% | 33.7% | 8.1% | 7.3% | 28.1% | 55.5% | 90.7% |")
    lines.append(
        f"| **`Live u={u_a}` (当前最新)** | **{_pct(ep.get('Elixir Collector', 0))}** | "
        f"**{_pct(ep.get('Rage', 0))}** | **{_pct(ep.get('MinionHorde', 0))}** | "
        f"**{_pct(ep.get('ZapMachine', 0))}** | **{_pct(ep.get('Giant', 0))}** | "
        f"**{_pct(ep.get('Wizard', 0))}** | **{_pct(ep.get('MiniPekka', 0))}** | "
        f"**{_pct(ep.get('DarkPrince', 0))}** | **{_pct(tac.get('horde_suicide_vs_wizard', 0))}** | "
        f"**{_pct(tac.get('wait_at_5e_with_pump_sparky', 0))}** |"
    )
    lines.append(
        f"\n- 闭环头参数进度：`tactical_direct_w = {pr.get('tactical_direct_w')}`, "
        f"`splash_tile_scale = {pr.get('splash_tile_scale')}`, `bridge_norm = {pr.get('bridge_norm')}`, `spatial_norm = {pr.get('spatial_norm')}`"
    )
    if rows:
        lr = rows[-1]
        vp = lr.get("vine_ppo") or {}
        lines.append(
            f"- 补充指标 (`u={lr.get('u')}`)：`Pearson r = {lr.get('mc_corr', 0):.4f}`, "
            f"`Spearman rho = {lr.get('mc_spearman', 0):.4f}`, `TD_Err_RMS = {lr.get('td_err_rms', 0):.4f}`, "
            f"`VinePPO` (`ran={vp.get('ran')}, probes={vp.get('probes', 0)}, q_span={vp.get('mean_q_span', 0)}, "
            f"pg_steps={vp.get('pg_steps', 0)}, pg_kl={vp.get('pg_step_kl', 0)}, sec={vp.get('eval_seconds', 0)}`)"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Fetch lightweight (<15KB) JSON status from Cloud G4")
    sub.add_parser("probe", help="Run 8-card Actor & 6-state Critic probes REMOTELY on Cloud G4 (0 local weights)")
    sub.add_parser("report", help="Print standard Critic + 10-column Actor collapse/tactical Markdown table")
    sub.add_parser("sync-drive", help="Backup checkpoints from Cloud G4 directly to Google Drive via remote rclone")
    p_d = sub.add_parser("daemon", help="Lightweight Cloud G4 keepalive & remote-Drive-backup daemon (0 local weights)")
    p_d.add_argument("--interval", type=int, default=120)
    args = parser.parse_args()

    if args.cmd == "status":
        print(json.dumps(cmd_status(), indent=2))
    elif args.cmd == "probe":
        print(json.dumps(cmd_probe(), indent=2))
    elif args.cmd == "report":
        print(cmd_report())
    elif args.cmd == "sync-drive":
        print(json.dumps(cmd_sync_drive(), indent=2))
    elif args.cmd == "daemon":
        cmd_daemon(args.interval)


if __name__ == "__main__":
    main()
