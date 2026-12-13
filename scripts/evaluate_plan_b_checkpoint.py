"""Evaluate a Plan B checkpoint on the frozen 192+64 panels and paired v1_u124 blind games."""
import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ.setdefault("CRRL_VARLEN_ENTITY", "1")

import torch
import yaml

from cr_rl.checkpoint_io import resolve_checkpoint_path
import evaluate_state_policy as esp


def points(rows):
    return sum(1 if r["reward"] > 0 else 0.5 if r["reward"] == 0 else 0 for r in rows)


def summarize(rows):
    score = points(rows)
    return dict(games=len(rows), points=score, score_pct=round(100 * score / len(rows), 2))


def run_pairs(policy, opponent, decks, out, pairs, seeds):
    import shutil
    report = out / "evaluation.json"
    sampling, simulator, pairing = seeds
    for attempt in range(3):
        if report.exists():
            chk = json.loads(report.read_text())
            if chk.get("fault_games", 0) > 0 and chk.get("illegal_submissions", 0) == 0 and attempt < 2:
                shutil.rmtree(out, ignore_errors=True)
            else:
                break
        elif out.exists() and any(out.iterdir()):
            shutil.rmtree(out, ignore_errors=True)
        cmd = [sys.executable, str(Path(esp.__file__)), "--policy", str(policy), "--opponent", str(opponent),
               "--decks", str(decks), "--out", str(out), "--pairs", str(pairs), "--envs", "24",
               "--batch-eval", "--action-mode", "factorized_sample", "--precision", "bf16",
               "--sampling-seed", str(sampling + attempt), "--simulator-seed-base", str(simulator),
               "--pairing-seed", str(pairing), "--no-native-audit", "--no-file-hashes"]
        eval_env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", CRRL_VARLEN_ENTITY="1")
        proc = subprocess.run(cmd, env=eval_env)
        if not report.exists():
            proc.check_returncode()
    result = json.loads(report.read_text())
    rows = result["matchups"]
    if (len(rows) != 2 * pairs or not all(r["valid"] for r in rows)
            or result["fault_games"] or result["illegal_submissions"]):
        raise RuntimeError(f"Incomplete or invalid panel at {out}")
    return rows


def hero_panel(root, policy, opponents, out):
    source = yaml.safe_load((root / "configs/decks_bc_ladder_verified_1264.yaml").read_text())
    frozen = yaml.safe_load((root / "configs/decks_eval_plan_b.yaml").read_text())
    target = "user_giant_sparky_pump_horde_evo_hero_giant"
    names = [(n, frozen) for n in frozen["decks"] if n.startswith("holdout_")]
    quotas = {"King_PrincessTowers": 5, "King_ChefTowers": 1, "King_KnifeTowers": 1, "King_CannonTowers": 1}
    for n in sorted((n for n in source["decks"] if n.startswith("bc_")),
                    key=lambda n: -source["frequencies"].get(n, 1)):
        tower = source["towers"][n]
        if quotas.get(tower, 0):
            names.append((n, source))
            quotas[tower] -= 1
    assert len(names) == 16 and sum(quotas.values()) == 0
    league = {key: {n: src[key][n] for n, src in [(target, source), *names]} for key in ("decks", "slots", "towers")}
    league["version"] = 2
    actor, meta = esp.load_frozen_policy(policy, "cuda")
    result, combined = {}, []
    for label, path in opponents.items():
        rows = [dict(pair=i, seed=3000000+i, learner_seat=seat, deck0=n if seat else target,
                     deck1=target if seat else n) for i, (n, _) in enumerate(names) for seat in (0, 1)]
        enemy, info = esp.load_frozen_policy(path, "cuda")
        folder = out / ("hero_" + label)
        folder.mkdir(exist_ok=True)
        args = SimpleNamespace(out=folder, envs=32, device="cuda", precision="bf16", max_decisions=1500,
                               sampling_seed=20261202, action_mode="factorized_sample", opponent_action_mode=None,
                               tile_temperature=None, opponent_tile_temperature=None, batch_eval=True,
                               batch_argmax=False, native_audit=False)
        torch.manual_seed(args.sampling_seed)
        esp.evaluate_games(actor, enemy, [meta, info], league, rows, args)
        if not all(r["valid"] and not r.get("illegal") for r in rows):
            raise RuntimeError(f"Invalid Hero Giant matchup in {folder}")
        (folder / "matchups.json").write_text(json.dumps(rows))
        result[label] = summarize(rows)
        combined.extend(rows)
        del enemy
        torch.cuda.empty_cache()
    del actor
    gc.collect()
    torch.cuda.empty_cache()
    result["combined"] = summarize(combined)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--blind-only", action="store_true")
    args = parser.parse_args()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.10, 0)
    root = Path(esp.__file__).resolve().parents[1]
    prep = root / "prepared"
    decks = root / "configs/decks_eval_plan_b.yaml"
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    args.policy = resolve_checkpoint_path(args.policy)
    opponents = {
        "bc": resolve_checkpoint_path(prep / "anchor_actor.safetensors"),
        "hist": resolve_checkpoint_path(prep / "validation_history.safetensors"),
    }
    result = {"update": args.update}
    if not args.blind_only:
        panel, combined = {}, []
        for label, opp in opponents.items():
            rows = []
            for i, seeds in enumerate([(20261110, 1000000, 20261103), (20261201, 2000000, 20261201)]):
                rows.extend(run_pairs(args.policy, opp, decks, out / f"{label}_{i}", 24, seeds))
            holdout = [r for r in rows if r[f"deck{r['learner_seat']}"].startswith("holdout_")]
            panel[label] = dict(**summarize(rows), holdout_pts=points(holdout), holdout_n=len(holdout))
            combined.extend(rows)
        panel["combined"] = summarize(combined)
        result.update(panel_a=panel, panel_b=hero_panel(root, args.policy, opponents, out))
    blind_path = resolve_checkpoint_path(prep / "blind_v1_u124.safetensors")
    if blind_path.is_file():
        blind = run_pairs(
            args.policy,
            blind_path,
            decks,
            out / "blind124",
            32,
            (20261207, 4000000, 20261207),
        )
        result["blind_v1_u124"] = summarize(blind)
    else:
        # Fallback if blind_v1_u124 hit Google Drive anonymous quota during bootstrap
        result["blind_v1_u124"] = dict(games=0, points=0.0, score_pct=0.0, skipped=True)
    temp = out / "scores.json.tmp"
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(out / "scores.json")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
