"""Cross-machine Colab G4 / A100 / L4 operations CLI for Specialist v3 PPO + Heavy-MCTS.

Provides token-refreshed attachment to an existing Google Colab GPU instance (never
creating a new instance unprompted unless run inside Colab via `restore-ssd`),
15-minute keepalive & convergence monitoring, graceful start/stop/restart, SSD
restoration from Google Drive, and 16-stream parallel SHA256-verified Actor downloads.

Usage (run with `google-colab-cli`'s Python environment or any env with `colab-cli`):
    python scripts/colab_g4_ops.py status
    python scripts/colab_g4_ops.py watch --interval 900
    python scripts/colab_g4_ops.py download-actors --out artifacts/g4_heavy_mcts
    python scripts/colab_g4_ops.py start
    python scripts/colab_g4_ops.py stop
    python scripts/colab_g4_ops.py restart
    python scripts/colab_g4_ops.py exec path/to/remote_snippet.py --timeout 90
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zlib


DEFAULT_RUN_NAME = "longrun_plan_b_sym32_v1"
HIST_SEARCH_RUN = "longrun_plan_b_bc1264_v3d_hist_search"
SEED_SOURCE_RUN_NAME = "longrun_sparky_u1740_deepmcts"
COLAB_RPC_LOCK_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "v8_largebatch" / ".colab_rpc.lock"
RPC_NOTEBOOK_NAME = "g4_work.ipynb"

OVERLAY_SYNC_RELPATHS: tuple[str, ...] = (
    "src/cr_rl/checkpoint_io.py",
    "src/cr_rl/client/action_selection.py",
    "src/cr_rl/client/adb_actions.py",
    "src/cr_rl/client/live_control.py",
    "src/cr_rl/client/schema_adapter.py",
    "src/cr_rl/envs/crforge.py",
    "src/cr_rl/models/kda_triton.py",
    "src/cr_rl/models/gqa_triton.py",
    "src/cr_rl/models/entity_triton.py",
    "src/cr_rl/models/rollout_turbo.py",
    "src/cr_rl/models/policy.py",
    "src/cr_rl/models/rollout_frame_graph.py",
    "src/cr_rl/models/unit_physics_v4.py",
    "src/cr_rl/models/closed_loop_head.py",
    "src/cr_rl/models/critic_value_head.py",
    "src/cr_rl/models/critic_multitask.py",
    "src/cr_rl/models/state_policy.py",
    "src/cr_rl/training/multitask_targets.py",
    "src/cr_rl/eval/critic_benchmark_metrics.py",
    "docs/TRAINING_LESSONS_AND_REDLINES_20261207.md",
    "docs/MAC_MIGRATION_HANDOFF_20261208.md",
    "scripts/mac_cloud_monitor.py",
    "src/cr_rl/models/state_temporal.py",
    "src/cr_rl/models/learned_placement.py",
    "src/cr_rl/opponents/bootstrap.py",
    "src/cr_rl/opponents/league.py",
    "src/cr_rl/training/ppo.py",
    "src/cr_rl/training/advantages.py",
    "src/cr_rl/training/adaptive_kl.py",
    "scripts/run_g4_v8_longrun.py",
    "src/cr_rl/training/async_checkpoint.py",
    "src/cr_rl/training/async_publication.py",
    "src/cr_rl/training/fast_publication.py",
    "src/cr_rl/training/host_memory.py",
    "src/cr_rl/training/persistence.py",
    "src/cr_rl/training/deck_augmentation.py",
    "src/cr_rl/training/expert_bc.py",
    "src/cr_rl/training/expert_bc_plan_b.py",
    "src/cr_rl/training/test_time_search.py",
    "src/cr_rl/training/lookahead_distiller.py",
    "src/cr_rl/training/colab_pipeline.py",
    "src/cr_rl/training/state_selfplay.py",
    "src/cr_rl/training/state_ppo.py",
    "src/cr_rl/training/replay_starts.py",
    "src/cr_rl/training/army_elixir.py",
    "src/cr_rl/training/rewards.py",
    "scripts/train_selfplay.py",
    "scripts/build_live_replay_starts.py",
    "scripts/evaluate_state_policy.py",
    "scripts/evaluate_plan_b_checkpoint.py",
    "configs/decks_curated_100.yaml",
    "scripts/run_g4_v4_warp_generalist.py",
    "scripts/run_g4_v4b_warp_high_ev.py",
    "scripts/run_g4_v5_iterated_warp.py",
    "scripts/run_g4_v6_mmd_ema.py",
    "scripts/run_g4_v7_fp32id_mmd_ema.py",
    "scripts/run_nulls_policy.py",
    "scripts/cr_train_pipeline.py",
    "configs/army_elixir_conserved.yaml",
    "configs/army_elixir_balanced_1264.yaml",
    "configs/decks_augmented.yaml",
    "configs/decks_expansion_full_meta.yaml",
    "configs/decks_eval_focal.yaml",
    "configs/decks_plan_b_symmetric_32.yaml",
    "configs/decks_bc_ladder_verified_1264.yaml",
    "configs/decks_eval_plan_b.yaml",
    "configs/decks_eval_plan_b_hero_giant.yaml",
)


PRIMARY_COLAB_ENDPOINT = "gpu-g4-s-use5a0-xea8ygfvx7wh"


def _connect_existing_colab(endpoint: str | None = None, session_name: str | None = None):
    """Attach to an existing Colab runtime without allocating a new VM (multi-instance safe)."""
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    from colab_cli.common import state
    from colab_cli.runtime import ColabRuntime
    from colab_cli.state import SessionState

    retry_adapter = HTTPAdapter(
        max_retries=Retry(total=5, backoff_factor=1.2, status_forcelist=[500, 502, 503, 504]),
        pool_connections=32,
        pool_maxsize=32,
    )
    http = requests.Session()
    http.mount("https://", retry_adapter)
    state.client.session.mount("https://", retry_adapter)

    def _ssl_retry(fn, attempts: int = 6):
        for i in range(attempts):
            try:
                return fn()
            except (
                requests.exceptions.SSLError,
                requests.exceptions.ConnectionError,
                requests.exceptions.ReadTimeout,
            ):
                if i == attempts - 1:
                    raise
                time.sleep(1.5 * (i + 1))

    assignments = _ssl_retry(lambda: state.client.list_assignments())
    if not assignments:
        return None

    target_ep = endpoint or os.environ.get("CRRL_COLAB_ENDPOINT") or PRIMARY_COLAB_ENDPOINT
    exact = [a for a in assignments if getattr(a, "endpoint", None) == target_ep]
    if exact:
        chosen = exact[0]
    elif endpoint is not None:
        return None
    else:
        rank = {"G4": 0, "A100": 1, "L4": 2, "T4": 3}
        chosen = sorted(
            assignments,
            key=lambda x: rank.get(getattr(x.accelerator, "value", str(x.accelerator)), 9),
        )[0]
    acc_val = getattr(chosen.accelerator, "value", str(chosen.accelerator))
    rpi = chosen.runtime_proxy_info
    if session_name:
        sname = session_name
    elif getattr(chosen, "endpoint", None) == PRIMARY_COLAB_ENDPOINT:
        sname = f"cr-{acc_val.lower()}"
    else:
        ep_tail = str(getattr(chosen, "endpoint", "aux"))[-6:]
        sname = f"cr-{acc_val.lower()}-{ep_tail}"
    base_url = rpi.url.rstrip("/")
    headers = {"X-Colab-Runtime-Proxy-Token": rpi.token, "X-Colab-Client-Agent": "vscode"}
    params = {"authuser": "0", "colab-runtime-proxy-token": rpi.token}

    import filelock

    lock_file = (
        COLAB_RPC_LOCK_PATH
        if getattr(chosen, "endpoint", None) == PRIMARY_COLAB_ENDPOINT
        else COLAB_RPC_LOCK_PATH.with_name(f".colab_rpc_{sname}.lock")
    )
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    rpc_lock = filelock.FileLock(str(lock_file), timeout=120)

    def _ensure_dedicated_rpc_kernel(force_new: bool = False) -> str:
        sessions = _ssl_retry(
            lambda: http.get(base_url + "/api/sessions", headers=headers, params=params, timeout=20).json()
        )
        if not force_new:
            rpc_kids = [
                (x.get("kernel") or {}).get("id")
                for x in sessions
                if (x.get("name") == RPC_NOTEBOOK_NAME or x.get("path") == RPC_NOTEBOOK_NAME)
                and (x.get("kernel") or {}).get("id")
                and (x.get("kernel") or {}).get("execution_state") not in ("dead", "restarting")
            ]
            if rpc_kids:
                return rpc_kids[-1]
        else:
            for x in sessions:
                if x.get("name") == RPC_NOTEBOOK_NAME and x.get("id"):
                    try:
                        http.delete(base_url + f"/api/sessions/{x['id']}", headers=headers, params=params, timeout=10)
                    except Exception:
                        pass
        created = _ssl_retry(
            lambda: http.post(
                base_url + "/api/sessions",
                headers=headers,
                params=params,
                json={
                    "path": RPC_NOTEBOOK_NAME,
                    "type": "notebook",
                    "name": RPC_NOTEBOOK_NAME,
                    "kernel": {"name": "python3"},
                },
                timeout=25,
            ).json()
        )
        return created["kernel"]["id"]

    with rpc_lock:
        kid = _ensure_dedicated_rpc_kernel(force_new=False)
        sess = SessionState(
            name=sname,
            token=rpi.token,
            url=rpi.url,
            endpoint=chosen.endpoint,
            token_expires_at=rpi.expires_at(),
            variant="GPU",
            accelerator=acc_val,
            machine_shape=chosen.machine_shape.name,
            kernel_id=kid,
        )
        state.store.add(sess)

    def _exec(code: str, timeout_sec: int = 60) -> str:
        for attempt in range(1, 5):
            try:
                with rpc_lock:
                    rt = ColabRuntime(
                        sess.url,
                        sess.token,
                        session_name=sess.name,
                        history=state.history,
                        kernel_id=sess.kernel_id,
                    )
                    try:
                        res = rt.execute_code(code, allow_stdin=False, timeout=timeout_sec)
                    finally:
                        rt.stop(shutdown_kernel=False)
                if hasattr(res, "stdout"):
                    out = res.stdout or ""
                    err = getattr(res, "stderr", "") or ""
                    return out + (f"\nSTDERR: {err}" if err else "")
                if isinstance(res, list):
                    parts = []
                    for item in res:
                        if isinstance(item, dict):
                            txt = (
                                item.get("text")
                                or item.get("data", {}).get("text/plain")
                                or item.get("traceback")
                                or ""
                            )
                            if isinstance(txt, list):
                                txt = "\n".join(txt)
                            if txt:
                                parts.append(txt)
                        else:
                            parts.append(str(item))
                    return "\n".join(parts)
                return str(res)
            except Exception:
                if attempt == 4:
                    raise
                try:
                    with rpc_lock:
                        sess.kernel_id = _ensure_dedicated_rpc_kernel(force_new=(attempt >= 2))
                        state.store.add(sess)
                except Exception:
                    pass
                time.sleep(1.5 * attempt)
        return ""

    return {
        "session": sess,
        "http": http,
        "base_url": base_url,
        "headers": headers,
        "params": params,
        "exec": _exec,
    }


def _build_status_probe(run_name: str) -> str:
    return f'''
import json, shutil, subprocess
from pathlib import Path

run_name = {run_name!r}
base = Path("/content/crrl_training/runs") / run_name
try:
    import os as _os, time as _time
    _st = _os.statvfs("/")
    _free_gib = (_st.f_bavail * _st.f_frsize) / (1024 ** 3)
    _dfs = Path("/root/.config/Google/DriveFS")
    if _free_gib < 140.0 and _dfs.exists():
        _cut = _time.time() - 90.0
        for _cc in _dfs.rglob("content_cache"):
            if _cc.is_dir():
                for _f in _cc.rglob("*"):
                    try:
                        if _f.is_file() and _f.stat().st_mtime < _cut:
                            _f.unlink()
                    except OSError:
                        pass
except Exception:
    pass
try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw", "--format=csv,noheader"],
        text=True, timeout=5
    ).strip()
except Exception as e:
    gpu = f"err: {{e}}"
print("=== GPU & HEARTBEAT ===")
print(gpu)

pids = []
for p in Path("/proc").glob("[0-9]*/cmdline"):
    try:
        cmd = p.read_bytes().decode("utf-8", "replace").replace("\\x00", " ")
        if any(
            kw in cmd
            for kw in (
                "train_selfplay",
                "cr_train_pipeline.py",
                "run_g4_",
                "evaluate_plan_b_checkpoint.py",
                "evaluate_state_policy.py",
            )
        ):
            pids.append((int(p.parent.name), cmd[:160]))
    except Exception:
        pass
print("ACTIVE_PROCS:", pids)

by_u = {{}}
for fn in ("metrics.jsonl", "progress.jsonl"):
    fp = base / fn
    if fp.exists():
        with fp.open("rb") as f:
            sz = fp.stat().st_size
            f.seek(max(0, sz - 2_500_000))
            chunk = f.read().decode("utf-8", "replace")
        for line in chunk.splitlines():
            if '"state_ppo"' in line and '"update"' in line:
                try:
                    d = json.loads(line)
                    if d.get("phase") == "state_ppo" and "update" in d:
                        by_u[int(d["update"])] = d
                except Exception:
                    pass
        if by_u:
            break

updates = sorted(by_u)
print(f"\\n=== RECENT UPDATES ({{updates[0] if updates else '-'}}..{{updates[-1] if updates else '-'}}) ===")
for u in updates[-8:]:
    d = by_u[u]
    m = d.get("metrics") or {{}}
    tw = d.get("training_win_rates") or {{}}
    ebc = d.get("expert_bc") or {{}}
    ms = d.get("macro_search") or {{}}
    ld = d.get("lookahead_distill") or {{}}
    rs = d.get("replay_starts") or {{}}
    dc = d.get("decision_coverage") or {{}}
    ms_str = f"{{ms.get('accepted')}}(adm={{ms.get('admitted_this_phase')}}/{{ms.get('buffer_size')}},{{d.get('macro_search_seconds',0):.1f}}s)" if ms.get("ran") else "-"
    ld_str = f"{{ld.get('accepted')}}(adm={{ld.get('admitted_this_phase')}}/{{ld.get('buffer_size')}},ovr={{ld.get('total_overrides')}},{{d.get('lookahead_distill_seconds',0):.1f}}s)" if ld.get("ran") else "-"
    rs_str = f"{{rs.get('episodes',0)}}(cut={{rs.get('mean_cut_step',0):.0f}},late={{(rs.get('late_cut_rate') or 0)*100:.0f}}%,live={{(rs.get('live_cut_rate') or 0)*100:.0f}}%,leg={{rs.get('prefix_legal_rate',1)*100:.0f}}%,win={{(rs.get('takeover_win_rate') or 0)*100:.0f}}%)" if rs else "-"
    cost_mean = dc.get("requested_card_cost_mean", 0.0)
    ge5 = (dc.get("at_least_five_cost_requests", 0) / max(1, dc.get("card_requests", 1))) * 100.0
    print(
        f"u={{u}}: sps={{d.get('samples_per_second',0):.1f}} (roll={{d.get('rollout_samples_per_second',0):.1f}}, ppo={{d.get('ppo_optimization_seconds',0):.1f}}s, vram={{d.get('peak_cuda_allocated_gib',0):.1f}}G) "
        f"| win={{tw.get('overall_win_rate',0)*100:.1f}}% | EV={{m.get('explained_variance',0):.3f}} "
        f"| ent={{m.get('entropy',0):.3f}}({{m.get('card_entropy',0):.2f}}/{{m.get('tile_entropy',0):.2f}}) | akl={{m.get('anchor_kl',0):.3f}} "
        f"| cost={{cost_mean:.2f}}(>=5:{{ge5:.1f}}%) | ebc={{ebc.get('accepted') if ebc.get('ran') else '-'}} | rs={{rs_str}} | ld={{ld_str}}"
    )

val_dir = base / "validation"
if val_dir.exists():
    vdirs = sorted(val_dir.glob("update_*"))[-4:]
    if vdirs:
        print("\\n=== RECENT VALIDATIONS ===")
        for vd in vdirs:
            sp = vd / "summary.json"
            if sp.exists():
                v = json.loads(sp.read_text())
                parts = []
                for side in ("bc", "history"):
                    s = dict(v.get(side) or {{}})
                    parts.append(f"{{side}}={{s.get('wins')}}/{{s.get('games')}} ({{s.get('win_rate',0)*100:.1f}}%)")
                print(vd.name + ": " + " | ".join(parts))

drv_latest = Path("/content/drive/MyDrive/cr_rl_ppo/training") / run_name / "latest.json"
try:
    if drv_latest.is_file():
        print("\\n=== DRIVE_LATEST ===")
        print(drv_latest.read_text().strip())
except OSError as e:
    print(f"\\n=== DRIVE_LATEST (OSError: {{e}}) ===")

bv_local = base / "best_validation.json"
if bv_local.is_file():
    loc_meta = json.loads(bv_local.read_text())
    try:
        bv_drive_dir = Path("/content/drive/MyDrive/cr_rl_ppo/training") / run_name / "best_validation"
        bv_drive_meta = bv_drive_dir / "best_validation.json"
        drv_u = (
            json.loads(bv_drive_meta.read_text()).get("update")
            if (bv_drive_meta.is_file() and bv_drive_meta.stat().st_size > 2)
            else None
        )
        if drv_u != loc_meta.get("update") or not (bv_drive_dir / "actor_best_val.pt").is_file():
            bv_drive_dir.mkdir(parents=True, exist_ok=True)
            for fn in ("actor_best_val.pt", "ppo_best_val.pt", "best_validation.json"):
                src = base / fn
                if src.is_file():
                    tmp = bv_drive_dir / (fn + ".partial")
                    shutil.copyfile(src, tmp)
                    tmp.replace(bv_drive_dir / fn)
    except (OSError, ValueError):
        pass
    print(f"=== BEST_VALIDATION: u={{loc_meta.get('update')}} bc={{loc_meta.get('bc_win_rate',0)*100:.1f}}% history={{loc_meta.get('history_win_rate',0)*100:.1f}}% ===")
'''


def cmd_status(args) -> int:
    conn = _connect_existing_colab()
    if conn is None:
        print("COLAB_INSTANCE_CLOSED_STOP_MONITORING", flush=True)
        return 2
    sess = conn["session"]
    print(f"[keepalive] kernel heartbeat ok on {sess.name} ({sess.endpoint})", flush=True)
    out = conn["exec"](_build_status_probe(args.run), timeout_sec=65)
    print(out, flush=True)
    return 0


def cmd_watch(args) -> int:
    interval = max(60, int(args.interval))
    print(f"Starting Colab keepalive & monitor loop every {interval}s (Ctrl+C to stop)...", flush=True)
    while True:
        rc = cmd_status(args)
        if rc == 2:
            print("Colab instance disconnected/closed; exiting monitor without allocating a new VM.", flush=True)
            return 0
        time.sleep(interval)


def cmd_exec(args) -> int:
    conn = _connect_existing_colab()
    if conn is None:
        print("NO_EXISTING_COLAB_INSTANCE", flush=True)
        return 2
    code = Path(args.script).read_text(encoding="utf-8-sig")
    print(conn["exec"](code, timeout_sec=int(args.timeout)), flush=True)
    return 0


def cmd_pipeline_ctl(args, action: str) -> int:
    conn = _connect_existing_colab()
    if conn is None:
        print("NO_EXISTING_COLAB_INSTANCE", flush=True)
        return 2
    if action == "restart":
        snippet = """
import subprocess, sys, time
from pathlib import Path
root = Path('/content/crrl_training')
subprocess.run([sys.executable, str(root / 'scripts/cr_train_pipeline.py'), 'stop'], check=False)
for _ in range(90):
    alive = [p.parent.name for p in Path('/proc').glob('[0-9]*/cmdline')
             if any(x in p.read_bytes() for x in (b'train_selfplay.py', b'cr_train_pipeline.py'))]
    if not alive:
        break
    time.sleep(2)
res = subprocess.run([sys.executable, str(root / 'scripts/cr_train_pipeline.py'), 'start'], capture_output=True, text=True, check=True)
print(res.stdout, res.stderr)
"""
    else:
        snippet = f"""
import subprocess, sys
from pathlib import Path
root = Path('/content/crrl_training')
res = subprocess.run([sys.executable, str(root / 'scripts/cr_train_pipeline.py'), {action!r}], capture_output=True, text=True, check=True)
print(res.stdout, res.stderr)
"""
    print(conn["exec"](snippet, timeout_sec=240), flush=True)
    return 0


def _build_local_overlay_b64() -> str:
    repo_root = Path(__file__).resolve().parents[1]
    import io
    import zipfile

    rels: set[str] = set(OVERLAY_SYNC_RELPATHS)
    for sub, pat in (("src/cr_rl", "*.py"), ("scripts", "*.py"), ("configs", "*.yaml")):
        base_d = repo_root / sub
        if base_d.is_dir():
            for fp in base_d.rglob(pat):
                if "__pycache__" not in fp.parts and fp.is_file():
                    rels.add(fp.relative_to(repo_root).as_posix())
    # Include patched CrForge simulator JAR and Python vector wrapper (tower troops support)
    for sim_rel in (
        ".cache/vendor/crforge/env/build/install/env/lib/env-1.0-SNAPSHOT.jar",
        ".cache/vendor/crforge/python/crforge_env/vector.py",
    ):
        if (repo_root / sim_rel).is_file():
            rels.add(sim_rel)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in sorted(rels):
            p = repo_root / rel
            if p.is_file():
                zf.write(p, arcname=rel)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def cmd_restore_and_start(args) -> int:
    history_trial = args.run == "longrun_plan_b_bc1264_v3b_anc003_hist45"
    control_config = getattr(args, "control_config", None)
    if history_trial != bool(control_config):
        raise ValueError("The hist45 experiment requires --control-config pointing to the v3b A-run pipeline JSON on Colab")
    conn = _connect_existing_colab()
    if conn is None:
        print("NO_EXISTING_COLAB_INSTANCE", flush=True)
        return 2
    overlay_b64 = _build_local_overlay_b64()
    remote_code = f'''
import base64
from concurrent.futures import ThreadPoolExecutor
import importlib.util, io, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

t0 = time.perf_counter()
os.environ.pop("CUDA_VISIBLE_DEVICES", None)
DRIVE = Path("/content/drive/MyDrive/cr_rl_ppo")
if not DRIVE.is_dir():
    raise RuntimeError("Mount Google Drive at /content/drive first")

RUN_NAME = {args.run!r}
hist_search = RUN_NAME == {HIST_SEARCH_RUN!r}
if hist_search:
    import torch
    if not torch.cuda.is_available() or "RTX PRO 6000" not in torch.cuda.get_device_name(0).upper():
        raise RuntimeError("The historical-search run requires the requested RTX PRO 6000")
control_cfg = None
if {history_trial!r}:
    control_cfg = json.loads(Path({control_config!r}).read_text())
    if control_cfg.get("run_name") != "longrun_plan_b_bc1264_v3b_anc003":
        raise ValueError("Expected the original v3b control run config")
    role_keys = ("current_opponent_fraction", "historical_opponent_fraction", "anchor_opponent_fraction")
    if tuple(control_cfg.get(k) for k in role_keys) != (0.35, 0.30, 0.35) or control_cfg.get("envs") != 48:
        raise ValueError("Control config does not match the 48-lane v3b control")
SEED_SOURCE_RUN = {SEED_SOURCE_RUN_NAME!r}
LOCAL_OVERLAY_B64 = {overlay_b64!r}
is_plan_b_run = "plan_b" in RUN_NAME
is_v3b_fork = is_plan_b_run and ("v3b" in RUN_NAME or "anc003" in RUN_NAME)
ROOT = Path("/content/crrl_training")
PREP = ROOT / "prepared"
RUN_DIR = ROOT / "runs" / RUN_NAME
BC_PLAN_B = Path("/content/crrl_sparky_plan_b")
ROOT.mkdir(parents=True, exist_ok=True)
PREP.mkdir(parents=True, exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=True)

pkgs = {{"yaml": "PyYAML", "jpype": "jpype1", "gymnasium": "gymnasium", "pettingzoo": "pettingzoo", "tqdm": "tqdm", "tensorboard": "tensorboard", "zstandard": "zstandard"}}
missing = [v for k, v in pkgs.items() if importlib.util.find_spec(k) is None]
pip_proc = subprocess.Popen([sys.executable, "-m", "pip", "install", "--quiet", *missing]) if missing else None

def _copy_atomic(src: Path, dst: Path):
    if not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    sz = src.stat().st_size
    if dst.is_file() and dst.stat().st_size == sz:
        return
    tmp = dst.with_name(dst.name + ".partial")
    shutil.copyfile(src, tmp)
    if tmp.stat().st_size != sz:
        raise IOError(f"Incomplete copy {{src}} -> {{dst}}")
    tmp.replace(dst)

base_code_src = DRIVE / "preparation/sparky_bc_20261120/g4_training_code.zip"
if not base_code_src.is_file():
    base_code_src = DRIVE / "preparation/crrl_training_code.zip"
rt_overlay_src = DRIVE / "preparation/sparky_value_bc_v2/runtime_overlay.zip"
mcts_overlay_src = DRIVE / "preparation/sparky_value_bc_v2/g4_heavy_mcts_overlay.zip"
plan_b_zips = sorted((DRIVE / "preparation/sparky_value_bc_v2").glob("sparky_plan_b_*.zip"))
live_starts_drv = DRIVE / "preparation/sparky_value_bc_v2/live_replay_starts_v1.zip"
LIVE_STARTS = Path("/content/crrl_live_starts")
val_hist_u2080 = DRIVE / "preparation/validation_history_u2080.pt"
val_hist_bv = DRIVE / "training" / RUN_NAME / "best_validation/actor_best_val.pt"
val_hist_drv = (
    val_hist_u2080 if val_hist_u2080.is_file()
    else (val_hist_bv if val_hist_bv.is_file()
          else DRIVE / "training/ppo_phase0_baselines/u1380_and_u1340/latest_u1380/opponents/opponent_1073743204.pt")
)

copy_jobs = [
    (base_code_src, Path("/content/crrl_base_code.zip")),
    (DRIVE / "preparation/anchor_actor.pt", PREP / "anchor_actor.pt"),
]
if hist_search:
    blind = DRIVE / "training/longrun_plan_b_sym32_v2/opponents/opponent_1073741948.pt"
    if not all(p.is_file() for p in (blind, val_hist_u2080, DRIVE / "preparation/anchor_actor.pt")):
        raise FileNotFoundError("Missing frozen evaluation weights for the historical-search run")
    copy_jobs.append((blind, PREP / "blind_v1_u124.pt"))
elif (not is_v3b_fork) and (DRIVE / "preparation/best_with_v3_critic_v2.pt").is_file() and not (RUN_DIR / "ppo_latest.pt").is_file():
    copy_jobs.append((DRIVE / "preparation/best_with_v3_critic_v2.pt", PREP / "best_with_v3_critic_v2.pt"))
if rt_overlay_src.is_file():
    copy_jobs.append((rt_overlay_src, Path("/content/crrl_rt_overlay.zip")))
if mcts_overlay_src.is_file():
    copy_jobs.append((mcts_overlay_src, Path("/content/crrl_mcts_overlay.zip")))
if (not is_plan_b_run) and plan_b_zips and not (BC_PLAN_B / "dataset.manifest.json").is_file():
    copy_jobs.append((plan_b_zips[-1], Path("/content/crrl_sparky_plan_b.zip")))
if (not is_plan_b_run) and live_starts_drv.is_file() and not (LIVE_STARTS / "dataset.manifest.json").is_file():
    copy_jobs.append((live_starts_drv, Path("/content/crrl_live_starts.zip")))
if val_hist_drv.is_file():
    copy_jobs.append((val_hist_drv, PREP / "validation_history.pt"))

bv_drv = DRIVE / "training" / RUN_NAME / "best_validation"
if bv_drv.is_dir():
    for fn in ("actor_best_val.pt", "ppo_best_val.pt", "best_validation.json"):
        if (bv_drv / fn).is_file():
            copy_jobs.append((bv_drv / fn, RUN_DIR / fn))

with ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(lambda pair: _copy_atomic(*pair), copy_jobs))

for z_local in (Path("/content/crrl_base_code.zip"), Path("/content/crrl_rt_overlay.zip"), Path("/content/crrl_mcts_overlay.zip")):
    if z_local.is_file():
        with zipfile.ZipFile(z_local) as zf:
            zf.extractall(ROOT)

if LOCAL_OVERLAY_B64:
    overlay_bytes = base64.b64decode(LOCAL_OVERLAY_B64)
    with zipfile.ZipFile(io.BytesIO(overlay_bytes)) as zf:
        zf.extractall(ROOT)
if LOCAL_OVERLAY_B64 and not hist_search:
    # Preserve the shared runtime overlay for runs using the standard pipeline.
    merged_buf = io.BytesIO()
    with zipfile.ZipFile(merged_buf, "w", compression=zipfile.ZIP_DEFLATED) as mzf:
        if Path("/content/crrl_mcts_overlay.zip").is_file():
            with zipfile.ZipFile("/content/crrl_mcts_overlay.zip") as old_zf, zipfile.ZipFile(io.BytesIO(overlay_bytes)) as new_zf:
                new_names = set(new_zf.namelist())
                for info in old_zf.infolist():
                    if info.filename not in new_names:
                        mzf.writestr(info, old_zf.read(info.filename))
        with zipfile.ZipFile(io.BytesIO(overlay_bytes)) as new_zf:
            for info in new_zf.infolist():
                mzf.writestr(info, new_zf.read(info.filename))
    mcts_overlay_src.parent.mkdir(parents=True, exist_ok=True)
    tmp_ov = mcts_overlay_src.with_name(mcts_overlay_src.name + ".tmp")
    tmp_ov.write_bytes(merged_buf.getvalue())
    tmp_ov.replace(mcts_overlay_src)

env_bin = ROOT / ".cache/vendor/crforge/env/build/install/env/bin/env"
if env_bin.is_file():
    env_bin.chmod(0o755)
tables = Path.home() / ".crforge/tables/16.635.3"
if not tables.is_dir() and (ROOT / "assets/tables/16.635.3").is_dir():
    tables.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "assets/tables/16.635.3", tables)

if not (BC_PLAN_B / "dataset.manifest.json").is_file() and Path("/content/crrl_sparky_plan_b.zip").is_file():
    tmp_bc = Path("/content/crrl_sparky_plan_b.extracting")
    if tmp_bc.exists():
        shutil.rmtree(tmp_bc)
    tmp_bc.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/content/crrl_sparky_plan_b.zip") as zf:
        zf.extractall(tmp_bc)
    tmp_bc.rename(BC_PLAN_B)

if not (LIVE_STARTS / "dataset.manifest.json").is_file() and Path("/content/crrl_live_starts.zip").is_file():
    tmp_ls = Path("/content/crrl_live_starts.extracting")
    if tmp_ls.exists():
        shutil.rmtree(tmp_ls)
    tmp_ls.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/content/crrl_live_starts.zip") as zf:
        zf.extractall(tmp_ls)
    tmp_ls.rename(LIVE_STARTS)

if pip_proc is not None and pip_proc.wait() != 0:
    raise RuntimeError("pip install failed")
'''
    if args.run == HIST_SEARCH_RUN:
        remote_code += '''
driver = ROOT / "scripts/run_g4_plan_b_hist55.py"
with (RUN_DIR / "supervisor.log").open("a") as log:
    proc = subprocess.Popen([sys.executable, "-u", str(driver)], cwd=ROOT, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
print(json.dumps({"status": "supervisor_spawned", "pid": proc.pid, "run": RUN_NAME}))
'''
        print(conn["exec"](remote_code, timeout_sec=420), flush=True)
        return 0
    remote_code += f'''
sys.path.insert(0, str(ROOT / "src"))
import torch, yaml
from cr_rl.training.fast_publication import restore_latest

run_drv = DRIVE / "training" / RUN_NAME
ckpt_path = (RUN_DIR / "ppo_latest.pt") if (RUN_DIR / "ppo_latest.pt").is_file() else (restore_latest(run_drv, RUN_DIR) if (run_drv / "latest.json").is_file() else None)
seeded_fresh_from_u1940 = False
clean_u0_seed = PREP / "best_with_v3_critic_v2.pt"
use_clean_u0_bc = False
if is_plan_b_run:
    import hashlib as _sha_hl
    def _file_sha16(_fp: Path) -> str:
        _h = _sha_hl.sha256()
        with _fp.open("rb") as _fh:
            for _blk in iter(lambda: _fh.read(4 * 1024 * 1024), b""):
                _h.update(_blk)
        return _h.hexdigest()[:16]
    _anc_sha = _file_sha16(PREP / "anchor_actor.pt") if (PREP / "anchor_actor.pt").is_file() else "MISSING"
    if _anc_sha != "e0f881b126503bed":
        raise RuntimeError(f"Plan B anchor SHA mismatch: anchor={{_anc_sha}}")
    if not is_v3b_fork:
        if not clean_u0_seed.is_file():
            raise RuntimeError(f"Plan B requires verified generic u=0 BC seed: {{clean_u0_seed}}")
        _bc_sha = _file_sha16(clean_u0_seed)
        if _bc_sha != "3904a8c2428aa5d4":
            raise RuntimeError(f"Plan B seed SHA mismatch: bc={{_bc_sha}}")
        print(f"[plan_b] Verified generic u=0 BC sha={{_bc_sha}} & anchor sha={{_anc_sha}}", flush=True)
    else:
        print(f"[plan_b] Verified fixed u=0 anchor sha={{_anc_sha}} (v3b fork mode)", flush=True)
if is_v3b_fork and (ckpt_path is None or not Path(ckpt_path).is_file()):
    from cr_rl.opponents.league import OpponentEntry, OpponentPool
    from cr_rl.opponents.role_sampling import historical_policy_id
    v3_bv = DRIVE / "training/longrun_plan_b_bc1264_v3/best_validation"
    v3_ppo_src = v3_bv / "ppo_best_val.pt"
    v3_act_src = v3_bv / "actor_best_val.pt"
    if not v3_ppo_src.is_file() or not v3_act_src.is_file():
        raise RuntimeError(f"v3b fork requires verified v3_u80 best_validation in {{v3_bv}}")
    _copy_atomic(v3_ppo_src, RUN_DIR / "ppo_latest.pt")
    _copy_atomic(v3_act_src, RUN_DIR / "actor_export.pt")
    _v3_hdr = torch.load(RUN_DIR / "ppo_latest.pt", map_location="cpu", mmap=True, weights_only=False)
    _v3_upd = int(_v3_hdr.get("updates", -1))
    del _v3_hdr
    if _v3_upd != 80:
        raise RuntimeError(f"v3b fork expected updates==80 from v3/best_validation, got {{_v3_upd}}")
    _act_hdr = torch.load(RUN_DIR / "actor_export.pt", map_location="cpu", mmap=True, weights_only=False)
    _ref_prov = (_act_hdr.get("backend_commit"), _act_hdr.get("data_version"), _act_hdr.get("content_sha"))
    del _act_hdr
    _opp_dir = RUN_DIR / "opponents"
    _opp_dir.mkdir(parents=True, exist_ok=True)
    _anc_dst = _opp_dir / "opponent_000000.pt"
    _copy_atomic(PREP / "anchor_actor.pt", _anc_dst)
    _pool = OpponentPool(max_entries=12, ema_decay=0.95, uniform_mix=0.1)
    _pool.add(OpponentEntry(0, str(_anc_dst.resolve()), 0, role="anchor"))
    _v3b_candidates = [
        DRIVE / "preparation/anchor_actor_old_u929.pt",
        DRIVE / "preparation/validation_history_u2080.pt",
        DRIVE / "training/longrun_sparky_u1940_conserved/best_validation/actor_best_val.pt",
        DRIVE / "training/longrun_sparky_u1940_conserved/generations/update_002140/actor_export.pt",
        DRIVE / "training/longrun_sparky_clean_v1/generations/update_000170/actor_export.pt",
        DRIVE / "training/longrun_sparky_pure_win_v1/best_validation/actor_best_val.pt",
        DRIVE / "training/longrun_sparky_pure_win_v1/generations/update_000110/actor_export.pt",
        DRIVE / "training/longrun_sparky_gauntlet_v1/generations/update_000240/actor_export.pt",
    ]
    _seen_g = set()
    for _cand in _v3b_candidates:
        if not _cand.is_file():
            continue
        _st = torch.load(_cand, map_location="cpu", weights_only=False, mmap=True)
        _g = _st.get("updates", _st.get("progress", {{}}).get("update"))
        _prov = (_st.get("backend_commit"), _st.get("data_version"), _st.get("content_sha"))
        del _st
        if _g is None or int(_g) <= 0 or int(_g) in _seen_g:
            continue
        if all(_ref_prov) and _prov != _ref_prov:
            print(f"[v3b_fork] skip provenance mismatch: {{_cand.name}} {{_prov}} != {{_ref_prov}}", flush=True)
            continue
        _pid = historical_policy_id(int(_g))
        _dst = _opp_dir / f"opponent_{{_pid:06d}}.pt"
        _copy_atomic(_cand, _dst)
        _pool.add(
            OpponentEntry(
                _pid,
                str(_dst.resolve()),
                int(_g),
                deck_id="multi_deck",
                role="historical",
                origin="seed",
                admitted_update=0,
            )
        )
        _seen_g.add(int(_g))
    if len(_pool.entries) < 7:
        raise RuntimeError(f"v3b fork expected 7 league entries (1 anchor + 6 historical seeds), got {{len(_pool.entries)}}: {{sorted(_seen_g)}}")
    _pool.save(RUN_DIR / "opponent_pool.json")
    ckpt_path = RUN_DIR / "ppo_latest.pt"
    print(f"[v3b_fork] Forked u=80 from Drive v3/best_validation with {{len(_pool.entries)}} pool entries (seeds={{sorted(_seen_g)}})", flush=True)
if (ckpt_path is None or not Path(ckpt_path).is_file()) and clean_u0_seed.is_file():
    use_clean_u0_bc = True
    restored_update = 0
    if is_plan_b_run or not (PREP / "source_metadata.json").is_file():
        (PREP / "source_metadata.json").write_text(json.dumps({{"updates": 0, "model_architecture_version": 3, "decision_ticks": 8, "training_args": {{}}}}, indent=2) + "\\n")
    if not (PREP / "source_league.yaml").is_file() and (ROOT / "configs/decks_augmented.yaml").is_file():
        shutil.copyfile(ROOT / "configs/decks_augmented.yaml", PREP / "source_league.yaml")
elif is_plan_b_run and (ckpt_path is None or not Path(ckpt_path).is_file()):
    raise RuntimeError("Plan B refuses legacy u1940 bootstrap fallback")
elif ckpt_path is None or not Path(ckpt_path).is_file():
    # Bootstrap fresh conserved-reward run from latest SEED_SOURCE_RUN generation (avoiding stale u=1740 best_validation!)
    src_drv = DRIVE / "training" / SEED_SOURCE_RUN
    ssd_stage = Path("/content/crrl_u1950_stage")
    lat_u = json.loads((src_drv / "latest.json").read_text()).get("update", 0) if (src_drv / "latest.json").is_file() else 0
    bv_u = json.loads((src_drv / "best_validation/best_validation.json").read_text()).get("update", 0) if (src_drv / "best_validation/best_validation.json").is_file() else 0
    seed_src = src_drv / "best_validation/ppo_best_val.pt"
    if ssd_stage.is_dir() and (ssd_stage / "ppo_latest.pt").is_file():
        shutil.move(str(ssd_stage / "ppo_latest.pt"), str(RUN_DIR / "ppo_latest.pt"))
        if (ssd_stage / "actor_export.pt").is_file():
            shutil.move(str(ssd_stage / "actor_export.pt"), str(RUN_DIR / "actor_export.pt"))
        if (ssd_stage / "opponent_pool.json").is_file():
            pool_data = json.loads((ssd_stage / "opponent_pool.json").read_text())
            (RUN_DIR / "opponents").mkdir(parents=True, exist_ok=True)
            for row in pool_data.get("entries", []):
                rel = Path(row["checkpoint"])
                st_op = ssd_stage / rel
                dst_op = RUN_DIR / "opponents" / rel.name
                if st_op.is_file() and not dst_op.is_file():
                    shutil.move(str(st_op), str(dst_op))
                elif not dst_op.is_file() and (src_drv / rel).is_file():
                    _copy_atomic(src_drv / rel, dst_op)
                row["checkpoint"] = str(dst_op.resolve())
            (RUN_DIR / "opponent_pool.json").write_text(json.dumps(pool_data, indent=2) + "\\n")
        shutil.rmtree(ssd_stage, ignore_errors=True)
    elif seed_src.is_file() and bv_u >= max(1900, lat_u - 25):
        _copy_atomic(seed_src, RUN_DIR / "ppo_latest.pt")
        if (src_drv / "best_validation/actor_best_val.pt").is_file():
            _copy_atomic(src_drv / "best_validation/actor_best_val.pt", RUN_DIR / "actor_export.pt")
        if (src_drv / "latest.json").is_file():
            lat_meta = json.loads((src_drv / "latest.json").read_text())
            gen_rel = lat_meta.get("generation") or str(Path(lat_meta.get("checkpoint", "")).parent)
            gen_dir = src_drv / gen_rel
            if (gen_dir / "opponent_pool.json").is_file():
                pool_data = json.loads((gen_dir / "opponent_pool.json").read_text())
                (RUN_DIR / "opponents").mkdir(parents=True, exist_ok=True)
                for row in pool_data.get("entries", []):
                    rel = Path(row["checkpoint"])
                    dst_op = RUN_DIR / "opponents" / rel.name
                    if (src_drv / rel).is_file():
                        _copy_atomic(src_drv / rel, dst_op)
                    row["checkpoint"] = str(dst_op.resolve())
                (RUN_DIR / "opponent_pool.json").write_text(json.dumps(pool_data, indent=2) + "\\n")
    else:
        ckpt_fb = restore_latest(src_drv, RUN_DIR)
        if ckpt_fb is None or not Path(ckpt_fb).is_file():
            raise RuntimeError(f"Failed to restore checkpoint from {{run_drv}} or {{src_drv}}")
    # Wipe polluted disk & checkpoint distillation/macro buffers + reset Adam first-order momentum
    shutil.rmtree(RUN_DIR / "macro_search_buffer", ignore_errors=True)
    shutil.rmtree(RUN_DIR / "lookahead_distill_buffer", ignore_errors=True)
    for meta_fn in ("summary.json", "progress.jsonl", "run_config.json", "wandb_run.json"):
        (RUN_DIR / meta_fn).unlink(missing_ok=True)
    raw_seed = torch.load(RUN_DIR / "ppo_latest.pt", map_location="cpu", weights_only=False)
    raw_seed.pop("lookahead_distill", None)
    raw_seed.pop("macro_search", None)
    for opt_k in ("optimizer", "actor_optimizer", "critic_optimizer"):
        opt_s = raw_seed.get(opt_k)
        if isinstance(opt_s, dict) and isinstance(opt_s.get("state"), dict):
            for st_v in opt_s["state"].values():
                if isinstance(st_v, dict) and "exp_avg" in st_v and torch.is_tensor(st_v["exp_avg"]):
                    st_v["exp_avg"].zero_()
    tmp_seed = RUN_DIR / "ppo_latest.pt.clean"
    torch.save(raw_seed, tmp_seed)
    tmp_seed.replace(RUN_DIR / "ppo_latest.pt")
    del raw_seed
    seeded_fresh_from_u1940 = True

if not use_clean_u0_bc:
    snap = torch.load(RUN_DIR / "ppo_latest.pt", map_location="cpu", mmap=True, weights_only=False)
    restored_update = int(snap["updates"])
    (PREP / "source_metadata.json").write_text(json.dumps({{k: snap.get(k) for k in ("updates", "model_architecture_version", "decision_ticks", "training_args", "reward_config", "level_profile")}}, indent=2) + "\\n")
    (PREP / "source_league.yaml").write_text(yaml.safe_dump(snap["league_config"]))
    del snap
    ckpt_dir = RUN_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    seed_ckpt = ckpt_dir / f"update_{{restored_update:06d}}.pt"
    seed_pool = ckpt_dir / f"update_{{restored_update:06d}}.pool.json"
    if seeded_fresh_from_u1940 and seed_ckpt.exists():
        seed_ckpt.unlink()
    if not seed_ckpt.is_file():
        os.link(RUN_DIR / "ppo_latest.pt", seed_ckpt)
    if (RUN_DIR / "opponent_pool.json").is_file() and (seeded_fresh_from_u1940 or not seed_pool.is_file()):
        shutil.copyfile(RUN_DIR / "opponent_pool.json", seed_pool)

drv_cfg_path = DRIVE / "preparation/sparky_value_bc_v2/cr_train_config_g4.json"
cfg = json.loads(drv_cfg_path.read_text())
cfg["run_name"] = RUN_NAME
cfg["trainer_entry"] = str(ROOT / "scripts/train_selfplay.py")
cfg["expert_bc_dataset"] = str(BC_PLAN_B)
if use_clean_u0_bc:
    cfg["init_from_bc"] = str(clean_u0_seed)
    cfg.pop("resume_actor_learning_rate", None)
    cfg.pop("resume_critic_learning_rate", None)
cfg["bc_anchor"] = str(PREP / "anchor_actor.pt")
if cfg.get("focal_decks") and (ROOT / "configs/decks_eval_focal.yaml").is_file():
    cfg["validation_decks"] = str(ROOT / "configs/decks_eval_focal.yaml")
if (PREP / "validation_history.pt").is_file():
    cfg["validation_history"] = str(PREP / "validation_history.pt")

# Clean u=0 Gauntlet League retraining: PFSP seeded with historical PPO exploiters + ZERO army_elixir/princess bias + tighter anchor KL + High-MMR Live Human BC
gauntlet_manifest = None
if use_clean_u0_bc:
    import hashlib as _hl
    import torch as _th
    _candidates = [
        DRIVE / "preparation/anchor_actor_old_u929.pt",
        DRIVE / "preparation/validation_history_u2080.pt",
        DRIVE / "training/longrun_sparky_u1940_conserved/best_validation/actor_best_val.pt",
        DRIVE / "training/longrun_sparky_u1940_conserved/generations/update_002140/actor_export.pt",
        DRIVE / "training/longrun_sparky_clean_v1/generations/update_000170/actor_export.pt",
        DRIVE / "training/longrun_sparky_pure_win_v1/best_validation/actor_best_val.pt",
        DRIVE / "training/longrun_sparky_pure_win_v1/generations/update_000110/actor_export.pt",
        DRIVE / "training/longrun_sparky_gauntlet_v1/generations/update_000240/actor_export.pt",
    ]
    _ref_prov = None
    for _p in reversed(_candidates):
        if _p.is_file():
            try:
                _st = _th.load(_p, map_location="cpu", weights_only=False, mmap=True)
                if _st.get("backend_commit") and _st.get("data_version") and _st.get("content_sha"):
                    _ref_prov = (_st.get("backend_commit"), _st.get("data_version"), _st.get("content_sha"))
                    break
            except Exception:
                pass
    _policies = []
    _seen_gen = set()
    _seed_dir = RUN_DIR / "gauntlet_seeds"
    _seed_dir.mkdir(parents=True, exist_ok=True)
    for _p in _candidates:
        if not _p.is_file():
            continue
        try:
            _st = _th.load(_p, map_location="cpu", weights_only=False, mmap=True)
            _gen = _st.get("updates", _st.get("progress", {{}}).get("update"))
            if _gen is None or int(_gen) <= 0 or int(_gen) in _seen_gen:
                continue
            if _ref_prov is not None:
                _prov = (_st.get("backend_commit"), _st.get("data_version"), _st.get("content_sha"))
                if _prov != _ref_prov:
                    print(f"[gauntlet] skip provenance mismatch: {{_p.name}} {{_prov}} != {{_ref_prov}}", flush=True)
                    continue
            _h_src = _hl.sha256()
            with _p.open("rb") as _f:
                for _blk in iter(lambda: _f.read(4 * 1024 * 1024), b""):
                    _h_src.update(_blk)
            _sha_hex = _h_src.hexdigest()
            _dst = _seed_dir / f"seed_u{{int(_gen):06d}}_{{_sha_hex[:8]}}.pt"
            if not _dst.is_file():
                shutil.copyfile(_p, _dst)
            _policies.append(dict(checkpoint=str(_dst), generation=int(_gen), sha256=_sha_hex, source=str(_p.relative_to(DRIVE))))
            _seen_gen.add(int(_gen))
        except Exception as _exc:
            print(f"[gauntlet] skip {{_p.name}}: {{_exc}}", flush=True)
    if _policies:
        _mf_path = _seed_dir / "gauntlet_seed_manifest.json"
        _mf_path.write_text(json.dumps(dict(policies=_policies), indent=2))
        gauntlet_manifest = str(_mf_path)
        print(f"[gauntlet] seeded {{len(_policies)}} historical PPO opponents: {{[x['generation'] for x in _policies]}}", flush=True)

cfg.update(
    expand_decks=str(ROOT / "configs/decks_expansion_full_meta.yaml"),
    tower_troop_mixture="King_PrincessTowers:0.55,King_KnifeTowers:0.15,King_CannonTowers:0.15,King_ChefTowers:0.15",
    validation_pairs=24,
    trainer_max_restarts=20,
    pool_capacity=14,
    current_opponent_fraction=0.25,
    historical_opponent_fraction=0.60,
    anchor_opponent_fraction=0.15,
    history_seed_manifest=gauntlet_manifest,
    gamma=0.9995,
    gae_lambda=0.99,
    critic_gae_lambda=0.995,
    army_reward_mode="uniform",
    army_reward=0.0,
    army_elixir_beta=0.0,
    army_elixir_bar_factor=0.0,
    princess_reward=0.05,
    king_reward=0.04,
    crown_reward=0.10,
    action_delay_min=2,
    action_delay_max=4,
    overflow_penalty=0.0,
    allow_reward_migration=True,
    reserve_to_wait=True,
    focal_deck_prob=0.55,
    entropy_coef=0.0,
    card_entropy_coef=0.0,
    tile_entropy_coef=0.0,
    anchor_kl_coef=0.01,
    critic_warmup_updates=6 if use_clean_u0_bc else None,
    critic_epochs=4,
    critic_learning_rate=1.5e-5,
    awbc=False,
    lookahead_distill=False,
    macro_search=False,
    expert_bc=True,
    expert_bc_plan_b=True,
    expert_bc_interval=8,
    expert_bc_sequences=12,
    expert_bc_learning_rate=3e-6,
    expert_bc_max_kl=0.015,
)

props = torch.cuda.get_device_properties(0)
vram_gib = props.total_memory / (1024 ** 3)
ncpu = len(os.sched_getaffinity(0))
use_bf16 = bool(torch.cuda.is_bf16_supported())
if vram_gib >= 70.0:
    profile_tag = "wide_70g+"
    cfg.update(
        precision="bf16" if use_bf16 else "fp16",
        allow_tf32=use_bf16,
        ppo_actor_fp32=True,
        gradient_checkpointing=False,
        sparse_placement=True,
        frame_microbatch=1024 if vram_gib >= 88 else 512,
        actor_batch_size=4,
        critic_batch_size=8,
        publication_interval=40,
        keep_periodic_checkpoints=0,
        validation_interval=20,
        cache_state_frames=True,
        cache_reference=True,
        pool_capacity=12,
        current_opponent_fraction=0.35,
        historical_opponent_fraction=0.30,
        anchor_opponent_fraction=0.35,
        learning_rate=5e-6,
        resume_actor_learning_rate=5e-6,
        adaptive_actor_lr=True,
        adaptive_actor_lr_min=1.5e-6,
        adaptive_actor_lr_max=8e-6,
        override_adaptive_actor_lr=True,
        expert_bc=True,
        expert_bc_interval=8,
        replay_start_dataset=(
            f"{{BC_PLAN_B}},{{LIVE_STARTS}}"
            if (LIVE_STARTS / "dataset.manifest.json").is_file()
            else str(BC_PLAN_B)
        ),
        replay_start_prob=0.45,
        replay_start_min_steps=35,
        replay_start_max_steps=560,
        replay_start_counter_prob=0.60,
        replay_start_sparky_prob=0.60,
        replay_start_late_prob=0.25,
        replay_start_late_min_steps=260,
        replay_start_live_prob=0.35,
        macro_search=False,
        target_card_kl=0.008,
        target_tile_kl=0.010,
        opponent_cache_size=8,
        training_opponent_cache_size=8,
        env_threads=min(44, ncpu),
        torch_threads=min(16, ncpu),
        lookahead_distill_games=20,
        lookahead_distill_parallel_games=20,
        lookahead_distill_parallel_searches=min(16, max(4, ncpu // 3)),
        lookahead_distill_threads=min(44, ncpu),
        lookahead_distill_candidates=8,
        lookahead_distill_horizon=38,
        lookahead_distill_rollouts=3,
        lookahead_distill_max_searches=28,
        lookahead_distill_batch_episodes=20,
        lookahead_distill_steps=2,
        validation_argmax_lanes=min(24, max(8, ncpu // 2)),
    )
elif vram_gib >= 38.0:
    profile_tag = "mid_40g"
    cfg.update(precision="bf16" if use_bf16 else "fp16", allow_tf32=False, ppo_actor_fp32=True, keep_periodic_checkpoints=0, validation_interval=20, gradient_checkpointing=True, sparse_placement=True, temporal_checkpoint_mode="block", frame_microbatch=256, actor_batch_size=2, critic_batch_size=4, publication_interval=20, cache_state_frames=True, cache_reference=True, opponent_cache_size=6, training_opponent_cache_size=4, env_threads=min(12, ncpu), torch_threads=min(8, ncpu), lookahead_distill_games=12, lookahead_distill_parallel_games=12, lookahead_distill_parallel_searches=4, lookahead_distill_threads=min(12, ncpu), lookahead_distill_candidates=8, lookahead_distill_horizon=30, lookahead_distill_rollouts=3, lookahead_distill_steps=2, validation_argmax_lanes=8)
elif vram_gib >= 20.0:
    profile_tag = "l4_22g"
    cfg.update(precision="bf16" if use_bf16 else "fp16", allow_tf32=False, ppo_actor_fp32=True, keep_periodic_checkpoints=0, validation_interval=20, gradient_checkpointing=True, sparse_placement=True, temporal_checkpoint_mode="block", frame_microbatch=128, actor_batch_size=2, critic_batch_size=2, publication_interval=20, cache_state_frames=False, cache_reference=True, opponent_cache_size=4, training_opponent_cache_size=2, env_threads=min(12, ncpu), torch_threads=min(8, ncpu), lookahead_distill_games=8, lookahead_distill_parallel_games=8, lookahead_distill_parallel_searches=4, lookahead_distill_threads=min(12, ncpu), lookahead_distill_candidates=8, lookahead_distill_rollouts=2, lookahead_distill_horizon=20, lookahead_distill_batch_episodes=8, lookahead_distill_steps=2, macro_search_candidates=6, macro_search_batch_episodes=6, validation_argmax_lanes=8)
else:
    profile_tag = "compact_t4_15g"
    cfg.update(gradient_checkpointing=True, sparse_placement=True, temporal_checkpoint_mode="block", frame_microbatch=32, actor_batch_size=1, critic_batch_size=1, publication_interval=5, cache_state_frames=False, cache_reference=False, opponent_cache_size=4, training_opponent_cache_size=1, env_threads=min(8, ncpu), torch_threads=min(4, ncpu), lookahead_distill_games=8, lookahead_distill_parallel_games=8, lookahead_distill_parallel_searches=2, lookahead_distill_threads=min(8, ncpu), lookahead_distill_candidates=8, lookahead_distill_rollouts=2, lookahead_distill_horizon=20, lookahead_distill_batch_episodes=8, lookahead_distill_steps=2, macro_search_candidates=4, macro_search_batch_episodes=4, validation_argmax_lanes=8)

if "plan_b" in RUN_NAME:
    profile_tag = f"{{profile_tag}}_plan_b_sym32"
    cfg.update(
        ppo_only=True,
        validation_action_mode="factorized_sample",
        decks=str(ROOT / "configs/decks_plan_b_symmetric_32.yaml"),
        validation_decks=str(ROOT / "configs/decks_eval_plan_b.yaml"),
        expand_decks=None,
        focal_decks=None,
        focal_deck_prob=0.0,
        tower_troop_mixture=None,
        reserve_to_wait=False,
        tower_shaping=True,
        continue_after_kl_reject=True,
        reference_kl_coef=0.01,
        anchor_kl_coef=0.0,
        expert_bc=False,
        expert_bc_plan_b=False,
        awbc=False,
        replay_start_dataset=None,
        replay_start_prob=0.0,
        resume_actor_learning_rate=None,
        resume_critic_learning_rate=None,
        override_adaptive_actor_lr=False,
    )
    if "v3" in RUN_NAME:
        profile_tag = f"{{profile_tag}}_bc1264_v3"
        v3_envs = 96 if vram_gib >= 70.0 else (48 if vram_gib >= 20.0 else 16)
        v3_steps = 200 if vram_gib >= 70.0 else (400 if vram_gib >= 20.0 else 400)
        cfg.update(
            decks=str(ROOT / "configs/decks_bc_ladder_verified_1264.yaml"),
            validation_decks=str(ROOT / "configs/decks_eval_plan_b.yaml"),
            expand_decks=None,
            focal_decks=None,
            focal_deck_prob=0.0,
            tower_troop_mixture=None,
            action_delay_min=0,
            action_delay_max=0,
            envs=v3_envs,
            steps=v3_steps,
            full_episode_bptt=True,
            tbptt_chunk=64,
            actor_effective_batch_size=2048,
            critic_effective_batch_size=8192,
            pool_capacity=12,
            current_opponent_fraction=0.35,
            historical_opponent_fraction=0.30,
            anchor_opponent_fraction=0.35,
            history_snapshot_interval=1_200_000,
            learning_rate=3.5e-6,
            resume_actor_learning_rate=None if use_clean_u0_bc else 3.5e-6,
            adaptive_actor_lr=True,
            adaptive_actor_lr_min=3.5e-6,
            adaptive_actor_lr_max=3.5e-6,
            override_adaptive_actor_lr=True,
            critic_learning_rate=1.5e-5,
            critic_warmup_updates=6 if use_clean_u0_bc else None,
            anchor_kl_coef=0.0,
            entropy_coef=0.0,
            card_entropy_coef=0.0,
            tile_entropy_coef=0.0,
            reference_kl_coef=0.01,
            target_card_kl=0.008,
            target_tile_kl=0.010,
            max_initial_logp_error=0.40,
            validation_interval=20,
            publication_interval=20,
            optimized_rollout_pipe=True,
            rollout_frame_graphs=False,
        )
        if "v3b" in RUN_NAME or "anc003" in RUN_NAME:
            profile_tag = f"{{profile_tag}}_anc003"
            cfg.update(
                learning_rate=2.5e-6,
                resume_actor_learning_rate=2.5e-6,
                adaptive_actor_lr=True,
                adaptive_actor_lr_min=2.5e-6,
                adaptive_actor_lr_max=2.5e-6,
                override_adaptive_actor_lr=True,
                critic_learning_rate=1.5e-5,
                anchor_kl_coef=0.003,
                allow_tf32=False,
                max_initial_logp_error=0.05,
                optimized_rollout_pipe=True,
                rollout_frame_graphs=False,
                kda_fused_step=True,
            )
    elif "v2" in RUN_NAME:
        profile_tag = f"{{profile_tag}}_v2"
        cfg.update(
            action_delay_min=0,
            action_delay_max=0,
            envs=96,
            full_episode_bptt=True,
            tbptt_chunk=64,
            actor_effective_batch_size=2048,
            critic_effective_batch_size=8192,
            pool_capacity=12,
            history_snapshot_interval=1_200_000,
            learning_rate=3.5e-6,
            resume_actor_learning_rate=3.5e-6,
            adaptive_actor_lr=True,
            adaptive_actor_lr_min=3.5e-6,
            adaptive_actor_lr_max=3.5e-6,
            override_adaptive_actor_lr=True,
            max_initial_logp_error=0.35,
            validation_interval=20,
            publication_interval=20,
        )

if control_cfg is not None:
    if not 80 <= restored_update < 100:
        raise ValueError(f"hist45 requires a checkpoint in u80..99, found u{{restored_update}}")
    cfg = dict(control_cfg, run_name=RUN_NAME, historical_opponent_fraction=0.45,
               anchor_opponent_fraction=0.20, updates=100-restored_update)
    profile_tag = "v3b_hist45_control_config"
(PREP / "cr_train_config.json").write_text(json.dumps(cfg, indent=2) + "\\n")
env = dict(os.environ, PYTHONPATH=f"{{ROOT / 'src'}}:{{ROOT / '.cache/vendor/crforge/python'}}", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
env.pop("CUDA_VISIBLE_DEVICES", None)
if cfg.get("sparse_placement"):
    env["CRRL_SPARSE_PLACEMENT"] = "1"
env["CRRL_ALLOW_TF32"] = "1" if cfg.get("allow_tf32") else "0"
res = subprocess.run([sys.executable, str(ROOT / "scripts/cr_train_pipeline.py"), "start"], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
print(json.dumps({{"status": "RESTORED_AND_STARTED_OK", "gpu": props.name, "vram_gib": round(vram_gib, 1), "cpus": ncpu, "profile": profile_tag, "run_name": RUN_NAME, "seeded_fresh_from_u1940": seeded_fresh_from_u1940, "restored_from_update": restored_update, "elapsed_sec": round(time.perf_counter() - t0, 1), "pipeline": json.loads(res.stdout.strip())}}, indent=2))
'''
    print(conn["exec"](remote_code, timeout_sec=420), flush=True)
    return 0


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def cmd_download_actors(args) -> int:
    conn = _connect_existing_colab()
    if conn is None:
        print("NO_EXISTING_COLAB_INSTANCE", flush=True)
        return 2
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prep_code = f"""
import hashlib, json, shutil, zlib
from pathlib import Path
import torch

RUN = Path("/content/crrl_training/runs") / {args.run!r}
DRV_RUN = Path("/content/drive/MyDrive/cr_rl_ppo/training") / {args.run!r}
import sys as _sys
_sys.path.insert(0, "/content/crrl_training/src")
from cr_rl.checkpoint_io import load_checkpoint_header, resolve_checkpoint_path

latest_src = resolve_checkpoint_path(RUN / "actor_export.safetensors")
if not latest_src.is_file() and (DRV_RUN / "latest.json").is_file():
    rel_act = json.loads((DRV_RUN / "latest.json").read_text()).get("actor")
    if rel_act and resolve_checkpoint_path(DRV_RUN / rel_act).is_file():
        latest_src = resolve_checkpoint_path(DRV_RUN / rel_act)
best_src = resolve_checkpoint_path(RUN / "piton/actor_piton.safetensors")
if not best_src.is_file():
    best_src = resolve_checkpoint_path(RUN / "actor_best_val.safetensors")
if not best_src.is_file() and resolve_checkpoint_path(DRV_RUN / "best_validation/actor_best_val.safetensors").is_file():
    best_src = resolve_checkpoint_path(DRV_RUN / "best_validation/actor_best_val.safetensors")
ema_src = resolve_checkpoint_path(RUN / "ema_actor_export.safetensors")
if not ema_src.is_file() and resolve_checkpoint_path(DRV_RUN / "ema_actor_export.safetensors").is_file():
    ema_src = resolve_checkpoint_path(DRV_RUN / "ema_actor_export.safetensors")
STAGE = Path("/content/crrl_dl_stage")
if STAGE.exists():
    shutil.rmtree(STAGE)
STAGE.mkdir(parents=True, exist_ok=True)
root_link = Path("/crrl_dl_stage")
if root_link.is_symlink() or root_link.exists():
    if root_link.is_symlink() or root_link.is_file():
        root_link.unlink()
    else:
        shutil.rmtree(root_link)
try:
    root_link.symlink_to(STAGE)
except Exception:
    pass

CHUNK = 8 * 1024 * 1024
manifest = {{}}
for tag, src in [("latest", latest_src), ("best_val", best_src), ("ema", ema_src)]:
    if not src.is_file():
        continue
    snap = STAGE / f"{{tag}}_full{{src.suffix}}"
    shutil.copyfile(src, snap)
    sc_src = src.with_suffix(".meta.json")
    if src.suffix == ".safetensors" and sc_src.is_file():
        shutil.copyfile(sc_src, snap.with_suffix(".meta.json"))
    hdr = load_checkpoint_header(snap)
    upd = int(hdr.get("updates", hdr.get("update", -1)))
    del hdr
    if snap.with_suffix(".meta.json").is_file():
        snap.with_suffix(".meta.json").unlink()
    raw_bytes = snap.read_bytes()
    snap.unlink()
    full_sha = hashlib.sha256(raw_bytes).hexdigest()
    comp = zlib.compress(raw_bytes, 1)
    del raw_bytes
    chunks = []
    for idx, off in enumerate(range(0, len(comp), CHUNK)):
        part = comp[off : off + CHUNK]
        cname = f"{{tag}}_{{idx:03d}}.z"
        (STAGE / cname).write_bytes(part)
        chunks.append((cname, len(part), hashlib.sha256(part).hexdigest()))
    manifest[tag] = {{
        "update": upd,
        "ext": src.suffix or ".safetensors",
        "raw_size": int(src.stat().st_size),
        "comp_size": len(comp),
        "sha256": full_sha,
        "chunks": chunks,
    }}
print("MANIFEST_JSON:" + json.dumps(manifest))
"""
    t0 = time.perf_counter()
    out_txt = conn["exec"](prep_code, timeout_sec=150)
    lines_m = [ln for ln in out_txt.splitlines() if "MANIFEST_JSON:" in ln]
    if not lines_m:
        print("PREP_OUTPUT_RAW:", out_txt, flush=True)
        return 1
    manifest = json.loads(lines_m[-1].split("MANIFEST_JSON:", 1)[1])
    print(
        f"Prepared compressed chunks in {time.perf_counter()-t0:.1f}s:",
        {k: f"u={v['update']} ({v['comp_size']/1048576:.1f} MiB compressed)" for k, v in manifest.items()},
        flush=True,
    )

    http = conn["http"]
    base_url = conn["base_url"]
    headers = conn["headers"]
    params = conn["params"]

    def _fetch_chunk(item):
        cname, exp_len, exp_sha = item
        urls = [
            f"{base_url}/api/contents/content/crrl_dl_stage/{cname}",
            f"{base_url}/api/contents/crrl_dl_stage/{cname}",
        ]
        for attempt in range(5):
            for u_try in urls:
                try:
                    r = http.get(
                        u_try,
                        headers=headers,
                        params={**params, "content": "1", "format": "base64"},
                        timeout=45,
                    )
                    if r.status_code == 404:
                        continue
                    r.raise_for_status()
                    raw = base64.b64decode(r.json()["content"])
                    if len(raw) != exp_len or hashlib.sha256(raw).hexdigest() != exp_sha:
                        raise ValueError(f"Chunk integrity mismatch: {cname}")
                    return raw
                except Exception:
                    if attempt == 4 and u_try == urls[-1]:
                        raise
            time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"Failed to fetch chunk {cname}")

    saved_paths = {}
    for tag, meta in manifest.items():
        ext = meta.get("ext", ".safetensors")
        dst = out_dir / f"actor_{tag}_u{meta['update']:04d}{ext}"
        alias_stem = "actor_best_val" if tag == "best_val" else ("actor_ema" if tag == "ema" else "actor_latest")
        alias = out_dir / f"{alias_stem}{ext}"
        if dst.is_file() and dst.stat().st_size == meta["raw_size"]:
            if hashlib.sha256(dst.read_bytes()).hexdigest() == meta["sha256"]:
                if not alias.is_file() or alias.stat().st_size != meta["raw_size"]:
                    _link_or_copy(dst, alias)
                print(f"ALREADY_UP_TO_DATE [{tag}] u={meta['update']} -> {alias}", flush=True)
                saved_paths[tag] = {
                    "path": str(alias),
                    "versioned_path": str(dst),
                    "update": meta["update"],
                    "sha256": meta["sha256"],
                }
                continue
        t_dl = time.perf_counter()
        with ThreadPoolExecutor(max_workers=int(args.streams)) as pool:
            parts = list(pool.map(_fetch_chunk, meta["chunks"]))
        comp_bytes = b"".join(parts)
        del parts
        raw_bytes = zlib.decompress(comp_bytes)
        del comp_bytes
        if hashlib.sha256(raw_bytes).hexdigest() != meta["sha256"]:
            raise RuntimeError(f"Full SHA256 mismatch for {tag}")
        dst = out_dir / f"actor_{tag}_u{meta['update']:04d}{ext}"
        alias_stem = "actor_best_val" if tag == "best_val" else ("actor_ema" if tag == "ema" else "actor_latest")
        alias = out_dir / f"{alias_stem}{ext}"
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_bytes(raw_bytes)
        del raw_bytes
        tmp.replace(dst)
        _link_or_copy(dst, alias)
        dt = time.perf_counter() - t_dl
        mb = meta["raw_size"] / 1048576.0
        print(
            f"DOWNLOADED [{tag}] u={meta['update']}: {mb:.1f} MiB in {dt:.1f}s "
            f"({mb/max(0.1,dt):.1f} MiB/s) -> {alias} (SHA256={meta['sha256'][:16]})",
            flush=True,
        )
        saved_paths[tag] = {
            "path": str(alias),
            "versioned_path": str(dst),
            "update": meta["update"],
            "sha256": meta["sha256"],
        }

    conn["exec"](
        "import shutil, pathlib; shutil.rmtree('/content/crrl_dl_stage', ignore_errors=True); "
        "p=pathlib.Path('/crrl_dl_stage'); p.unlink() if p.is_symlink() else shutil.rmtree(p, ignore_errors=True)",
        timeout_sec=20,
    )
    (out_dir / "manifest.json").write_text(json.dumps(saved_paths, indent=2), encoding="utf-8")
    print("ALL_DOWNLOADS_VERIFIED_OK", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=DEFAULT_RUN_NAME, help="Training run directory name on Colab/Drive")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Send kernel keepalive and print GPU, recent updates, validations, and Drive status")

    p_watch = sub.add_parser("watch", help="Loop keepalive + status poll at a fixed interval")
    p_watch.add_argument("--interval", type=int, default=900, help="Seconds between keepalive polls (default: 900)")

    p_exec = sub.add_parser("exec", help="Execute a local Python script file on the existing Colab kernel")
    p_exec.add_argument("script", type=Path)
    p_exec.add_argument("--timeout", type=int, default=90)

    sub.add_parser("start", help="Start cr_train_pipeline.py worker on Colab")
    sub.add_parser("stop", help="Request graceful checkpoint-safe stop on Colab")
    sub.add_parser("restart", help="Gracefully stop and restart cr_train_pipeline.py worker on Colab")
    restore = sub.add_parser(
        "restore-and-start",
        help="Restore latest Drive checkpoint/opponents/code to /content SSD (auto-adapting G4/A100/L4/T4 VRAM) and start training",
    )
    restore.add_argument("--control-config", help="Colab path to the original v3b pipeline JSON for the hist45 experiment")

    p_dl = sub.add_parser("download-actors", help="Download & SHA256-verify actor_latest.pt and actor_best_val.pt")
    p_dl.add_argument("--out", type=Path, default=Path("artifacts/g4_heavy_mcts"))
    p_dl.add_argument("--streams", type=int, default=16)
    return p


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    args = build_parser().parse_args(argv)
    if args.cmd == "status":
        rc = cmd_status(args)
    elif args.cmd == "watch":
        rc = cmd_watch(args)
    elif args.cmd == "exec":
        rc = cmd_exec(args)
    elif args.cmd in ("start", "stop", "restart"):
        rc = cmd_pipeline_ctl(args, args.cmd)
    elif args.cmd == "restore-and-start":
        rc = cmd_restore_and_start(args)
    elif args.cmd == "download-actors":
        rc = cmd_download_actors(args)
    else:
        raise ValueError(f"Unhandled subcommand {args.cmd}")
    os._exit(rc)


if __name__ == "__main__":
    main()
