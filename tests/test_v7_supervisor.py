import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

from cr_rl.training import fast_publication


def test_v7_supervisor_promotion_and_idempotent_resume(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(flock=lambda *_: None, LOCK_EX=2, LOCK_NB=4))
    path = Path(__file__).resolve().parents[1] / "scripts/run_g4_v7_fp32id_mmd_ema.py"
    spec = importlib.util.spec_from_file_location("v7_supervisor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    run, drive = tmp_path / "run", tmp_path / "drive"
    run.mkdir()
    drive.mkdir()
    monkeypatch.setattr(module, "RUN", run)
    monkeypatch.setattr(module, "DRIVE", drive)
    published = []
    monkeypatch.setattr(fast_publication, "publish_snapshot", lambda _, dest, n: published.append((dest.name, n)))
    (run / "ppo_latest.pt").touch()
    module.write(run / "opponent_pool.json", {})

    def score(n, a, hero, blind):
        module.write(
            run / f"full_eval/update_{n:06d}/scores.json",
            dict(
                update=n,
                panel_a={"combined": {"points": a}},
                panel_b={"combined": {"points": hero}},
                blind_v1_u124={"points": blind},
            ),
        )

    score(100, 113, 56, 41)
    module.supervise(100)
    assert ("champion", 100) in published
    assert module.read(drive / "decision.json")["champion"] is True

    score(120, 88, 45, 30)
    module.supervise(140)
    assert module.read(drive / "decision.json")["stop_reason"] == "degraded_or_stalled"
    assert not (run / "full_eval/update_000140/decision.json").exists()
