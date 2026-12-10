#!/usr/bin/env python3
"""G4-First Resilient Colab GPU Poller (STRICTLY G4 and A100 ONLY; NEVER L4/T4/H100/CPU).

Modes:
  - `--slot 1`: Polls until `len(list_assignments()) >= 1`, then exits 0 immediately (waking agent!).
                Tries `G4` EXCLUSIVELY for `--g4-only-rounds` (default 20 rounds = ~10 min),
                only falling back to `G4 -> A100 --high-mem -> A100` if 0 GPUs after 10 min.
  - `--slot 2`: Waits until `len(list_assignments()) >= 1`, then polls for a 2nd concurrent GPU
                until `len(list_assignments()) >= 2` and exits 0 immediately.
                Tries `G4` EXCLUSIVELY for `--g4-only-rounds` (default 30 rounds = ~15 min after slot 1)
                before allowing `A100` fallback on slot 2.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time

COLAB_BIN = "/Users/Regenin/.local/share/uv/tools/google-colab-cli/bin/colab"


def _list_endpoints() -> list[tuple[str, str]]:
    from colab_cli.common import state

    out = []
    for a in state.client.list_assignments():
        acc = getattr(a.accelerator, "value", str(a.accelerator)).upper()
        out.append((str(a.endpoint), acc))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slot", type=int, choices=(1, 2), required=True)
    ap.add_argument("--g4-only-rounds", type=int, default=20)
    ap.add_argument("--strict-g4-only", action="store_true", help="NEVER fall back to A100; poll G4 exclusively forever.")
    ap.add_argument("--interval", type=float, default=30.0)
    args = ap.parse_args()

    sess = f"cr-gpu{args.slot}"
    env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES="0")

    rnd = 0
    while True:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            eps = _list_endpoints()
        except Exception as exc:
            print(f"[{ts}] [slot {args.slot}] list_assignments transient warning: {exc}", flush=True)
            time.sleep(15.0)
            continue

        if len(eps) >= args.slot:
            print(f"[{ts}] [slot {args.slot}] READY! Active assignments ({len(eps)}): {eps}", flush=True)
            return 0

        if args.slot == 2 and len(eps) < 1:
            # Let slot 1 grab the first GPU cleanly without racing two simultaneous assign RPCs
            time.sleep(10.0)
            continue

        rnd += 1
        specs = [("G4", [COLAB_BIN, "new", "-s", sess, "--gpu", "G4"])]
        if (not args.strict_g4_only) and rnd > args.g4_only_rounds:
            specs.extend([
                ("A100-HighMem", [COLAB_BIN, "new", "-s", sess, "--gpu", "A100", "--high-mem"]),
                ("A100-Std", [COLAB_BIN, "new", "-s", sess, "--gpu", "A100"]),
            ])

        mode_tag = "STRICT-G4-ONLY" if args.strict_g4_only else ("G4-ONLY" if rnd <= args.g4_only_rounds else "G4->A100")
        print(f"[{ts}] [slot {args.slot}] Round {rnd} ({mode_tag}): polling...", flush=True)
        for label, cmd in specs:
            try:
                r = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=90)
                if r.returncode == 0:
                    eps_now = _list_endpoints()
                    print(f"[{ts}] [slot {args.slot}] ALLOCATED {label}! Active: {eps_now}", flush=True)
                    if len(eps_now) >= args.slot:
                        return 0
                else:
                    msg = (r.stdout + "\n" + r.stderr).strip().splitlines()[-1:]
                    print(f"  - [slot {args.slot}] {label}: {msg[0] if msg else '503 unavailable'}", flush=True)
            except Exception as exc:
                print(f"  - [slot {args.slot}] {label} transient error: {exc}", flush=True)

        time.sleep(float(args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
