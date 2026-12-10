#!/usr/bin/env python3
"""Continuous resilient background poller for a 2nd concurrent Colab GPU instance (STRICTLY G4 or A100 ONLY).

- Never touches the primary running G4 (`gpu-g4-s-use5a0-xea8ygfvx7wh`).
- Never requests L4, T4, H100, or CPU.
- Continuously polls (`G4` -> `A100 --high-mem` -> `A100` standard) every 45s (unbounded until grabbed,
  surviving any transient SSL/network blips) and exits with code 0 the instant a 2nd G4 or A100 is live
  so the agent wakes up immediately to launch parallel experiments.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

PRIMARY_EP = "gpu-g4-s-use5a0-xea8ygfvx7wh"
COLAB_BIN = "/Users/Regenin/.local/share/uv/tools/google-colab-cli/bin/colab"


def _list_endpoints() -> list[tuple[str, str]]:
    from colab_cli.common import state

    out = []
    for a in state.client.list_assignments():
        acc = getattr(a.accelerator, "value", str(a.accelerator)).upper()
        out.append((str(a.endpoint), acc))
    return out


def main() -> int:
    env = dict(os.environ)
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"

    specs = [
        ("G4", [COLAB_BIN, "new", "-s", "cr-gpu2", "--gpu", "G4"]),
        ("A100-HighMem", [COLAB_BIN, "new", "-s", "cr-gpu2", "--gpu", "A100", "--high-mem"]),
        ("A100-Std", [COLAB_BIN, "new", "-s", "cr-gpu2", "--gpu", "A100"]),
    ]

    rnd = 0
    while True:
        rnd += 1
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            eps = _list_endpoints()
            extras = [(ep, acc) for ep, acc in eps if ep != PRIMARY_EP]
            if extras:
                ep2, acc2 = extras[0]
                print(f"[{ts}] [round {rnd}] SECOND_INSTANCE_READY: endpoint={ep2} accelerator={acc2}", flush=True)
                return 0
        except Exception as exc:
            print(f"[{ts}] [round {rnd}] list_assignments transient warning: {exc}", flush=True)
            time.sleep(15.0)
            continue

        print(f"[{ts}] Round {rnd}: polling G4 -> A100...", flush=True)
        for label, cmd in specs:
            try:
                r = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=90)
                if r.returncode == 0:
                    eps_now = _list_endpoints()
                    extras_now = [(ep, acc) for ep, acc in eps_now if ep != PRIMARY_EP]
                    print(f"[{ts}] ALLOCATED {label}! Active assignments: {eps_now}", flush=True)
                    if extras_now:
                        return 0
                else:
                    msg = (r.stdout + "\n" + r.stderr).strip().splitlines()[-1:]
                    print(f"  - {label}: {msg[0] if msg else '503 unavailable'}", flush=True)
            except Exception as exc:
                print(f"  - {label} transient error: {exc}", flush=True)

        time.sleep(45.0)


if __name__ == "__main__":
    raise SystemExit(main())
