# Clash Royale RL Lab (`cr_rl`)

> **跨电脑日常开发、Colab G4/A100 训练运维与本地 MuMu 私服实战指南**：详见 [docs/COLAB_G4_AND_LOCAL_PLAY_GUIDE.md](docs/COLAB_G4_AND_LOCAL_PLAY_GUIDE.md)、大规模饱和 BC 与 44.3M 异构动态联盟实验报告 [docs/EXPERIMENT_REPORT_MASSIVE_BC_SATURATION_AND_44M_DYNAMIC_LEAGUE_20261211.md](docs/EXPERIMENT_REPORT_MASSIVE_BC_SATURATION_AND_44M_DYNAMIC_LEAGUE_20261211.md) 及三阶段盲测总报告 [docs/NEXT_GEN_RL_FINAL_REPORT_20261211.md](docs/NEXT_GEN_RL_FINAL_REPORT_20261211.md)。

An end-to-end, multi-deck Clash Royale reinforcement learning system spanning **massive direct human behavioral cloning (`364,881` games / `10.90 TB` dense-equivalent tensors) → explicit-state v3 recurrent Actor-Critic (`ClosedLoopMacroHead` + FP32 `PlacementAdapter`) → AlphaStar-style 3-role heterogeneous dynamic league PPO → real-time zero-injection Sim2Real deployment & live Replay-Start flywheel**.

---

## Verified Milestones & Benchmark Summary (2026-12-14)

### 1. Massive Direct Human BC Saturation (`0 / 612` Holdout Overlap)
Trained on `778` Zstd-compressed direct state-action tensor shards (`364,881` quality-filtered 1v1 human matches, `crrl-model-direct-bc-v2`, verified zero overlap against all `612` games across `v1/v2/v3/v4` evaluation suites) until true validation-loss plateau:

| Model Tier | Parameters | Trunk Config (Preserving `4L×256d` Entity Encoder) | Training Volume | Best `val_loss` | Locked `Blind Holdout v4` (`128g` / `1,024` CRN Takeovers) | Unseen Human Decks (`Blind v4`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `Old_187M_Human_BC` (legacy small-corpus BC) | `187.22M` | `4L×256d` Entity + `8L×1280w` Temporal | Legacy baseline | — | `38.28%` `[35.55%, 41.06%]` | `40.28%` |
| `Hist_187M_u2080` (strongest prior `187M` PPO) | `187.22M` | `4L×256d` Entity + `8L×1280w` Temporal | `2,080` PPO updates | — | `60.35%` `[57.67%, 62.94%]` | `62.73%` |
| **`Saturated_18M_BC`** (specialist Exploiter base) | **`18.29M`** | `2L×128d` Entity + `4L×384w` Temporal | `4.02` epochs (`1.44B` frames) | **`2.9376`** | **`70.46%`** `[67.43%, 73.49%]` | **`74.61%`** |
| **`Saturated_44M_BC`** (production Main base) | **`44.30M`** | `4L×256d` Entity + `6L×640w` Temporal | `3.78` epochs (`1.36B` frames) | **`2.8831`** | **`77.93%`** `[75.10%, 80.81%]` (`+17.58pp` vs `187M u2080`) | **`80.02%`** |

### 2. 44.30M 3-Role Dynamic Heterogeneous League & Long-Run PPO (`u=6 → u=70 → u=454 / u=486`)
Starting from `Saturated_44M_BC` + aligned `184.4M` **`E4` 4-head MSE Independent Critic** (`GAE λ = 0.995`, online calibration slope `0.928–0.935`), `anchor_kl_coef = 0.025`, calibrated `8-tick` (`0.4–0.8 s`) deployment action-delay simulation, and `20%–35%` Human/Live Replay-Start takeovers (`125.2M` effective learner samples / `217k` league episodes through Cycle 13 `u=486`):

| League Milestone | `FixedPool-4` (`512g` Paired) | `val_58g` Takeover | `heldout_v1_59g` | `blind_v2_dev_64g` | `blind_v3_hist_ref_128g` | Unseen Human Decks (`4`-Suite Range) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `u=6` (`Saturated_44M_BC` init) | `84.47%` | `78.71%` | `76.22%` | `75.88%` | `75.15%` | `76.4% – 80.0%` |
| `u=70` (64u League entry gate; `Blind v4` = **`86.82%`**) | `94.34%` | `88.18%` | `88.18%` | `86.52%` | `86.04%` | `86.5% – 89.3%` (`Blind v4`: **`89.27%`**) |
| `u=262` (Cycle 6 long-run) | `96.58%` | `90.14%` | `89.84%` | `90.92%` | `89.40%` | `89.20% – 91.79%` |
| `u=390` (Cycle 10, post `0.4–0.8s` delay alignment) | `97.75%` | `91.02%` | `92.29%` | `90.43%` | `90.48%` | `89.94% – 92.28%` |
| **`u=454` (Cycle 12 milestone eval)** | **`99.41%`** (`100%` vs `Human_BC`, `99.22%` / `0L` vs `187M u2080`) | **`96.00%`** | **`95.61%`** | **`93.46%`** | **`93.31%`** | **`93.34% – 97.25%`** |

- **Self-History Ladder Progression (`u=454`, `3 × 96` symmetric games)**:
  - **`84.38%`** `[78.12%, 90.62%]` vs `u=70` origin, **`72.92%`** `[64.58%, 80.74%]` vs `u=390` (`-64u`), and **`63.02%`** `[53.12%, 72.40%]` vs `u=422` (`-32u`), confirming sustained transitive improvement rather than cyclic drift.
- **Pressure-Triggered `18.29M → 44.30M` Heterogeneous Exploiter Spawning**:
  - Early cycles (`u=6 → u=70`) validated non-transitive cycle closure across an **`11 × 11` Cross-Payoff Matrix (`10,560` symmetric games)** (`18.29M` archetype Main Exploiters & `44.30M` League Exploiters initially beat target Main at `51.56%–64.58%`, then `DYN_LEAGUE_u70` countered all four at `54.69%–71.88%`).
  - Late-stage cycles (`u=390 → u=486`) upgrade micro-archetype Main Exploiters to **`44.30M`** with `< 32%` difficulty curriculum bridging and `22u` Tactical RND step-off, dynamically admitting `MainExp_c11_heavy_beatdown` (vs `u=422`), `MainExp_c12_air_assault` (vs `u=454`), and `MainExp_c13_control_siege` (`+26.6pp` vs `u=486`) while keeping PFSP monopoly-free (`max_single_exploiter_subpool_share = 34.22%`, `98.99%` specialist-deck compliance).
- **Blackwell `G4` (`RTX PRO 6000 96 GiB`, `48` vCPU) Throughput**:
  - `Turbo_TF32` + sparse PLAY-only placement decoding sustains **`2,600–3,125` valid learner samples/s** (`~93–115 s/update` as league pool grows, `2.08×` faster than legacy `187M` training).

### 3. Real-Time Sim2Real Live Deployment & Flywheel (`213+` Live Matches, 2026-12-13 / 2026-12-14)
Evaluated continuously on a private-server Android client (`MuMu 12`, `9:16` proportional touch scaling `900x1600 → 540x960`, `pure_factorized_sample`, `head_temperature=1.0`, `tile_temperature=0.0`, `enable_abilities=true`, single-load CUDA Graph inference `5–32 ms`, read-only memory snapshot `~11–24 ms`, persistent native touch transport):

| Live Checkpoint | Completed Matches | Win–Loss Record | Live Win Rate | Crown Score (Net) | Key Sim2Real Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `actor_u000262.safetensors` | `68` | `54W - 14L` | `79.41%` | `124 : 39` (`+85`) | Baseline closed-loop live rollout & initial `live_loss` flywheel feed |
| `actor_u000358.safetensors` | `29` | `19W - 10L` | `65.52%` | `48 : 24` (`+24`) | Pre-`action_delay` unit fix; enabled live Hero Giant ability (`72.7%` WR over final `11g`) |
| **`actor_u000390.safetensors`** | **`37`** | **`32W - 5L`** | **`86.49%`** | **`69 : 22` (`+47`)** | Post `0.4–0.8s` `8-tick` delay alignment + first live flywheel shards ingested |
| **`actor_u000422.safetensors`** | **`65`** | **`52W - 13L`** | **`80.00%`** | **`127 : 34` (`+93`)** | Sustained `3.5h` unattended high-trophy climb (`+1.43` net crowns/game, `3.74:1` crown ratio) |
| **`actor_u000486.safetensors`** | **`14+`** *(active)* | **`12W - 2L`** | **`85.71%`** | **`26 : 8` (`+18`)** | Cycle 13 Main checkpoint currently running unattended overnight |
| **Cumulative Total** | **`213`** | **`169W - 44L`** | **`79.34%`** | **`394 : 127` (`+267`)** | Continuous climb across multiple Trophy Road arenas, zero mid-battle crashes |

- **Champion / Hero Active Ability Execution**: Verified live Hero Giant active skill (`action 2305`) gating from native memory (`state == 2` at `≥ 2.0` elixir) with proportional 9:16 coordinate scaling and server-side state/charge confirmation (`state: 2 → 7, charges: 1 → 0`).
- **Unattended 24/7 Flywheel Loop**: Automatic Trophy Road milestone dismissal, dynamic local loopback ADB port matching (`127.0.0.1:*`), pre-surrender active-prefix salvaging ([scripts/build_live_replay_starts.py](scripts/build_live_replay_starts.py)), and 25-minute incremental trajectory syncing into cloud `ReplayStartPool` (`live_prob = 35%`).

---

## Architecture Overview (`v3` / `8-tick` / `.safetensors`)

1. **Simulator Backend**: Pinned [crforge](https://github.com/voonhous/crforge) (`16.635.3` game tables, `50 ms` physics tick, `decision_ticks = 8` / `0.4 s` decision grid, native `VectorBattle` stepping, `set_hand_order` exact replay takeover, and `fork_from_lane` zero-copy MCTS state cloning).
2. **Explicit-State Actor (`StateActorCritic`, `44.30M` Main / `18.29M` Specialist)**:
   - **Observation Adapter (`SchemaV4`)**: `224`-dim structured match/elixir/cycle/ability/enemy-play header + up to `200 × 34`-dim entity tokens with `dynamic4` entity pooling (`4L × 256d` Transformer entity encoder).
   - **Hybrid Causal Temporal Trunk**: `6L × 640w` (`10` query heads / `2` KV heads) recurrent KDA + GQA memory (`128`-step window, streaming single-step CUDA Graph cache for `< 35 ms` live inference and full-episode BPTT for PPO).
   - **Factorized Action Readouts (`2,307` actions = `WAIT` + `4 × 576` tiles + `2` champion abilities)**:
     - **`ClosedLoopMacroHead`**: Joint entity cross-attention + `32×18` spatial conv macro head producing calibrated `[WAIT, slot0..3, ability0..1]` logits with `reserve_to_wait` unaffordable-card probability folding.
     - **FP32 `PlacementAdapter` (`card_prior_cnn_001`)**: `4 × 576` tile cross-attention + `64`-channel bilinear-scattered entity spatial residual CNN + per-card spatial prior, with sparse PLAY-only evaluation during rollouts.
3. **Independent Multi-Task Critic (`E4` / V18 Frozen-Encoder + Multi-Head Value)**:
   - Decoupled optimizer and GAE (`γ = 0.9995`, `λ = 0.995`, ~26–40s credit horizon covering full backline Sparky/Giant push cycles) + ExactConserved elixir-bar & board-troop potential shaping (`army_elixir.py`).
4. **Safe Serialization (`crrl_safetensors_v1`)**:
   - All production Actor exports and full PPO/League resume checkpoints use [src/cr_rl/checkpoint_io.py](src/cr_rl/checkpoint_io.py) `.safetensors` with embedded JSON schema/architecture metadata (legacy `.pt` checkpoints remain backward-compatible for loading).

---

## Quick Start

### 1. Linux / Cloud GPU Bootstrap (`G4` / `A100` / `L4`)

Install Java 21, Git, and `uv`, then build the pinned CrForge native/JVM simulator and fetch `16.635.3` tables:

```bash
sudo apt-get update && sudo apt-get install -y openjdk-21-jdk-headless git
python3 -m pip install uv
bash scripts/bootstrap_linux.sh
uv run python -m cr_rl.cli doctor
uv run pytest
```

#### Massive Direct BC Saturation (`44.30M` / `18.29M`)
```bash
uv run python scripts/train_massive_44m_bc.py \
  --shards-dir /content/direct_bc_shards \
  --tier medium_44m \
  --device cuda:0 \
  --out artifacts/massive_44m_bc
```

#### 3-Role Dynamic Heterogeneous League PPO (`Main 44.30M` + `18.29M / 44.30M` Exploiters)
```bash
uv run python scripts/run_dynamic_heterogeneous_league.py run-dynamic-league \
  --init-checkpoint artifacts/ppo_44m_e4_aligned_u000006.safetensors \
  --bc-anchor artifacts/best_44m_bc_actor.safetensors \
  --replay-starts-dir datasets/human_replay_starts_8tick \
  --replay-start-prob 0.20 \
  --out artifacts/dyn_league_44m
```

#### Standard Self-Play PPO Resume (`train_selfplay.py`)
```bash
uv run python scripts/train_selfplay.py --v3 --role-league \
  --resume artifacts/run/ppo_latest.safetensors \
  --bc-anchor artifacts/best_44m_bc_actor.safetensors \
  --decks configs/decks_all51.yaml \
  --device cuda:0 --critic-device cuda:0 --opponent-device cuda:0 \
  --full-episode-bptt --updates 200 --out artifacts/run
```

### 2. Windows + MuMu Real-Time Private-Server Play & Flywheel

Ensure `%USERPROFILE%\.crforge\tables\16.635.3` exists and MuMu 12 (`9:16` portrait, e.g. `900x1600` or `540x960`, root ADB enabled) is running the private-server client:

```powershell
# Persistent single-load GPU mode (-Matches 0 = unlimited battles, <0.1s inter-battle reset):
# Note: Model weights (.safetensors) are stored out-of-tree and intentionally excluded from Git.
.\scripts\start_nulls_policy.ps1 `
  -Checkpoint "F:\IDM Download\actor_u000486.safetensors" `
  -AdbExecutable "E:\Program Files\Netease\MuMu\nx_main\adb.exe" `
  -Serial 127.0.0.1:16417 `
  -SelectionMode pure_factorized_sample `
  -TileTemperature 0.0 `
  -HeadTemperature 1.0 `
  -ReserveToWait `
  -EnableAbilities `
  -AutoBattle `
  -NoResultPrompt `
  -Matches 0
```

Convert recorded `artifacts/nulls_live/play_*` sessions into CrForge-verified 8-tick `ReplayStartPool` shards (`live_loss` + `live_win`):

```powershell
python scripts/build_live_replay_starts.py `
  --live-root artifacts/nulls_live `
  --out artifacts/live_replay_starts_v1 `
  --zip-out artifacts/live_replay_starts_v1.zip
```

### 3. macOS Local Development & Smoke Checks

```bash
./scripts/bootstrap_macos.sh
uv run python -m cr_rl.cli doctor
uv run python -m cr_rl.cli smoke --episodes 4
uv run pytest
```

---

## Repository Map

- `src/cr_rl/models/`: `StateActorCritic` (`state_policy.py`), hybrid KDA/GQA recurrent trunk (`state_temporal.py`), `ClosedLoopMacroHead`, FP32 `PlacementAdapter` (`learned_placement.py`), multi-task Critic (`critic_multitask.py`), and tier downsizing (`actor_downsizing.py`).
- `src/cr_rl/training/`: Persistent v3 self-play (`state_selfplay.py`), separate Actor/Critic PPO (`state_ppo.py`, `separate.py`), ExactConserved elixir shaping (`army_elixir.py`, `rewards.py`), `ReplayStartPool` (`replay_starts.py`), Tactical RND (`tactical_rnd.py`), parallel MCTS distillation (`test_time_search.py`, `lookahead_distiller.py`, `macro_card_search.py`), and `.safetensors` persistence (`persistence.py`).
- `src/cr_rl/opponents/`: PFSP & anti-monopoly heterogeneous role sampling (`role_sampling.py`, `league.py`).
- `src/cr_rl/client/`: Read-only ADB memory snapshot reader (`nulls_reader.py`, `persistent_memory.py`), `SchemaV4` live adapter (`schema_adapter.py`), persistent native touch bridge (`persistent_touch.py`, `adb_actions.py`), lobby/result automation (`menu_navigation.py`), and action selection (`action_selection.py`).
- `src/cr_rl/checkpoint_io.py`: Unified `crrl_safetensors_v1` loader/exporter with legacy `.pt` fallback.
- `scripts/`: Reproducible training, dynamic league orchestration (`run_dynamic_heterogeneous_league.py`), massive BC (`train_massive_44m_bc.py`), locked holdout evaluation (`run_final_blind_holdout_v3_eval.py`, `eval_tier2_human_takeover_and_unseen_decks.py`), live controller (`run_nulls_policy.py`, `start_nulls_policy.ps1`), and live replay-start builder (`build_live_replay_starts.py`).
- `docs/`: Architecture specs, operational runbooks, and locked benchmark JSON/Markdown reports (`docs/benchmark_results_20261211/`).
- `tests/`: Unit and integration suites covering schema parity, causal memory, factorized action likelihoods, dynamic league gates, anti-leakage splits, and live client reconciliation.

---

## Engineering & Safety Boundaries

- **Zero Binary Bloat / Weight Exclusion Policy**: Model weights (`*.safetensors` / `*.pt` / `*.ckpt`), replay datasets (`datasets/`), credentials, and local `artifacts/` recordings are strictly git-ignored and stored out-of-tree / in external cloud storage so the Git repository remains pure code and lightweight benchmark metadata.
- **Strict Holdout Isolation**: Locked evaluation sets (`Blind Holdout v3` / `v4`) are hash-audited (`0 / 612` overlap) against all BC and Replay-Start training shards.
- **Read-Only Live Client Boundary**: The private-server live harness reads process memory strictly read-only and dispatches standard Android screen taps on an explicitly calibrated emulator; it never writes game memory, injects code, or interacts with official production servers.
