# Clash Royale RL Lab (`cr_rl`)

> **跨电脑日常开发、Colab G4/A100 训练运维与本地 MuMu 私服实战指南**：详见 [docs/COLAB_G4_AND_LOCAL_PLAY_GUIDE.md](docs/COLAB_G4_AND_LOCAL_PLAY_GUIDE.md)、大规模饱和 BC 与 44.3M 异构动态联盟实验报告 [docs/EXPERIMENT_REPORT_MASSIVE_BC_SATURATION_AND_44M_DYNAMIC_LEAGUE_20261211.md](docs/EXPERIMENT_REPORT_MASSIVE_BC_SATURATION_AND_44M_DYNAMIC_LEAGUE_20261211.md) 及三阶段盲测总报告 [docs/NEXT_GEN_RL_FINAL_REPORT_20261211.md](docs/NEXT_GEN_RL_FINAL_REPORT_20261211.md)。

An end-to-end, multi-deck Clash Royale reinforcement learning system spanning **massive direct human behavioral cloning (`364,881` games / `10.90 TB` dense-equivalent tensors) → explicit-state v3 recurrent Actor-Critic (`ClosedLoopMacroHead` + FP32 `PlacementAdapter`) → AlphaStar-style 3-role heterogeneous dynamic league PPO → real-time zero-injection Sim2Real deployment & live Replay-Start flywheel**.

---

## Verified Milestones & Benchmark Summary (2026-12-13)

### 1. Massive Direct Human BC Saturation (`0 / 612` Holdout Overlap)
Trained on `778` Zstd-compressed direct state-action tensor shards (`364,881` quality-filtered 1v1 human matches, `crrl-model-direct-bc-v2`, verified zero overlap against all `612` games across `v1/v2/v3/v4` evaluation suites) until true validation-loss plateau:

| Model Tier | Parameters | Trunk Config (Preserving `4L×256d` Entity Encoder) | Training Volume | Best `val_loss` | Locked `Blind Holdout v4` (`128g` / `1,024` CRN Takeovers) | Unseen Human Decks (`Blind v4`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `Old_187M_Human_BC` (legacy small-corpus BC) | `187.22M` | `4L×256d` Entity + `8L×1280w` Temporal | Legacy baseline | — | `38.28%` `[35.55%, 41.06%]` | `40.28%` |
| `Hist_187M_u2080` (strongest prior `187M` PPO) | `187.22M` | `4L×256d` Entity + `8L×1280w` Temporal | `2,080` PPO updates | — | `60.35%` `[57.67%, 62.94%]` | `62.73%` |
| **`Saturated_18M_BC`** (specialist Exploiter base) | **`18.29M`** | `2L×128d` Entity + `4L×384w` Temporal | `4.02` epochs (`1.44B` frames) | **`2.9376`** | **`70.46%`** `[67.43%, 73.49%]` | **`74.61%`** |
| **`Saturated_44M_BC`** (production Main base) | **`44.30M`** | `4L×256d` Entity + `6L×640w` Temporal | `3.78` epochs (`1.36B` frames) | **`2.8831`** | **`77.93%`** `[75.10%, 80.81%]` (`+17.58pp` vs `187M u2080`) | **`80.02%`** |

### 2. 44.30M 3-Role Dynamic Heterogeneous League & PPO (`u=6 → u=70 → u=262+`)
Starting from `Saturated_44M_BC` + aligned `184.4M` **`E4` 4-head MSE Independent Critic** (`GAE λ = 0.995`, online calibration slope `0.928–0.935`), `anchor_kl_coef = 0.025`, and `20%–35%` Human/Live Replay-Start takeovers:

- **Monotonic Multi-Suite Gains (`u=6 → u=38 → u=70`)**:
  - **`FixedPool-4` (`512` paired games)**: `84.47% → 90.92% → 94.34%` (`98.44%` with zero losses vs `Human_BC`, `93.36%` vs `187M u2080`).
  - **4 Development Human Takeover Suites** (`val_58g` / `heldout_v1_59g` / `blind_v2_dev_64g` / `blind_v3_hist_ref_128g`): climb monotonically to **`88.18%` / `88.18%` / `86.52%` / `85.99%`** (`+9.47pp` to `+11.96pp` over `u=6`, `P(>0) = 1.000` on all four).
  - **Single-Shot Locked `Blind Holdout v4` (`128` games)**: **`86.82%`** (`DYN_LEAGUE_u70`, unseen decks **`89.27%`**) and **`87.74%`** (`PLAIN_PPO_u70`, unseen decks **`89.89%`**), `+8.89pp` to `+9.81pp` above `Saturated_44M_BC` (`P = 1.000`).
- **Heterogeneous Exploiter Pressure & Non-Transitive Cycle Closure**:
  - `18.29M` archetype-bound **Main Exploiters** (`heavy_beatdown`, `air_assault`, `macro_collector`, `fast_cycle`, `control_siege`) and `44.30M` **League Exploiters** train with short high-plasticity bursts (`12–14u`, `lr = 1.5e-5`, `anchor_kl = 0.0015`, early `4%` Tactical RND step-off) and enter the PFSP opponent pool (`max_single_exploiter_share = 0.50`, `99.91%` specialist-deck compliance) only after passing pure win-rate CRN admission gates.
  - Across the **`11 × 11` Cross-Payoff Matrix (`10,560` symmetric games)**, every admitted Exploiter initially beat its target Main snapshot (`51.56%–64.58%`), and **`DYN_LEAGUE_u70` subsequently countered all four (`54.69%–71.88%` Main win rate)**.
- **Blackwell `G4` (`RTX PRO 6000 96 GiB`, `48` vCPU) Throughput**:
  - `Turbo_TF32` + sparse PLAY-only placement decoding achieves **`2,750–3,125` valid learner samples/s** (`~93–105 s/update`, `2.08×` faster than legacy `187M` training).

### 3. Real-Time Sim2Real Live Deployment (`actor_u000262.safetensors`, 2026-12-13)
Evaluated live on a private-server Android client (`127.0.0.1:16417`, `pure_factorized_sample`, `head_temperature=1.0`, `tile_temperature=0.0`, single-load CUDA Graph inference `12–32 ms`, read-only memory snapshot `~11 ms`, persistent native touch transport):
- **Live Match Record**: **`21` consecutive completed matches → `18W - 3L - 0D` (`85.71%` win rate)**, zero disconnects/aborts.
- **Crown Differential**: **`42 : 11` crowns** (`+31` net, **`+1.48` net crowns/match**, **`9` three-crown victories**), **`98.4%`** server play confirmation rate (`362 / 368` proposals confirmed).
- **Multi-Card Spatial Planning**: Balanced deployment depth (`35.6%` backline `row 0..5` investments & corner Elixir Collectors, `19.8%` mid-board `row 6..11` defense, `31.5%` bridge `row 12..15` front-tank Giant combos ahead of backline Sparky, `13.0%` river-crossing `row 16..31` Rage/pressure).
- **Zero-Downtime Live Flywheel**: Completed live sessions (`live_loss` "真机错题本" + `live_win`) reconstruct into dual-seat 8-tick CrForge `ReplayStartPool` shards ([scripts/build_live_replay_starts.py](scripts/build_live_replay_starts.py)) and hot-reload into cloud league training (`live_prob = 35%`).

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
.\scripts\start_nulls_policy.ps1 `
  -Checkpoint "F:\IDM Download\actor_u000262.safetensors" `
  -AdbExecutable "E:\Program Files\Netease\MuMu\nx_main\adb.exe" `
  -Serial 127.0.0.1:16416 `
  -SelectionMode pure_factorized_sample `
  -TileTemperature 0.0 `
  -HeadTemperature 1.0 `
  -ReserveToWait `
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

- **Zero Binary Bloat / Leak Policy**: Model weights (`.safetensors` / `.pt`), replay datasets, credentials, and local `artifacts/` recordings are strictly excluded from Git.
- **Strict Holdout Isolation**: Locked evaluation sets (`Blind Holdout v3` / `v4`) are hash-audited (`0 / 612` overlap) against all BC and Replay-Start training shards.
- **Read-Only Live Client Boundary**: The private-server live harness reads process memory strictly read-only and dispatches standard Android screen taps on an explicitly calibrated emulator; it never writes game memory, injects code, or interacts with official production servers.
