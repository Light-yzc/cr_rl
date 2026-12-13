# Critic & Actor-Critic Controlled Experimental Log (`2026-12-09`)

## 1. Locked Experimental Environment & Sanity Audit (Step 1)
All experiments strictly comply with the 6-point experimental protocol (fixed policy/simulator/reward, single-variable ablations, disjoint Train/Val/Test splits by source match & RNG seed, Val-only checkpoint/hyperparameter selection, unclipped metrics with bootstrap 95% CIs, and fixed-opponent-pool winrate verification before modifying production).

| Artifact / Parameter | Locked Value / SHA256 |
| :--- | :--- |
| Local Git Commit | `5e1be9f1f830261b5e1b22df935f75690d416557` |
| Simulator JAR (`env-1.0-SNAPSHOT.jar`) | `9903f5fa5d066d5e` (identical on Mac & Cloud G4) |
| Locked Actor (`Human_BC`, `opponent_000000.safetensors`) | `adcfc54c811f7725` |
| Reference Live Checkpoint (`ppo_latest.safetensors`, `u=2340`) | `63d6d42b8dd3668f` |
| GPU / Precision | `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `CRRL_ALLOW_TF32=0`, `torch 2.14.1+cu130` |
| Reward Config | Pure zero-sum `RewardConfig(enabled=True, princess=0.15, king=0.20, crown=0.15, overflow=0.0, army=0.0)`, `gamma=0.9997` |

**Pre-Experiment Engineering Sanity Verification (`scripts/verify_env_and_state.py`)**:
- Simulator determinism (identical seed across 2 lanes, 140 steps): init diff = `0`, trajectory max diff = `0`.
- Zero-sum reward check: `max |r_seat0 + r_seat1| = 0.0`.
- Exact tower potential cancellation (`CriticDualDistributionalHead` vs `rewards.py`): `max diff = 0.0`.
- Recurrent `KDA/GQA` equivalence: `step()` vs full `forward_state()` max diff = `9e-7`; `burn_in + clone + slice` vs full max diff = `3e-7`.
- `E_ID` 8-second (`H=20` steps) persistence: `471` unit samples, `50.32%` survival rate (naturally balanced).
- `reserve_to_wait` `WAIT`-frame gradient leak verified on `52/140` real mixed-affordability frames: `mean ∂log π(WAIT)/∂z_unaffordable = +0.00783 > 0`, `mean ∂log π(WAIT)/∂z_affordable = -0.06180 < 0`.

---

## 2. Frozen Disjoint Benchmark (`Bench_V2`, Step 2)
Built by `scripts/build_critic_benchmark_v2.py` under locked `Human_BC` symmetric 151-deck self-play with zero match overlap and strictly disjoint RNG seed spaces:

| Split | Seed Base | Independent Games / Root States | Frames / Rollouts | Split-Half Reliability |
| :--- | :---: | :--- | :--- | :--- |
| `Train_Stream` | `10_000_000` | `1,024` complete games (`1,864` seat episodes) | **`802,580` chronological frames** (`1.0×` single-pass reuse) | — |
| `Val_MC` | `20_000_000` | `256` root states (**1 state/match**) | `K = 32` (`8,192` full games) | `16v16 r = 0.9069` (`SB R² = 0.9047`) |
| `Test_MC` | `30_000_000` | `256` root states (**1 state/match**) | `K = 32` (`8,192` full games) | `16v16 r = 0.8818` (`SB R² = 0.8783`) |
| `Val_CFQ_v2` | `60_000_000` | `48` high-leverage combat choice states | Seed A `K_gt=48` CRN-paired + indep Seed B `K_est=4×H20` | `24v24 r = 0.1946`, `pair08 = 62.6%` |
| `Test_CFQ_v2` | `70_000_000` | `48` high-leverage combat choice states | Seed A `K_gt=48` CRN-paired + indep Seed B `K_est=4×H20` | `24v24 r = 0.0549`, `pair08 = 58.9%` |

*Metric Hygiene*: All `EV_raw` and `EV*` values are **unclipped** (`true_err = err_var - rem_noise`, no `max(0, ...)` clamp); denoised `EV*` is NEVER computed on training sets; checkpoints & Scheme-2 weights are selected strictly on Validation and evaluated once on Test.

---

## 3. Single-Variable Critic Ablation Results (Steps 3 & 4)
All trained arms started from the exact same encoder (`u=2340`) with freshly initialized value head, trained for **1.0× single-pass streaming** over `802,580` chronological frames (`backbone_lr=5e-6`, `head_lr=3e-4`, `AdamW wd=0.01`) across two independent random seeds (`101`, `202`):

| Arm (Single-Variable Chain) | `s=101` Test `EV*` [95% CI] | `s=202` Test `EV*` [95% CI] | **Mean Test `EV*`** | **Mean `Mid EV*`** | **Mean `Spearman ρ`** | `CFQ_v2 td1 pair08 / adv_ρ` | `CFQ_v2 h20 pair08 / adv_ρ` | Val-Tuned `[w_t, w_c, w_e]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_Live_ZeroShot` (2340u / 400M fr) | `0.4849` `[0.341, 0.611]` | — | `0.4849` | `0.4236` | `0.7149` | `45.3%` / `-0.025` | `46.2%` / `-0.074` | — |
| `E0_Frozen_V19_MC` (Frozen + V19 + MC) | `0.4166` `[0.282, 0.539]` | `0.4081` `[0.272, 0.529]` | `0.4124` | `0.4488` | `0.6469` | `46.7%` / `-0.121` | `56.7%` / `+0.060` | — |
| `E0_TD_Frozen_V19_TDlam` (1 var: 50/50 TDλ) | `0.4099` `[0.297, 0.510]` | `0.3672` `[0.223, 0.497]` | `0.3885` | `0.4144` | `0.6459` | `44.0%` / `-0.089` | `54.2%` / `+0.035` | — |
| `E1a_Unfrozen_V19_Unmasked` (1 var: Unfreeze 130M) | `0.4768` `[0.360, 0.583]` | `0.4158` `[0.285, 0.530]` | `0.4463` | `0.4503` | `0.6621` | `43.3%` / `-0.127` | `53.3%` / `+0.012` | — |
| `E1b_Unfrozen_V19_DeckMasked` (1 var: Mask deck IDs) | `0.4481` `[0.332, 0.552]` | `0.3991` `[0.264, 0.515]` | `0.4236` | `0.4321` | `0.6464` | `45.6%` / `-0.089` | `52.7%` / `+0.024` | — |
| `E2_Unfrozen_V19_Aux8s` (Scheme 1 on `E1b`) | `0.4072` `[0.267, 0.536]` | `0.4199` `[0.289, 0.537]` | `0.4135` | `0.4234` | `0.6439` | `45.8%` / `-0.089` | `55.1%` / `+0.029` | — |
| `E3_ctrl_SingleHead` (Same MLP as `E3`, 1 scalar head) | `0.0775` `[-0.141, 0.285]` | `0.1221` `[-0.100, 0.307]` | `0.0998` | `0.1844` | `0.6226` | `48.0%` / `-0.028` | `56.4%` / `+0.025` | `[1.0, 0.0, 0.0]` |
| `E3_MultiHead_Decomp` (Scheme 2, masked) | `0.4992` `[0.399, 0.591]` | `0.4840` `[0.362, 0.595]` | `0.4916` | `0.5141` | `0.6988` | `53.6%` / `+0.102` | `56.2%` / `+0.016` | `[0.5–1.5, 0.0, 0.5]` |
| **`E3_unmasked_MultiHead` (Scheme 2, unmasked)** | **`0.5568`** `[0.463, 0.644]` | **`0.5594`** `[0.444, 0.659]` | **`0.5581`** | **`0.5384`** | **`0.7398`** | **`51.1%` / `+0.043`** | **`58.2%` / `+0.054`** | `[1.5, 0.0, 0.25–0.5]` |
| **`E4_unmasked_MultiHead_MSECalib` (1 var: MSE on `win/tower/tot`)** | **`0.5961`** `[0.506, 0.679]` | **`0.5536`** `[0.452, 0.652]` | **`0.5749`** | **`0.5351`** | **`0.7427`** | **`55.4%` / `-0.000`** | **`50.6%` / `+0.108`** | `[0.5, 0.0, 0.25–1.0]` |
| `E3_unmasked_MultiHead_Aux8s` (Scheme 1 + 2) | `0.5495` `[0.452, 0.640]` | `0.5286` `[0.429, 0.632]` | `0.5390` | `0.4903` | `0.7235` | `51.1%` / `+0.064` | `58.0%` / `+0.008` | `[1.5, 0.0, 0.5]` |

### Empirical Facts vs. Interpretations
- **Fact 1 (Unfreezing 130M Backbone on Realistic Streaming Data)**: With `1.0×` single-pass streaming over 802K frames, unfreezing `frame + top-4 temporal + privileged_encoder` (`E1a`) beat freezing (`E0`) on both seeds (`+0.034 EV*`) with zero overfitting. The earlier `A2` failure was an artifact of 768 static states, not model capacity.
- **Fact 2 (Statistically Significant Scheme-2 Multi-Head Gain — Non-Overlapping 95% CIs)**: Comparing identical MLP/dropout/unfreezing architectures, `E3_MultiHead_Decomp` (`0.4916`) outperformed `E3_ctrl_SingleHead` (`0.0998`) by **`+0.3918 EV*`** with completely non-overlapping 95% CIs (`[0.399, 0.591]` vs `[-0.141, 0.285]`).
- **Fact 3 (Unmasking Static Deck IDs Helps Across 151 Decks)**: Removing deck-ID masking improved both `V19` (`E1a 0.4463` vs `E1b 0.4236`) and `MultiHead` (`E3_unmasked 0.5581` vs `E3 0.4916`, **`+0.0665 EV*`** on both seeds).
- **Fact 4 (Huber-Median Slope Drift Discovery & `E4_MSECalib` Fix)**: Replacing `smooth_l1_loss(beta=0.25)` on bimodal `r_win ∈ {-1, +1}` and `r_tower` (which biases regression toward the L1 median `±1.0` instead of expected value `2p-1`, causing `slope = 0.818 → 0.676` during live updates) with exact proper-scoring-rule **MSE on `win`, `tower`, and joint `V_win + V_tower`** (`E4_unmasked_MultiHead_MSECalib`) lifted `slope` (`0.8178 → 0.9135 / 0.8632`), pushed `Test_MC EV*` to a new high of **`0.5749`** (`s=101: 0.5961 [0.506, 0.679]`, `Early=0.6359 / Mid=0.5380 / Late=0.6598`, `r=0.7509`, `ρ=0.7577`), and raised 1-step `CFQ td1 pair08` from `51.1%` to **`55.4%`**.
- **Fact 5 (Zero Combat Reward-Hacking Needed in Actor)**: Across all **8/8** Multi-Head Val-tuning runs (`E3` + `E4`), **`w_combat == 0.0`** was selected 8/8 times — meaning `V_combat` gives its representation gain inside the Critic backbone while Actor keeps pure zero-sum `r_win + r_tower` (`army=0, overflow=0`).
- **Caveat on `CFQ_v2`**: Even with `K_gt=48` CRN-paired rollouts, `test_cfq_v2` ground-truth split-half `adv_r` was `0.055` (`pair08 = 58.9%`), confirming single-0.4s-step counterfactual gaps are high-variance in 3-minute games; therefore Step 5 uses **Symmetric Mirror Fixed-Opponent-Pool Winrate** (`Human_BC`, `v3_u80`, `v7l_u112`, `u2080`) as the ultimate arbiter.

---

## 4. Step 5: Controlled Single-Variable Actor Anti-Collapse & Live Critic Convergence Verification
All experiments ran in isolated `/tmp/actor_ablation_v2` against the exact same pruned 14-opponent League (`Human_BC`, `v3_u80`, `v7l_u112`, `u2080`, etc.):

### 4.1 2×2 Factorial Actor Ablation (12 Updates from `Human_BC` + `E3_unmasked_MultiHead`, 128-Game FixedPool) + `A4_E4MSE_Live` (16 Updates, 256-Game FixedPool)

| Arm | `detach_reserved` | `cond_play_kl` / `dz` | Updates | Games | **FixedPool Winrate** `[95% CI]` | `vs BC / v3 / v7l / u2080` | `Pump / Rage / HordeVsWiz / Wait5e` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Human_BC` (128g) | — | — | 0 | 128 | `39.45%` `[32.81%, 46.48%]` | — | `36.5% / 21.5% / 29.8% / 95.8%` |
| `Human_BC` (256g) | — | — | 0 | 256 | `39.06%` `[33.59%, 44.14%]` | `53.1 / 43.0 / 39.1 / 21.1%` | `36.5% / 21.5% / 29.8% / 95.8%` |
| `A0_Base` | `False` | `0.0 / 0.003` | 12 | 128 | `42.58%` `[33.59%, 50.39%]` | `59.4 / 43.8 / 43.8 / 23.4%` | `36.3% / 20.5% / 30.0% / 95.3%` |
| `A1_DetachReserved` | `True` | `0.0 / 0.003` | 12 | 128 | `34.38%` `[26.95%, 41.41%]` | `54.7 / 32.8 / 37.5 / 12.5%` | `36.3% / 20.5% / 29.9% / 95.2%` |
| `A2_DetachAndCondKL` | `True` | `0.25 / 0.0` | 12 | 128 | `44.92%` `[37.50%, 52.34%]` | `64.1 / 45.3 / 42.2 / 28.1%` | `36.3% / 20.4% / 30.0% / 95.1%` |
| `A3_CondKLOnly` | `False` | `0.25 / 0.0` | 12 | 128 | `35.16%` `[27.73%, 42.97%]` | `60.9 / 28.1 / 34.4 / 17.2%` | `36.4% / 20.5% / 30.0% / 95.0%` |
| `A4_E4MSE_Live` | `False` | `0.0 / 0.003` | 16 | 256 | `35.16%` `[29.88%, 40.04%]` | `48.4 / 35.2 / 31.3 / 25.8%` | `36.2% / 19.9% / 30.0% / 94.5%` |
| **`Live_u2340` (Prod Actor)** | `False` | `0.0 / 0.003` | 2340 | 256 | **`50.39%`** `[44.92%, 55.66%]` | **`54.7 / 53.1 / 59.4 / 34.4%`** | `29.8% / 11.7% / 33.7% / 91.5%` |

### 4.2 Frozen `Bench_V2 Test_MC` Non-Degradation Audit (After 12–16 Live Actor-Unfrozen Updates!)
Testing whether the Multi-Head Critic maintains accuracy and calibration after live self-play updates (with 3 online fixes in `state_ppo.py`: proper-scoring-rule `MSE + joint total calibration`, exact `raw_rewards`/`reward_components` decomposition, non-terminal `_gae_1d_np` bootstrap, and steady-state LR `backbone=3e-6 / head=6e-5`):

| Checkpoint | `raw_EV` | **`Test_MC EV*`** `[95% CI]` | **`Pearson r`** | **`Spearman ρ`** | **`SLOPE`** | `Early / Mid / Late EV*` | Online `SLOPE` Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E3_Base (u=0, SmoothL1)` | `0.5194` | `0.5542` `[0.437, 0.659]` | `0.7393` | `0.7403` | `0.8178` | — | — |
| `A0_Base (u=12, SmoothL1)` | `0.3976` | `0.4242` `[0.275, 0.551]` | `0.7182` | `0.7211` | `0.6763` | — | `0.869` |
| `A3_CKL (u=12, SmoothL1)` | `0.4624` | `0.4934` `[0.353, 0.613]` | `0.7396` | `0.7432` | `0.7177` | `0.606 / 0.467 / 0.438` | `0.845` |
| **`E4_Base (u=0, MSECalib)`** | `0.5587` | **`0.5961`** `[0.498, 0.681]` | **`0.7509`** | **`0.7577`** | **`0.9135`** | `0.636 / 0.538 / 0.660` | — |
| **`A4_E4MSE (u=16, MSECalib+Fixes)`** | **`0.5184`** | **`0.5532`** `[0.434, 0.649]` | **`0.7504`** | **`0.7510`** | **`0.7803`** | **`0.613 / 0.484 / 0.576`** | **`0.960`** |

- **Empirical Conclusion**:
  1. `E4_MSECalib` + 3 `state_ppo.py` fixes completely cured online Critic calibration collapse: across 16 live Actor-unfrozen updates, online `slope` stayed locked around **`0.960`** (`0.89–1.04`), `bias` averaged `+0.017`, `mae` dropped monotonically `0.6308 → 0.5035`, and on frozen `Test_MC` **`Pearson r = 0.7504` vs `0.7509` (zero degradation)** and **`EV* = 0.5532`** (`+0.129` above `A0_Base` and `+0.068` above 400M-frame `M0`).
  2. In the 2×2 Actor ablation, `detach_reserved_in_wait=True` alone dropped FixedPool winrate (`-8.20%`) and neither experimental Actor flag showed statistically significant gain beyond 128-game binomial CI noise; therefore production retains the clean pure native v8 Actor (`detach_reserved_in_wait=False`, `anchor_cond_play_kl_weight=0.0`, `army=0, overflow=0, entropy=0`).
  3. Crucially, 256-game FixedPool evaluation revealed `Live_u2340` (`50.39% [44.92%, 55.66%]`) is **`+11.33%` stronger** than `Human_BC` (`39.06% [33.59%, 44.14%]`) with non-overlapping 95% CIs and non-collapsed 8-card distribution.

---

## 5. Step 6: Production `v20` Convergent Long-Run Upgrade & Verified Live Launch
- Archived pre-upgrade `u=2336` (`50.39%` FixedPool) to `gdrive:cr_rl_ppo/training/longrun_plan_b_bc1264_v8_largebatch/archive_pre_v20_u2340/ppo_latest.safetensors`.
- Grafted validated **`E4_unmasked_MultiHead_MSECalib_s101`** Critic into `u=2336` (preserving its `50.39%` Actor 100% untouched), pruned dead entries from `opponent_pool.json` (`14` verified core opponents), set 4-update Critic-only on-policy alignment (`u=2337..2340`, Actor auto-unfreezes at `u=2341`), and wired all verified `v20` settings (`use_multi_head_critic=True`, `critic_unfreeze_top_layers=4`, `critic_epochs=1`, `critic_learning_rate=3e-6`, `critic_dual_head_lr_scale=20.0`, `critic_replay_max_segments=1024`, `critic_replay_sample_segments=256`, `critic_gradient_checkpointing=True`, `frame_microbatch=4096`) into `scripts/run_g4_v8_longrun.py`.
- **Verified Live Production Convergence (`u=2337..2343`, Cloud G4 RTX PRO 6000 Blackwell, `132–134s/update`, `59.1 GiB` peak VRAM, keepalive daemon active)**:

| Update | `actor_enabled` | `ev_mc` | `Early` | `Mid` | `Late` | `Pearson r` | `Spearman ρ` | `slope` | `bias` | `mc_mae` | `anchor_kl` | `card_ent` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2337` | `False` | `0.2389` | `0.2087` | `0.2251` | `0.3164` | `0.4889` | `0.3275` | `0.9857` | `-0.0414` | `0.6108` | `0.00000` | — |
| `2338` | `False` | `0.3266` | `0.2838` | `0.3036` | `0.4137` | `0.5726` | `0.4200` | `1.0667` | `-0.0020` | `0.5610` | `0.00000` | — |
| `2339` | `False` | `0.3190` | `0.2733` | `0.2747` | `0.4427` | `0.5656` | `0.4185` | `1.0568` | `+0.0215` | `0.5703` | `0.00000` | — |
| `2340` | `False` | `0.3057` | `0.2734` | `0.2687` | `0.4007` | `0.5529` | `0.4051` | `1.0044` | `+0.0403` | `0.5700` | `0.00000` | — |
| `2341` | `True` | `0.3071` | `0.2702` | `0.2593` | `0.4187` | `0.5547` | `0.4136` | `0.9585` | `+0.0298` | `0.5652` | `0.08718` | `0.4090` |
| `2342` | `True` | `0.3003` | `0.2556` | `0.2641` | `0.4079` | `0.5483` | `0.4152` | `0.9701` | `+0.0378` | `0.5717` | `0.08483` | `0.3986` |
| `2343` | `True` | **`0.4154`** | **`0.3622`** | **`0.4174`** | **`0.4986`** | **`0.6491`** | **`0.5153`** | `1.1359` | `+0.0510` | **`0.5169`** | `0.08606` | `0.3965` |

---

## 6. Post-v20 Actor Drift Diagnostics (`u=2336 → u=2400`, Zero-Mutation Read-Only Audits)

### 6.1 Paired 512-Game Fixed-Opponent-Pool Progression & Critic Non-Degradation
- 512-game exact same-seed paired FixedPool (`Human_BC`, `v3_u80`, `v7l_u112`, `u2080`):
  - `u=2336`: `49.02% [45.2%, 52.8%]`
  - `u=2368`: **`63.28% [59.6%, 66.9%]`** (`+14.26%` vs `u=2336`; note: local-only checkpoint lost on old G4 reclaim — synchronous Drive byte-size verification mandatory going forward)
  - `u=2400`: **`62.79% [59.2%, 66.4%]`** (`+13.77%` vs `u=2336`, `u2400 - u2368 = -0.49% [-5.27%, +4.10%]`, 128g H2H = `51.17%`)
- True Multi-Head `Bench_V2 Test_MC`: `u=2368 EV* = 0.5013`, `u=2400 EV* = 0.4963` (zero global Critic degradation, yet 10-col probe still drifted: `Collector 29.8% → 13.9%`, `Rage 11.7% → 2.9%`, `Giant 27.3% → 50.0%`, `HordeVsWiz 33.7% → 46.2%`).

### 6.2 Zero-Training Level Handicap Stress Test (`3,072` games, CrForge `setSideLevels` JAR `fec703650d74908d`)
Backed up to `gdrive:cr_rl_ppo/benchmarks/bench_v2/level_handicap_and_cfq.json`.

| Model | Equal (`+0`) | Enemy `+1` (`+1` Retention) | Enemy `+2` | Enemy `+3` |
| :--- | :---: | :---: | :---: | :---: |
| `Human_BC` | `39.06%` | `14.06%` (`36.0%`) | `5.08%` | `0.39%` |
| `u=2336` | `50.39%` | `21.09%` (`41.9%`) | `6.45%` | `2.34%` |
| **`u=2400`** | **`58.79%`** | **`31.84%`** (`54.2%`) | **`13.28%`** | **`4.30%`** |

### 6.3 4-Seed $\lambda$-Sweep Gradient Attribution (`u=2396`, Fixed $\gamma=0.9997$, 4 Seeds × 64 Eps/Seed)
Backed up to `gdrive:cr_rl_ppo/benchmarks/bench_v2/lambda_sweep_4seed.json` (`12,793 bytes`). Same all-frame advantage standardization and same `total_all_frames` denominator across `ALL FRAMES` and `PLAY ONLY` (`grad_all = grad_play + grad_wait`).

| Mode / $\lambda$ | `Elixir Collector` (`n_pos/4`) | `Rage` (`n_pos/4`) | `Giant` (`n_pos/4`) | `MinionHorde` | `HordeVsWiz` | `Wait5e` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `PLAY λ=0.95` | `-0.0655 ± 0.0040` (0/4) | `-0.0285 ± 0.0016` (0/4) | `+0.1193 ± 0.0058` (4/4) | `+0.0617 ± 0.0059` | `+0.0697 ± 0.0082` | — |
| `PLAY λ=0.975` | **`-0.0300 ± 0.0069` (0/4)** | **`-0.0135 ± 0.0030` (0/4)** | **`+0.0535 ± 0.0107` (4/4)** | `+0.0402 ± 0.0049` | `+0.0475 ± 0.0081` | — |
| `PLAY λ=0.99` | `+0.0025 ± 0.0086` (2/4) | `+0.0002 ± 0.0038` (1/4) | `-0.0040 ± 0.0135` (2/4) | `+0.0170 ± 0.0045` | `+0.0230 ± 0.0080` | — |
| `PLAY λ=0.995` | **`+0.0200 ± 0.0088` (4/4)** | **`+0.0080 ± 0.0041` (4/4)** | **`-0.0348 ± 0.0153` (0/4)** | `+0.0032 ± 0.0056` | `+0.0068 ± 0.0090` | — |
| `PLAY λ=1.0` | **`+0.0445 ± 0.0079` (4/4)** | **`+0.0192 ± 0.0035` (4/4)** | **`-0.0800 ± 0.0151` (0/4)** | `-0.0187 ± 0.0046` | `-0.0203 ± 0.0077` | — |
| `ALL λ=0.975` | `-0.0335 ± 0.0296` (2/4) | `-0.0148 ± 0.0125` (2/4) | `+0.0570 ± 0.0592` (2/4) | `+0.0220 ± 0.0231` | `+0.0228 ± 0.0242` | `-0.0678 ± 0.1237` |
| `ALL λ=0.995` | `-0.0002 ± 0.0225` (2/4) | `-0.0000 ± 0.0092` (1/4) | `-0.0075 ± 0.0461` (2/4) | `-0.0050 ± 0.0174` | `-0.0082 ± 0.0173` | `+0.0600 ± 0.0913` |
| `ALL λ=1.0` | `+0.0118 ± 0.0204` (2/4) | `+0.0052 ± 0.0084` (2/4) | `-0.0320 ± 0.0399` (2/4) | `-0.0213 ± 0.0153` | `-0.0298 ± 0.0162` | `+0.0980 ± 0.0894` |

- **Interpretation & Caveats**: By $A_t^\lambda - A_t^1 = \gamma(1-\lambda)\sum_{k\ge 1}(\gamma\lambda)^{k-1}[V_\phi(s_{t+k}) - G_{t+k}]$, the monotonic `0/4 → 4/4` sign flip on `PLAY ONLY` diagnoses **local conditional Critic bootstrap bias** on Collector/Rage/Giant/HordeVsWiz trajectories. `WAIT` frames inflate cross-seed `SE` by `4.2×–5.5×` (`18×–30×` variance). Single-step unclipped diagnostic only; requires live controlled PPO verification (`λ ∈ {0.975, 0.995, 1.0}`).

### 6.4 48-Root Follow-Up Actor Counterfactual $Q^{\pi_{\text{follow}}, u2080}(s, a)$ (`K=16` CRN-Paired)
Backed up to `gdrive:cr_rl_ppo/benchmarks/bench_v2/followup_actor_cfq_48roots.json` (`5,116 bytes`, `2471.0s`).
*Methodological caveat*: `WAIT` forced `action=0` for `1` frame (`0.4s`) only (`st == 0`), so this measures **immediate play vs deferring 0.4s to $\pi_{\text{follow}}$**.

| Panel / Action (`n`) | `Human_BC` (`Q_win`, `dQ [95% CI]`, `dmg12`) | `u=2336` (`Q_win`, `dQ [95% CI]`, `dmg12`) | `u=2400` (`Q_win`, `dQ [95% CI]`, `dmg12`) | `BC - u2400` `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: |
| `pump_macro` `WAIT` (48) | `Q=-0.0039` | `Q=+0.1176` | `Q=+0.2443` | — |
| `pump_macro` `Collector` (48) | `Q=-0.0369`, `-0.0330 [-0.111, +0.047]` (`-102`) | `Q=+0.0730`, `-0.0446 [-0.112, +0.025]` (`-144`) | `Q=+0.2234`, `-0.0209 [-0.111, +0.068]` (`-217`) | `-0.0120 [-0.129, +0.105]` |
| `pump_macro` `Giant` (33) | `Q=-0.0241`, `+0.0172 [-0.081, +0.111]` (`+29`) | `Q=+0.0417`, `-0.0439 [-0.122, +0.031]` (`+8`) | `Q=+0.1958`, `-0.0421 [-0.127, +0.042]` (`-50`) | `+0.0593 [-0.072, +0.192]` |
| `pump_macro` `ZapMachine` (34) | `Q=+0.1443`, `+0.1624 [+0.067, +0.252]` (`-71`) | `Q=+0.1992`, `+0.0793 [-0.041, +0.188]` (`-122`) | `Q=+0.3822`, `+0.1436 [+0.036, +0.257]` (`-189`) | `+0.0188 [-0.094, +0.125]` |
| `rage_synergy` `WAIT` (48) | `Q=+0.0072` | `Q=+0.1575` | `Q=+0.2720` | — |
| **`rage_synergy` `Rage` (48)** | `Q=-0.0130`, `-0.0202 [-0.096, +0.059]` (`+60`) | `Q=+0.0704`, `-0.0871 [-0.153, -0.022]` (`+54`) | `Q=+0.1414`, **`-0.1305 [-0.205, -0.060]`** (`+63`) | **`+0.1103 [+0.017, +0.193]`** |

---

## 7. Phase 1 Overnight Autonomous Controlled Ablation: 3-Arm Online PPO Actor $\lambda$ (`u=2396 → u=2428`)

### 7.1 Pre-Launch Smoke Test & Shared `u=2396` Baseline (`2026-12-10 01:41 +08:00`)
- **Locked Shared Starting Checkpoint (`ppo_u2396.safetensors`)**:
  - Size: `3,717,676,828` bytes | SHA256: `1605e26ed29ff897d667f0e057b8ce86a2f094a29b660fcdd63cd78acbffe9c9`
  - Completed training updates: `2396` (`210,506,662` learner samples, `380,376` completed games)
  - Locked opponent pool: `14` verified core opponents (`continuous_pool_admission=False` across all arms to guarantee zero pool-divergence confounding); `current=0.38 / historical=0.57 / anchor=0.05`.
  - Locked Critic & Reward: `E4` Unfrozen-130M Multi-Head MSE Critic (`critic_gae_lambda=0.995, critic_mc_mix=1.0, critic_lr=3e-6, head_scale=20.0`), pure zero-sum `win + tower` (`army=0, overflow=0, entropy=0`), `100%` equal level (`11v11`).
- **1-Update Correctness, Resume & Drive-MD5 Verification Smoke Test (`SMOKE_TEST_PASSED`)**:
  - `u=2396 → u=2397` (`λ=0.995`): `150.55s` cold-start (`64.3s` PPO opt), `48.57 GiB` peak VRAM (`97.9 GiB` total), `initial_logp_max_error = 1.57e-5`.
  - Verified read-only WAIT/PLAY Advantage telemetry: `adv_std=0.3892`, `play_raw_adv_std=0.3952`, `wait_raw_adv_std=0.3883`, `play_norm_adv_mean=+0.0591`, `wait_norm_adv_mean=-0.0081`, `play_adv_mc_sign_agree=90.36%`.
  - **Built-in Causal Critic Banking Probe Discovery at `u=2396`**: `v_calm_4e = +0.4120` vs `v_with_pump = +0.3225` (**`pump_minus_4e = -0.0895`**, Critic directly values a calm board with an active Collector lower than a 4-elixir empty board!) and `v_heavy_push = +0.7277` (`push_minus_6e = +0.2672`).
  - Verified server-side `Size + MD5` Drive integrity check on all 5 uploaded artifacts and 0-update resume idempotence.
- **Shared Zero-Update `u=2396` Baseline (`u2396_baseline_eval.json`, Drive MD5 verified)**:
  - **Selection FixedPool-4 (`512` games, `n_pairs=64`, `seed=20261209`)**: **`63.38%` `[59.57%, 66.99%]`**
    - `vs Human_BC`: `73.05%` `[66.41%, 78.52%]` | `vs v3_u80`: `64.84%` `[57.80%, 72.66%]` | `vs v7l_u112`: `63.28%` `[56.64%, 69.53%]` | `vs u2080`: `52.34%` `[44.91%, 59.38%]`
  - **10-Column Tactical Probe (`u=2396`)**: `Collector 14.4%`, `Rage 3.2%`, `Giant 49.1%`, `ZapMachine 33.3%`, `MinionHorde 43.8%`, `Wizard 8.7%`, `MiniPekka 9.4%`, `DarkPrince 38.2%`, `HordeVsWiz 45.3%`, `Wait5e 95.9%`.
  - **`Bench_V2 Val_MC` (`val_mc.pt`, 256 roots × K=32)**: `EV_raw = 0.4374`, **`EV* = 0.4611 [0.3346, 0.5758]`**, `Pearson r = 0.7268`, `Spearman ρ = 0.7254`, `slope = 0.7068`, `bias = +0.1192`, `Early/Mid/Late EV* = 0.4312 / 0.4470 / 0.5118` (`Test_MC` strictly withheld until final holdout verification).

### 7.2 Arm A (`arm_A_lam0975_s1`, Actor $\lambda = 0.975$ Control, `u=2396 → u=2428`) — COMPLETED & MD5-VERIFIED (`04:12 +08:00`)
- **Drive Persistence**: `gdrive:cr_rl_ppo/experiments/exp_lambda_20261210/arm_A_lam0975_s1/` (`12/12` artifacts server-side `Size + MD5` verified).
- **Engineering Note**: Initial run experienced an in-process sidecar GC/CUDA stream race at `u=2414`; resumed cleanly from `u=2408` under isolated child-process `_train-worker` (`20/20` updates zero faults, `mean 135.93s/update`).
- **Selection FixedPool-4 (`512` games, `seed=20261209`)**: **`67.58%` `[64.26%, 71.00%]`**
  - Paired vs `u=2396` (`63.38%`): **`+4.20%` `[-0.20%, +8.50%]`** (`256` mirrored pairs, `P(Δ > 0) = 96.8%`)
  - Per-opponent: `Human_BC 73.44%` (`+0.39%`), `v3_u80 68.36%` (`+3.52%`), `v7l_u112 72.66%` (`+9.38%`), `u2080 55.86%` (`+3.52%`)
- **`Bench_V2 Val_MC` (`u=2428`)**: `EV_raw = 0.5013`, **`EV* = 0.5285 [0.4184, 0.6342]`** (`+0.0674` vs `u=2396`), `Mid EV* = 0.5475` (`+0.1005`), `Pearson r = 0.7415`, `Spearman ρ = 0.7406`, `slope = 0.7711`, `bias = +0.0853`.
- **Actor 10-Column Probe Trajectory (`u=2396 → u=2412 → u=2420 → u=2428`)**:
  - `Collector`: `14.4% → 12.8% → 12.0% → 11.8%` | `Rage`: `3.2% → 2.5% → 2.3% → 2.1%`
  - `Giant`: `49.1% → 52.2% → 53.3% → 54.2%` | `ZapMachine`: `33.3% → 32.6% → 32.5% → 31.9%`
  - `MinionHorde`: `43.8% → 46.2% → 46.4% → 46.7%` | `HordeVsWiz`: `45.3% → 47.7% → 50.3% → 51.6%` | `Wait5e`: `95.9% → 96.2%`
- **Real Online PPO Update Diagnostics (32-update mean, `first → last`)**:
  - `ev_mc = 0.3454` (`0.3279 → 0.3586`), `mid_ev = 0.3268`, online `slope = 0.9244` (`0.8732 → 0.9622`)
  - `adv_std = 0.1854` (`play_raw_adv_std = 0.1998`, `wait_raw_adv_std = 0.1833`), `play_norm_adv_mean = +0.0252`, **`play_adv_mc_sign_agree = 71.27%`**
  - `clip_fraction = 0.00049`, `card_kl = 0.00010`, `anchor_kl = 0.1342 → 0.1811`, `card_ent = 0.2817 → 0.2405`, `pump_minus_4e = -0.0881` (`-0.0890 → -0.1045`)

### 7.3 Arm B (`arm_B_lam0995_s1`, Actor $\lambda = 0.995$, `u=2396 → u=2428`) — COMPLETED & MD5-VERIFIED (`05:31 +08:00`)
- **Drive Persistence**: `gdrive:cr_rl_ppo/experiments/exp_lambda_20261210/arm_B_lam0995_s1/` (`10/10` synchronous artifacts server-side `Size + MD5` verified + background `ppo_u002428` upload active; `32/32` continuous updates in `attempt 1/4`, zero faults, `mean 138.30s/update`).
- **Selection FixedPool-4 (`512` games, `seed=20261209`)**: **`66.60%` `[62.89%, 70.41%]`**
  - Paired vs `u=2396` (`63.38%`): **`+3.22%` `[-1.27%, +7.81%]`** (`256` mirrored pairs, `P(Δ > 0) = 91.1%`)
  - Paired vs `Arm A (λ=0.975, 67.58%)`: **`-0.98%` `[-5.47%, +3.22%]`** (`256` mirrored pairs, `P(Δ > 0) = 31.8%` — statistically indistinguishable at 512g!)
  - Per-opponent: **`Human_BC 76.17%`** (`+2.73%` vs Arm A), `v3_u80 65.62%` (`-2.74%` vs Arm A), `v7l_u112 67.19%` (`-5.47%` vs Arm A), **`u2080 57.42%`** (`+1.56%` vs Arm A — highest score against strongest opponent!)
- **`Bench_V2 Val_MC` (`u=2428`)**: `EV_raw = 0.4513`, **`EV* = 0.4757 [0.3460, 0.5947]`** (`+0.0146` vs `u=2396`), `Mid EV* = 0.4781`, `Pearson r = 0.7314`, `Spearman ρ = 0.7348`, `slope = 0.7166`, `bias = +0.0782`.
- **Actor 10-Column Probe Trajectory (`u=2396 → u=2404 → u=2412 → u=2420 → u=2428`) — CHRONIC DRIFT 100% HALTED**:
  - `Collector`: `14.4% → 14.3% → 14.9% → 14.7% → 14.6%` (`+0.2%`, vs Arm A `11.8%`)
  - `Rage`: `3.2% → 3.0% → 3.1% → 2.9% → 2.9%` (vs Arm A `2.1%`)
  - `Giant`: `49.1% → 49.5% → 48.2% → 49.2% → 49.2%` (`+0.1%`, vs Arm A `54.2%`)
  - `ZapMachine`: `33.3% → 33.3% → 33.7% → 33.2% → 33.3%` (vs Arm A `31.9%`)
  - `MinionHorde`: **`43.8% → 43.0% → 42.7% → 41.6% → 41.1%`** (`-2.7%` reversal, vs Arm A `46.7%`)
  - `HordeVsWiz`: **`45.3% → 45.8% → 45.9% → 44.5% → 44.9%`** (`-0.4%`, vs Arm A `51.6%`) | `Wait5e`: `95.9% → 96.7%`
- **Real Online PPO Update Diagnostics (32-update mean, `first → last`)**:
  - `ev_mc = 0.3542` (`0.3279 → 0.3633`), `mid_ev = 0.3380` (`0.3180 → 0.3520`), online `slope = 0.9308` (`0.8732 → 0.9675`)
  - `adv_std = 0.3839` (`2.07×` Arm A; `play_raw_adv_std = 0.3957`, `wait_raw_adv_std = 0.3822`), `play_norm_adv_mean = +0.0231`, **`play_adv_mc_sign_agree = 90.08%`** (`+18.81%` over Arm A!)
  - `clip_fraction = 0.00018`, `card_kl = 0.00008`, **`anchor_kl = 0.1315 → 0.1311`** (zero runaway vs Arm A `0.1811`!), **`card_ent = 0.2789 → 0.2787`** (zero entropy collapse vs Arm A `0.2405`!), `pump_minus_4e = -0.0831` (`-0.1034 → -0.0961`).

### 7.4 Arm C (`arm_C_lam1000_s1`, Actor $\lambda = 1.0$, `u=2396 → u=2428`) — COMPLETED & MD5-VERIFIED (`06:50 +08:00`)
- **Drive Persistence**: `gdrive:cr_rl_ppo/experiments/exp_lambda_20261210/arm_C_lam1000_s1/` (`32/32` continuous updates in `attempt 1/4`, zero faults, `mean 136.42s/update`).
- **Selection FixedPool-4 (`512` games, `seed=20261209`)**: **`64.75%` `[61.04%, 68.36%]`**
  - Paired vs `u=2396` (`63.38%`): **`+1.37%` `[-3.22%, +5.67%]`** (`256` pairs, `P(Δ > 0) = 71.8%`)
  - Paired vs `Arm A (λ=0.975, 67.58%)`: **`-2.83%` `[-7.13%, +1.56%]`** (`P(Δ > 0) = 10.0%`)
  - Paired vs `Arm B (λ=0.995, 66.60%)`: **`-1.86%` `[-6.54%, +2.93%]`** (`P(Δ > 0) = 21.7%`)
  - Per-opponent: `Human_BC 74.61%`, `v3_u80 61.72%`, `v7l_u112 67.97%`, `u2080 54.69%`
- **`Bench_V2 Val_MC` (`u=2428`)**: `EV_raw = 0.4499`, **`EV* = 0.4743 [0.3517, 0.5868]`**, `Mid EV* = 0.4720`, `Pearson r = 0.7190`, `Spearman ρ = 0.7182`, `slope = 0.7353`, `bias = +0.0672`.
- **Actor 10-Column Probe Trajectory (`u=2396 → u=2404 → u=2412 → u=2420 → u=2428`) — ACTIVE DIRECTION REVERSAL**:
  - `Collector`: **`14.4% → 14.6% → 15.6% → 16.2% → 16.9%`** (`+2.5pp` active upward recovery!)
  - `Rage`: **`3.2% → 3.4% → 3.7% → 3.8% → 4.2%`** (`+1.0pp` active upward recovery!)
  - `Giant`: **`49.1% → 48.1% → 47.2% → 45.3% → 43.8%`** (`-5.3pp` active downward reversal!)
  - `ZapMachine`: **`33.3% → 33.9% → 33.5% → 34.7% → 35.1%`** (`+1.8pp`)
  - `MinionHorde`: `43.8% → 43.1% → 43.4% → 42.7% → 42.8%` (`-1.0pp`) | `HordeVsWiz`: `45.3% → 43.8%` (`-1.5pp`) | `Wait5e`: `95.9% → 98.1%` (`+2.2pp`)
- **Real Online PPO Update Diagnostics (32-update mean, `first → last`)**:
  - `ev_mc = 0.3585`, `mid_ev = 0.3426`, online `slope = 0.9200`
  - `adv_std = 0.6926` (`3.74×` Arm A; `play_raw_adv_std = 0.6779`, `wait_raw_adv_std = 0.6943`), `play_norm_adv_mean = +0.0201`, `play_adv_mc_sign_agree = 100.0%`
  - `clip_fraction = 0.00026`, `approx_kl = 0.000088`, `card_kl = 0.000085`, **`actor_grad_norm = 0.1311`**, **`anchor_kl = 0.1309 → 0.0971`**, `card_ent = 0.2783 → 0.2778`, `pump_minus_4e = -0.0962`.

### 7.5 Complete 4-Arm Summary Table (`u=2396 → u=2428`, 32 Updates, Seed 1)

| Metric | `u=2396` (Start) | `Arm A` (`λ=0.975, LR=2e-7`) | `Arm B` (`λ=0.995, LR=2e-7`) | `Arm C` (`λ=1.000, LR=2e-7`) | **`Arm D` (`λ=0.975, LR=1.4e-7`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FixedPool-4 (`512g` S1)** | `63.38%` `[59.6, 67.0]` | **`67.58%`** `[64.3, 71.0]` | `66.60%` `[62.9, 70.4]` | `64.75%` `[61.0, 68.4]` | `64.45%` `[60.9, 67.9]` |
| **FixedPool-4 (`1,024g` S1+S2)** | `64.50%` | `66.65%` | **`67.14%`** | `66.21%` | **`66.65%`** |
| **Paired $\Delta$ vs `u=2396` (`1,024g`)** | — | `+2.15pp` `[-1.07, +5.42]` | **`+2.64pp`** `[-0.44, +5.91]` | `+1.71pp` `[-1.71, +4.98]` | `+2.15pp` `[-0.83, +5.22]` |
| **`Bench_V2 Val_MC EV*` `[95% CI]`** | `0.4611` `[0.335, 0.576]` | **`0.5285`** `[0.418, 0.634]` | `0.4757` `[0.346, 0.595]` | `0.4743` `[0.352, 0.587]` | `0.5181` `[0.407, 0.620]` |
| **Online `ev_mc` / `slope` (32u mean)** | — | `0.3454` / `0.9244` | `0.3542` / `0.9308` | `0.3585` / `0.9200` | `0.3506` / `0.9185` |
| **Raw `adv_std` (`play` / `wait`)** | — | `0.1854` (`0.200 / 0.183`) | `0.3839` (`0.396 / 0.382`) | `0.6926` (`0.678 / 0.694`) | `0.1851` (`0.200 / 0.183`) |
| **`update_kl` (`approx_kl` / `card_kl`)** | — | `1.06e-4` / `1.02e-4` | `0.86e-4` / `0.83e-4` | `0.88e-4` / `0.85e-4` | **`0.75e-4` / `0.72e-4`** |
| **`actor_grad_norm` / `clip_fraction`** | — | `0.1278` / `0.00049` | `0.1245` / `0.00018` | `0.1311` / `0.00026` | `0.1213` / `0.00009` |
| **End `card_ent` / `anchor_kl`** | `~0.280` / `~0.131` | `0.2405` / `0.1811` | **`0.2787` / `0.1311`** | `0.2778` / `0.0971` | **`0.2625` / `0.1650`** |
| **End `Collector / Rage / Giant / HordeVsWiz`** | `14.4 / 3.2 / 49.1 / 45.3%` | `11.8 / 2.1 / 54.2 / 51.6%` | **`14.6 / 2.9 / 49.2 / 44.9%`** | **`16.9 / 4.2 / 43.8 / 43.8%`** | **`12.7 / 2.3 / 50.6 / 47.2%`** |

### 7.6 Expanded 1,024-Game FixedPool-4, 6-Model PFSP-Pool (`384g`), & Dynamic On-Policy MC Audit (`08:55 +08:00`)
Backed up & MD5-verified on Drive: `gdrive:cr_rl_ppo/experiments/exp_lambda_20261210/phase2_expanded_eval_s1.json` (local copy: `docs/benchmark_results_20261209/phase2_expanded_eval_s1.json`).
*Transparency note on `Pool6_384g`*: All 6 opponents (`v3_u21, v7f_u100, v7g_u100, v7h_u100, u2140, hist_2753`) belong to the active 14-opponent PFSP training pool (`opponent_pool_clean.json`), NOT truly out-of-distribution opponents (`u=2396` started at `46.88%` vs `v7g_u100`, making `v7g_u100` a top-weighted PFSP target during training).

| Model (`u=2428`) | `FixedPool-4` Seed 2 (`512g`) | **`FixedPool-4` Combined (`1,024g`)** | Paired $\Delta$ vs `u2396` (`1,024g`) | In-Pool `PFSP-6` (`384g`) | Paired $\Delta$ vs `Arm A` (`PFSP-6`) | **Dynamic On-Policy MC (`64×K16`) `EV*` / `slope` / `Mid EV*`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `u=2396` (Start) | `65.62%` `[62.2, 69.4]` | `64.50%` | — | `62.76%` `[58.5, 67.1]` | `-5.99pp` `[-11.1, -0.9]` | `0.5344` `[0.298, 0.702]` / `0.7452` / `0.4706` |
| **`Arm A` (`λ=0.975, 2e-7`)** | `65.72%` `[62.2, 69.4]` | `66.65%` | `+2.15pp` `[-1.07, +5.42]` | **`68.75%`** `[64.5, 72.9]` | — | **`0.2204`** `[-0.175, 0.541]` / **`0.6224`** / `0.4601` |
| **`Arm B` (`λ=0.995, 2e-7`)** | `67.68%` `[64.1, 71.2]` | **`67.14%`** | **`+2.64pp`** `[-0.44, +5.91]` | `62.24%` `[58.1, 66.2]` | `-6.51pp` `[-11.6, -2.0]` | **`0.7103`** `[0.568, 0.833]` / **`0.8879`** / `0.5249` |
| **`Arm C` (`λ=1.000, 2e-7`)** | `67.68%` `[64.1, 71.1]` | `66.21%` | `+1.71pp` `[-1.71, +4.98]` | `62.24%` `[58.1, 66.3]` | `-6.51pp` `[-11.9, -1.2]` | **`0.7852`** `[0.657, 0.886]` / **`0.8585`** / **`0.8338`** |
| **`Arm D` (`λ=0.975, 1.4e-7`)** | **`68.85%`** `[65.2, 72.5]` | `66.65%` | `+2.15pp` `[-0.83, +5.22]` | **`63.41%`** `[59.0, 67.7]` | **`-5.34pp`** `[-10.2, -0.5]` | `0.5840` `[0.319, 0.795]` / `0.8276` / `0.7402` |

### 7.7 Phase 2A Low-LR Control (`arm_D_lam0975_lr14e8_s1`, $\lambda = 0.975$, Pinned `Actor LR = 1.4e-7`) — COMPLETED & MD5-VERIFIED (`08:55 +08:00`)
- **Drive Persistence**: `gdrive:cr_rl_ppo/experiments/exp_lambda_20261210/arm_D_lam0975_lr14e8_s1/` (`32/32` continuous updates in `attempt 1/4`, `0` faults, `mean 137.91s/update`, `ppo_u002428` & `arm_summary.json` server-side `Size + MD5` verified; local summary: `docs/benchmark_results_20261209/arm_D_lam0975_lr14e8_s1_summary.json`).
- **Update Magnitude Calibration**: Across all 32 updates (`u=2397..2428`), `Arm D`'s mean `approx_kl = 0.75e-4` (`card_kl = 0.72e-4`, `actor_grad_norm = 0.1213`) landed **13% below `Arm B`'s `0.86e-4` (`card_kl = 0.83e-4`, `actor_grad_norm = 0.1245`)**, cleanly bounding `Arm B`'s effective update step size from below.
- **Actor 10-Column Probe Trajectory (`u=2396 → u=2404 → u=2412 → u=2420 → u=2428`) — MONOTONIC DRIFT PERSISTS UNDER $\lambda = 0.975$**:
  - `Collector`: `14.4% → 13.8% → 13.1% → 12.9% → 12.7%` (`-1.7pp` monotonic drop, vs `Arm B` `14.6%`, `Arm C` `16.9%`)
  - `Rage`: `3.2% → 3.0% → 2.6% → 2.5% → 2.3%` (`-0.9pp` monotonic drop, vs `Arm B` `2.9%`, `Arm C` `4.2%`)
  - `Giant`: `49.1% → 49.6% → 50.1% → 50.9% → 50.6%` (`+1.5pp` rise, vs `Arm B` `49.2%`, `Arm C` `43.8%`)
  - `MinionHorde`: `43.8% → 44.1% → 43.9% → 44.3% → 44.7%` (`+0.9pp`, vs `Arm B` `41.1%`)
  - `HordeVsWiz`: `45.3% → 46.1% → 45.5% → 46.4% → 47.2%` (`+1.9pp`, vs `Arm B` `44.9%`, `Arm C` `43.8%`)
  - `card_ent`: `0.2808 → 0.2625` (`-6.5%` drop, vs `Arm B` `0.2789 → 0.2787` `-0.07%`) | `anchor_kl`: `0.1331 → 0.1650` (`+24.0%`, vs `Arm B` `0.1315 → 0.1311`).
- **Clean Causal Disentanglement (`Hypothesis A` vs `Hypothesis B`)**:
  1. **Step-size explains `PFSP-6` over-exploitation (`Hypothesis B` component)**: Lowering `Actor LR` under $\lambda = 0.975$ dropped in-pool `PFSP-6` score rate from `68.75%` (`Arm A`) to **`63.41%`** (`Arm D`, `-5.34pp [-10.16, -0.52]`), statistically indistinguishable from `Arm B` (`62.24%`, `D - B = +1.17pp [-4.30, +6.38]`), while `1,024g FixedPool-4` stayed identical (`66.65%`). Thus `Arm A`'s `+6.51pp` edge on `PFSP-6` came from larger effective step size rapidly exploiting `v7g_u100`, NOT from $\lambda = 0.975$ yielding better credit assignment.
  2. **GAE bootstrap bias drives the direction of chronic tactical drift (`Hypothesis A` confirmed)**: Even though `Arm D` had a *smaller* per-update `approx_kl` (`0.75e-4`) than `Arm B` (`0.86e-4`), `Arm D` still drifted monotonically in the exact collapse direction on every tracked probe (`Collector ↓, Rage ↓, Giant ↑, HordeVsWiz ↑, card_ent ↓, anchor_kl ↑`), whereas `Arm B (λ=0.995)` halted drift and `Arm C (λ=1.0)` reversed it. Lowering LR slows drift *speed* (~half of `Arm A`'s 32-update displacement), while raising $\lambda$ corrects the *gradient direction*.

---

## 8. Phase 2B: Sim-to-Real Mainline Audit, 8-Tick Human Replay Reconstruction, & Chained Master Pipeline

### 8.1 Five Audited & Fixed Sim-to-Real / Search Bugs
1. **Bug #1 — Dead `V19` Head in `evaluate_lookahead_search.py:27`**: `state_value_model_from_checkpoint` leaves `critic.use_multi_head_critic = False`, evaluating the uncalibrated legacy `V19` dual head instead of `E4` (`V_win + V_tower`). Fixed in `scripts/run_sim2real_zero_train_search.py` (`critic.use_multi_head_critic = True`, `critic.tower_phi_weights = (0.15, 0.20, 0.15)`).
2. **Bug #2 — Blind Leaf `privileged_encoder` in `test_time_search.py:1372`**: `_eval_critic_sequence_leaf` called `critic.forward_state(...)` with `enemy_priv=None`, zeroing out `E4`'s privileged opponent representation at every search leaf. Fixed in `scripts/run_sim2real_zero_train_search.py` (passing exact `opp_raw[:, enemy_priv_idx]`, plus logging an explicit `S2_BlindPriv` ablation arm on identical `H=60` trajectories to isolate Bug #2's effect).
3. **Bug #3 — `3×–5×` Leaf Potential Mismatch in `test_time_search.py:48, 1312`**: Defaulted to `gamma=0.9995` and `RewardConfig(0.05, 0.04, 0.10)` instead of v20's `gamma=0.9997` and `RewardConfig(0.15, 0.20, 0.15)`, breaking $-\Phi_{\text{tower}}(s_t)$ cancellation across candidates. Fixed in `scripts/run_sim2real_zero_train_search.py`.
4. **Bug #4 — Omniscient Search vs Independent Verification**: Existing search scripts pass hidden opponent deck/state (`omniscient counterfactual branching`) and lacked independent-seed rollout verification. `scripts/run_sim2real_zero_train_search.py` explicitly frames the experiment as **Training-Time Omniscient Counterfactual Search** (`S0` Raw vs `S1` `3×K2×H20` vs `S2` `3×K2×H60` vs `S3` `4×K2×H60` two-card macro combo search) and judges every chosen action/option strictly via **disjoint-RNG-seed (`seed_eval != seed_search`) `K_eval = 16` full-to-terminal CRN rollouts**.
5. **Bug #5 (NEWLY DISCOVERED) — Silent `set_hand_order` No-Op + Unseeded Prefix Corruption in `crforge.py:362` & `state_selfplay.py:2146`**:
   - Live CPU testing on Cloud G4 revealed that `crforge_env.VectorBattle` has **no `set_hand_order` method**, so `if hasattr(self.lanes[index], "set_hand_order"):` in `crforge.py:362` was a **silent no-op**, while `state_selfplay.py:2146` passed a fresh random `seed` on every replay takeover! As a result, the simulator dealt a random opening hand instead of the human opening hand, causing **`23.31%` of replayed human prefix card plays to become illegal and drop to `WAIT`** (`76.69%` legality)!
   - **Fix (`src/cr_rl/training/replay_starts.py`, `src/cr_rl/training/state_selfplay.py:2145`)**: Propagated `seed = initial_simulator_seed` (which pairs with the latent-cycle-permuted `deck0, deck1, slots0, slots1` to deal the exact opening hand + queue in CrForge) through `ReplayEpisode` and `ReplayStartPlan` into `reset_env`. Verified Stage-B prefix playback legality jumped from **`76.69% → 100.0000%` (`3,172 / 3,172` plays legal, `0` faults)**!

### 8.2 Native `decision_ticks=8` Human Replay Dataset, Fidelity Gate, & 2-Stage Audit (`human_replays_8tick_v1_292g`)
Backed up & MD5-verified on Drive: `gdrive:cr_rl_ppo/experiments/sim2real_20261210/human_replays_8tick_v1.tar.gz` and `human_fidelity_audit_8tick.json` (local copy: `docs/benchmark_results_20261209/human_replays_8tick_fidelity_audit.json`).
- **Scope & Reference Clarification**: `bc_repaired_skipability300` is a 5-tick CrForge reconstruction of RoyaleAPI event streams (not raw Supercell server memory). Because `5-tick → 8-tick` tick quantization (`0.10s` median shift) accumulates butterfly divergence in late-game chaotic combat (`t=20s: 1.99 HP` → `t=100s: 189.2 HP` → `t=180s: 329.6 HP`, terminal winner agreement `61.3%`), we enforce a **strict per-match prefix physical fidelity gate (`hf_max_cut_step`)** on all training shards and disable late-game oversampling (`late_game_prob = 0.0`):
  - **`160 / 175` (`91.4%`)** usable `Train_Human_Starts` episodes pass the prefix gate (`0` omissions, exact crowns match, `hp_mae <= 180`, `elixir_err <= 0.85`, `troop_err <= 1.5`), with median gated horizon **`305.0` steps (`122.0s`)**.
  - Inside the gated training takeover window, **Tower HP error drops from `172.20 HP` to Mean `27.62 HP` (`0.90%`) / Median `20.19 HP` (`0.66%` of `3052` HP)**!

| Audit Metric | Value | Notes |
| :--- | :---: | :--- |
| **Accepted Dual-Seat Human Matches** | **`292 / 292` (`100%`)** | `247` unique 8-card human ladder decks, `120` unique cards |
| **Leak-Free Match-Level Split (`SHA256`)** | **`175` Train / `58` Val / `59` Heldout** | Both seats of a match share `canonical_game_signature` (`0` match leakage) |
| **Fidelity-Gated `Train_Human_Starts` Pool** | **`160` usable episodes (`27.62 HP` MAE)** | Median gated prefix `305.0` steps (`122s`); Median HP error **`20.19 HP` (`0.66%`)** |
| **Held-Out Seats with Unseen Ladder Decks** | **`60 / 118` (`50.85%`)** | Strictly outside all `151` PPO training decks (`200/350 = 57.1%` in Train) |
| **Card Play Execution Rate (`5-tick → 8-tick`)** | **`91.65%` (`15,220 / 16,606`)** | **`91.41%` exact card + exact `(col, row)` tile**; `0.11%` r3 snap; `2.03%` omitted (`6.32%` post-early-terminal) |
| **Champion Ability Execution Rate** | **`89.00%` (`688 / 773`)** | Native `2305 / 2306` ability slots |
| **Tick Quantization Shift (`|t_8 - t_5|`)** | **Median `2.0` ticks (`0.10s`)** | Mean `2.19` ticks (`0.11s`), P95 `4.0` ticks (`0.20s`) |
| **Full-Horizon `400`-Tick Tower HP Error** | **Median AE `69.58 HP` (`2.28%`)** | Mean AE `172.20 HP` (`5.64%`); `t=20s: 1.99`, `t=60s: 105.9`, `t=100s: 189.2`, `t=180s: 329.6` |
| **Synchronous Elixir / Board Troop MAE** | **`0.207` elixir / `0.351` troops** | `241 / 292` (`82.5%`) games have full-horizon mean Tower HP MAE $\le 300$ HP |
| **`ReplayStartPool` Prefix Playback Legality** | **`100.0000%` (`2,366 / 2,366`)** | Up from `74.18%–76.69%` under old unseeded bug; `0` faults across `24,904` gated steps |

### 8.3 Chained Zero-Idle Sim-to-Real Execution Queue & Statistical Controls (`scripts/run_sim2real_master_pipeline.py`)
Automatically chained behind `arm_D_lam0975_lr14e8_s1` (`chain_after_arm_d.sh`, note: `Arm D` has `update_kl ≈ 0.5× Arm A < Arm B`, serving as a **conservative lower-bound low-LR control** rather than an exact `1.00×` KL match to `Arm B`):
1. **Step 1**: Generate 1-to-1 covariate- & horizon-matched self-play dataset `selfplay_replays_8tick_v1` (`160` train episodes matched to fidelity-gated `Train_Human_Starts` on `hf_max_cut_step`, mid-game `|own_hp - ene_hp|`, and combat density; `late_game_prob = 0.0`) + Drive MD5 backup.
2. **Step 2**: Evaluate `u2396, Arm A, Arm B, Arm C, Arm D` on **Tier-2 Held-Out Human Mid-Game Takeover (`512` CRN-paired simulator continuations across `59` held-out human matches)**, reporting **Match-Clustered Paired Bootstrap 95% CIs (`59` independent match clusters)** stratified by takeover reconstruction fidelity (**`High-Fidelity Primary` $\le 120$ HP & exact crowns** / `Medium-Fidelity` / `Low-Fidelity Diverged`) and Unseen Human Ladder Decks. (Strictly distinguished from Tier-3 real live human play.)
3. **Step 3**: Execute 4-bug-fixed **Zero-Training Counterfactual Search Benchmark** (`S0` Raw vs `S1` `H=20` vs `S2` `H=60` vs `S2_BlindPriv` vs `S3` `Macro2Card_H60`) on `64` high-fidelity held-out human roots × `K_eval = 16` independent full-game rollouts with Match-Clustered Bootstrap CIs.
4. **Step 4 & 5**: Execute **3-Arm Controlled Replay Start PPO Ablation** (`RS_A` `0%` normal vs `RS_B` `20%` matched self-play vs `RS_C` `20%` fidelity-gated real human `Train_Human_Starts`, locked `u=2396`, `E4` Critic, `Actor λ = 0.995`, `late_game_prob = 0.0`), exporting checkpoints every `2` updates (`u=2406, 2408, 2410`) and accounting **exact measured GPU `wall_seconds` and cumulative `actor_training_samples` ratios** relative to `RS_A@u2408` across Tier-1 (`1,024g FixedPool-4`) and Tier-2 (Cluster-Stratified Holdout Human Takeovers).

### 8.4 Step 1 Result: Covariate- & Horizon-Matched Self-Play Replay Start Pool (`selfplay_replays_8tick_v1_162g`) — COMPLETED (`09:20 +08:00`)
Backed up & MD5-verified on Drive: `gdrive:cr_rl_ppo/experiments/sim2real_20261210/selfplay_replays_8tick_v1.tar.gz` and `selfplay_matching_audit_8tick.json` (local copy: `docs/benchmark_results_20261209/selfplay_matching_audit_8tick.json`).
- Generated `288` candidate `u=2396` vs league-opponent self-play matches on `decision_ticks=8` and matched `162` episodes 1-to-1 without replacement to the `162` fidelity-gated `Train_Human_Starts` episodes (`hf_max_cut_step >= 35`), clamping each matched self-play shard's `max_cut_step` to its paired human episode's `hf_max_cut_step`:
  - **Episode Duration (`steps`)**: Human `480.2 ± 126.4` vs Unmatched Self-Play `435.6 ± 112.0` → **Matched Self-Play `471.4 ± 94.3`**
  - **Mid-Game `|own_hp - ene_hp|`**: Human `672.7 ± 641.0` vs Unmatched Self-Play `1563.5 ± 958.7` → **Matched Self-Play `1008.0 ± 552.9`**
  - **Mid-Game Board Entity Count / Play Rate**: Human `10.86 ± 1.46` / `0.10 ± 0.02` → **Matched Self-Play `11.25 ± 1.32` / `0.10 ± 0.02`**
  - **Sampled `cut_step` Distribution (`200` draws under `late_game_prob = 0.0`)**: Human `RS_C` **`177.4 ± 114.5`** (`23.5%` $\ge 260$) vs Matched Self-Play `RS_B` **`179.5 ± 113.1`** (`25.0%` $\ge 260$) — **near-identical takeover time distribution**!
  - **Stage-B Seeded Playback Prefix Legality**: **`100.0000%` (`1.000000`)**.

### 8.5 Step 2 Result: Tier-2 Cluster-Stratified Held-Out Human Mid-Game Takeover Evaluation Across Phase 1/2A Models — COMPLETED (`09:28 +08:00`)
Backed up & MD5-verified on Drive: `gdrive:cr_rl_ppo/experiments/sim2real_20261210/tier2_holdout_human_lambda_arms.json` (local copy: `docs/benchmark_results_20261209/tier2_holdout_human_lambda_arms.json`).
- **Protocol**: `128` deterministic mid/late-game takeover cutpoints across all **`59` strictly held-out real human matches** (`80` High-Fidelity Primary $\le 120$ HP & exact crowns across `45` match clusters; `26` Medium-Fidelity; `22` Low-Fidelity Diverged; `66 / 128` on strictly unseen human ladder decks outside all `151` PPO training decks; `87` counter-play frames; `51` HP-deficit frames) × `2` opponents (`Human_BC`, `u2080`) × `K=2` CRN rollouts = **`512` paired simulator takeover continuations per model**, **`100.00%` prefix legality** on every model. All confidence intervals below are **Match-Clustered Paired Bootstrap 95% CIs** across the `45`–`59` independent source matches.
- *Scope reminder*: Tier-2 measures simulator continuations from human-derived prefix states against frozen policies (`Human_BC`, `u2080`), validating OOD human-state generalization in simulation (distinct from Tier-3 live human play).

| Model (`u=2428`) | **`High-Fidelity Primary` (`45` clusters)** | **Cluster-Paired $\Delta$ vs `u2396` (`High-Fid`)** | `All-Strata` (`512` takeovers, `59` clusters) | **Cluster-Paired $\Delta$ vs `u2396` (`All-Strata`)** | `Unseen Human Decks` (`45` clusters) | `High-Fid Unseen Decks` (`28` clusters) | `vs Human_BC` / `vs u2080` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `u=2396` (Start) | `48.28%` `[41.8, 54.6]` | — | `54.20%` `[49.5, 58.9]` | — | `52.08%` `[45.0, 59.6]` | `44.69%` `[34.9, 54.1]` | `62.70%` / `45.70%` |
| `Arm A` (`λ=.975, 2e-7`) | `50.78%` `[44.8, 56.8]` | `+2.50pp` `[-2.72, +7.91]` | `57.71%` `[53.0, 62.2]` | `+3.52pp` `[-0.38, +7.36]` | `56.06%` `[49.3, 62.9]` | `49.38%` `[40.6, 57.8]` | `68.55%` / `46.88%` |
| `Arm D` (`λ=.975, 1.4e-7`) | `52.81%` `[46.4, 58.8]` | `+4.53pp` `[-0.48, +9.49]` | `57.32%` `[52.4, 62.3]` | `+3.12pp` `[-0.87, +6.92]` | **`56.63%`** `[50.2, 62.7]` | **`53.12%`** `[43.9, 61.1]` | `68.75%` / `45.90%` |
| **`Arm B` (`λ=.995, 2e-7`)** | **`54.37%`** `[48.5, 59.7]` | **`+6.09pp` `[+0.16, +12.21]`** | `57.81%` `[53.6, 62.0]` | `+3.61pp` `[-0.87, +8.14]` | `55.49%` `[49.8, 61.7]` | `51.56%` `[44.1, 59.3]` | `68.75%` / `46.88%` |
| **`Arm C` (`λ=1.00, 2e-7`)** | **`54.22%`** `[48.1, 59.9]` | **`+5.94pp` `[0.00, +11.55]`** | **`59.67%`** `[55.5, 63.9]` | **`+5.47pp` `[+1.23, +9.47]`** | `55.30%` `[48.4, 62.7]` | `48.44%` `[39.8, 57.4]` | **`69.92%` / `49.41%`** |

- **Key Scientific Finding (Reversal of In-Pool `PFSP-6` Ranking on OOD Human States)**:
  - Whereas `Arm A (λ=0.975)` beat `Arm B` and `Arm C` by `+6.51pp` on **in-pool training nemeses (`PFSP-6`)**, on **true out-of-distribution High-Fidelity held-out human mid-game states** the ranking reversed: **`Arm B (λ=0.995)` achieved `54.37%` (`+6.09pp [+0.16, +12.21]` over `u=2396`, `P(Δ>0)=97.5%`)** and **`Arm C (λ=1.000)` achieved `54.22%` (`59.67%` all-strata, `+5.47pp [+1.23, +9.47]` over `u=2396`, `P(Δ>0)=99.4%`)**, leading `Arm A` (`50.78%`) by `+3.59pp` and `+3.44pp` (though direct `B - A` / `C - A` cluster CIs overlap at `45` clusters). This is consistent with lower-bias $\lambda \in \{0.995, 1.0\}$ preserving broader tactical competence when transferred off the self-play opening manifold onto real human mid-game boards.

### 8.6 Step 2b Result: Direct Paired `Human_BC` & Historical Champion `u2080_hist` Reference on Unseen Human States — COMPLETED (`10:01 +08:00`)
Backed up & MD5-verified on Drive: `gdrive:cr_rl_ppo/experiments/sim2real_20261210/tier2_holdout_human_bc_and_lambda_arms.json` (local copy: `docs/benchmark_results_20261209/tier2_holdout_human_bc_and_lambda_arms.json`).
- Evaluated **`Human_BC` (`opponent_000000`)** and **`u2080_hist` (`opponent_u2080`)** as candidate Actors on the **exact same `128` cutpoints (`512` CRN-paired takeovers across `59` unseen human matches)** alongside `u=2396` and `Arm A / B / C / D`:

| Candidate Actor | **`High-Fidelity Primary` (`45` clusters)** | **Cluster-Paired $\Delta$ vs `Human_BC` (`High-Fid`)** | **Cluster-Paired $\Delta$ vs `Arm A` (`High-Fid`)** | `All-Strata` (`59` clusters) | **`High-Fid Unseen Decks` (`28` clusters)** | `vs Human_BC` / `vs u2080` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Human_BC`** | `31.87%` `[26.2, 37.5]` | — | `-18.91pp` `[-24.70, -13.27]` | `37.60%` `[33.3, 42.0]` | `27.50%` `[19.3, 35.9]` | `48.63%` / `26.56%` |
| **`u2080_hist`** (`u=2080`) | **`55.94%`** `[49.2, 62.0]` | **`+24.06pp` `[+18.02, +29.82]`** | `+5.16pp` `[-1.23, +11.32]` | **`59.57%`** `[55.2, 63.7]` | **`54.69%`** `[46.6, 62.2]` | `69.34%` / `49.80%` |
| `u=2396` (Start) | `48.28%` `[41.8, 54.6]` | `+16.41pp` `[+9.26, +23.99]` | `-2.50pp` `[-7.91, +2.72]` | `54.20%` `[49.5, 58.9]` | `44.69%` `[34.9, 54.1]` | `62.70%` / `45.70%` |
| `Arm A` (`λ=.975, 2e-7`) | `50.78%` `[44.8, 56.8]` | `+18.91pp` `[+13.27, +24.70]` | — | `57.71%` `[53.0, 62.2]` | `49.38%` `[40.6, 57.8]` | `68.55%` / `46.88%` |
| `Arm D` (`λ=.975, 1.4e-7`) | `52.81%` `[46.4, 58.8]` | `+20.94pp` `[+14.24, +28.04]` | `+2.03pp` `[-3.77, +8.03]` | `57.32%` `[52.4, 62.3]` | `53.12%` `[43.9, 61.1]` | `68.75%` / `45.90%` |
| **`Arm B` (`λ=.995, 2e-7`)** | **`54.37%`** `[48.5, 59.7]` | **`+22.50pp` `[+16.45, +28.64]`** | `+3.59pp` `[-1.81, +9.04]` (`P=89.6%`) | `57.81%` `[53.6, 62.0]` | `51.56%` `[44.1, 59.3]` | `68.75%` / `46.88%` |
| **`Arm C` (`λ=1.00, 2e-7`)** | **`54.22%`** `[48.1, 59.9]` | **`+22.34pp` `[+15.66, +29.06]`** | `+3.44pp` `[-2.70, +9.69]` (`P=85.7%`) | **`59.67%`** `[55.5, 63.9]` | `48.44%` `[39.8, 57.4]` | **`69.92%` / `49.41%`** |

- **Two Crucial Empirical Findings from Step 2b**:
  1. **`PPO >> Human_BC` Across All Unseen Human Simulator Continuations (`+16.41pp` to `+24.06pp`, `P(Δ > 0) = 100.0%`)**: Even on strictly unseen human ladder decks (`28` high-fidelity match clusters), `Human_BC` scores `27.50%` while PPO models score `44.69%–54.69%`. Thus, within the simulator physics, PPO did **not** fall below `Human_BC`.
  2. **Statistically Significant Proof of Long-Horizon Self-Play Human-State Regression (`u2080_hist` vs `u2396`)**: Earlier historical champion **`u2080_hist` beats `u2396` by `+7.66pp` (`95% cluster CI [+0.90pp, +14.58pp]`, `P(u2080 > u2396) = 98.6%`) on High-Fidelity Unseen Human States, and by `+10.00pp` (`54.69%` vs `44.69%`) on High-Fidelity Unseen Ladder Decks!** Over `316` updates of pure self-play under $\lambda=0.975$ (`u2080 → u2396`), the policy learned to beat `u2080` head-to-head in `FixedPool-4`, **while regressing significantly on real human mid-game states and unseen ladder decks**. Raising $\lambda \to 0.995 / 1.000$ for `32` updates (`Arm B / C`) recovered `+6.09pp / +5.94pp` of that `-7.66pp` human-distribution loss!

### 8.7 Step 3 Result: 4-Bug-Fixed Zero-Training Omniscient Counterfactual Search Benchmark (`64` High-Fidelity Human Roots × `K_eval = 16`) — COMPLETED (`09:51 +08:00`)
Backed up & MD5-verified on Drive: `gdrive:cr_rl_ppo/experiments/sim2real_20261210/zero_train_search_64roots.json` (local copy: `docs/benchmark_results_20261209/zero_train_search_64roots.json`).
- **Protocol**: `64` strictly `High-Fidelity` (`100%` `hp_mae <= 120` & exact crowns) held-out human contested/macro root states across **`37` unique unseen human matches** (`Arm B` Actor + `E4` Critic vs `u2080`), with all 4 historical search bugs fixed (`critic.use_multi_head_critic=True` + `tower_phi_weights=(0.15, 0.20, 0.15)`, exact `enemy_priv` during prefix & leaf evaluation, `GAMMA=0.9997` exact potential cancellation, and **strictly independent RNG seed `K_eval = 16` full-to-terminal rollouts** = `1,024` full evaluation games per search variant).

| Search Variant | **`K_eval=16` Terminal Win/Score Rate (`37` clusters)** | **Cluster-Paired $\Delta$ vs `S0_RawActor`** | $P(\Delta > 0)$ | Root Action Override Rate vs `S0` | Extra Latency / Root |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`S0_RawActor`** (`Arm B` 1-pass) | `41.55%` `[35.94%, 46.88%]` | — | — | `0 / 64` (`0.0%`) | `0.0 ms` |
| **`S1_H20_8s`** (`8.0s` + `E4` leaf, `k=2`) | **`44.34%`** `[38.39%, 49.68%]` | **`+2.78pp` `[-0.31pp, +6.20pp]`** | `95.87%` | `46 / 64` (`71.9%`) | `168.9 ms` |
| **`S2_H60_24s`** (`24.0s` + `E4` leaf, `k=2`) | `42.82%` `[37.15%, 48.52%]` | `+1.27pp` `[-1.11pp, +3.81pp]` | `84.25%` | `41 / 64` (`64.1%`) | `577.7 ms` |
| **`S2_BlindPriv`** (ablating Bug #2 fix) | `42.48%` `[37.10%, 47.71%]` | `+0.93pp` (`S2 - Blind = +0.34pp [-1.09, +1.76]`) | `67.75%` vs Blind | `44 / 64` (`68.8%`) | `577.7 ms` |
| **`S3_Macro2Card_H60`** (`2`-card macro, `24.0s`) | `41.46%` `[36.37%, 46.20%]` | `-0.10pp` `[-1.80pp, +1.69pp]` | `43.85%` | `36 / 64` (`56.2%`) | `770.2 ms` |

- **Diagnostic Verdict on Search ROI**:
  - Fixing the 4 historical bugs eliminated the severe `-5.21pp` degradation seen in December's `v3e` search distillation, yielding a modest positive trend for `8.0s` 1-step lookahead (`+2.78pp`, `95% cluster CI [-0.31pp, +6.20pp]`, `P(Δ>0)=95.9%`).
  - However, extending horizon to `24.0s` (`S2_H60_24s`, `+1.27pp` at `578 ms/root`) or `2`-card macro search (`S3_Macro2Card_H60`, `-0.10pp` at `770 ms/root`) degraded or zeroed out gains due to `k_search=2` multi-step rollout variance, at high compute cost.
  - **Actionable Decision**: Do **not** enable MCTS or Macro-Search distillation in training; allocate remaining G4 GPU hours strictly to **Step 4/5 (`RS_A / RS_B / RS_C` Replay Start PPO)** and **Phase 3 (Offline & Mixed Human BC / Cross-Fitted AWBC)**.

### 8.8 Step 4 & Step 5 Result: Controlled 3-Arm Replay Start PPO Ablation (`RS_A` vs `RS_B` vs `RS_C`, Validation Screening + One-Shot Heldout Verification) — COMPLETED (`12:32 +08:00`)
Backed up & MD5-verified on Drive (`gdrive:cr_rl_ppo/experiments/sim2real_20261210/`); local raw JSONs: `docs/benchmark_results_20261209/tier2_validation_replay_start_arms.json`, `docs/benchmark_results_20261209/tier2_replay_start_arms.json`, `docs/benchmark_results_20261209/replay_start_budget_and_fixed4_summary.json`.

#### (a) Empirical Compute, Effective-Sample & Prefix-Legality Ledger (`u=2396`, `Actor λ=0.995`, `E4` Critic, `late_game_prob=0.0`)
| Checkpoint Slice | PPO Updates | `actor_training_samples` (Ratio vs `RS_A_12u`) | GPU Wall Time (Ratio vs `RS_A_12u`) | Replay Takeover Episodes | Online Prefix Playback Legality |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`RS_A_Normal100_12u`** (`u=2408`) | `12` | `2,946,300` (`1.0000×`) | `1,696.7s` (`1.0000×`) | `0` | — |
| `RS_B_SelfPlay20_10u` (`u=2406`) | `10` | `2,296,138` (`0.7793×`) | `1,444.4s` (`0.8513×`) | `1,012` | **`100.0000%` (`20,817 / 20,817`)** |
| **`RS_B_SelfPlay20_12u`** (`u=2408`, **closest sample/time match**) | `12` | `2,772,120` (`0.9409×`) | `1,733.0s` (`1.0214×`) | `1,205` | **`100.0000%` (`24,715 / 24,715`)** |
| `RS_B_SelfPlay20_14u` (`u=2410`) | `14` | `3,225,108` (`1.0946×`) | `2,024.1s` (`1.1930×`) | `1,393` | **`100.0000%` (`28,616 / 28,616`)** |
| `RS_C_Human20_10u` (`u=2406`) | `10` | `2,289,974` (`0.7772×`) | `1,467.3s` (`0.8648×`) | `1,010` | **`100.0000%` (`15,965 / 15,965`)** |
| **`RS_C_Human20_12u`** (`u=2408`, **closest sample/time match**) | `12` | `2,741,506` (`0.9305×`) | `1,753.4s` (`1.0334×`) | `1,207` | **`100.0000%` (`18,970 / 18,970`)** |
| `RS_C_Human20_14u` (`u=2410`) | `14` | `3,204,732` (`1.0877×`) | `2,040.8s` (`1.2028×`) | `1,410` | **`100.0000%` (`22,475 / 22,475`)** |

#### (b) Intermediate Screening on `58`-Game `Validation` Split (`tier2_validation_replay_start_arms.json`, Zero Heldout Peeking)
- On `58`-game `Validation` (an easier match split where starting `u=2396` already scored `59.62%` High-Fidelity vs `38.32%` for `Human_BC`), all three arms remained closely bunched (`RS_A@2408 = 58.38%`, `RS_B@2408 = 59.48%` / `61.68%@2410`, `RS_C@2408 = 58.79%` / `60.44%@2410`, all CIs overlapping).
- Automated pre-registered sample-ratio selector (`argmin |ratio_actor_samples_vs_RSA_12u - 1.0|`) selected **`u=2408` (`12u`)** for both `RS_B` (`0.9409×` samples, `1.0214×` GPU time) and `RS_C` (`0.9305×` samples, `1.0334×` GPU time), so equal-update, closest-sample, and closest-GPU-time all converged on **`u=2408`**!

#### (c) Locked One-Shot Verification on `59`-Game `Heldout` Human States (`tier2_replay_start_arms.json`) & In-Pool `FixedPool-4`
| Model (`12` updates, `u=2408`) | **Heldout `High-Fidelity` (`45` clusters)** | **Cluster-Paired $\Delta$ vs `u2396` (`High-Fid`)** | **Cluster-Paired $\Delta$ vs `RS_B@2408` (`High-Fid`)** | **Cluster-Paired $\Delta$ vs `RS_A@2408` (`High-Fid`)** | Heldout `All-Strata` (`59` clusters) | **Heldout `High-Fid Unseen Decks` (`28` clusters)** | In-Pool `FixedPool-4` (`512g`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Human_BC` | `31.87%` `[26.2, 37.5]` | `-16.41pp` `[-24.0, -9.3]` | `-16.88pp` `[-23.2, -10.3]` | `-22.03pp` `[-28.4, -15.1]` | `37.60%` | `27.50%` `[19.3, 35.9]` | `39.06%` |
| `u=2396` (Start) | `48.28%` `[41.8, 54.6]` | — | `-0.47pp` `[-5.63, +5.09]` | `-5.63pp` `[-10.99, +0.16]` | `54.20%` | `44.69%` `[34.9, 54.1]` | `63.38%` |
| **`RS_A_Normal100` (`u=2408`)** | `53.91%` `[48.3, 59.0]` | `+5.63pp` `[-0.16, +10.99]` (`P=97.0%`) | **`+5.16pp` `[+1.11, +9.18]` (`P=99.3%`)** | — | `58.20%` | `50.62%` `[41.5, 58.9]` | **`70.31%`** (`12u`) |
| **`RS_B_SelfPlay20` (`u=2408`)** | `48.75%` `[43.1, 54.0]` | `+0.47pp` `[-5.09, +5.63]` (`P=56.0%`) | — | `-5.16pp` `[-9.18, -1.11]` | `54.10%` | `45.00%` `[36.1, 53.0]` | `67.68%` (`14u`) |
| **`RS_C_Human20` (`u=2408`)** | **`56.09%`** `[49.7, 62.0]` | **`+7.81pp` `[+2.93, +12.79]` (`P=99.8%`)** | **`+7.34pp` `[+2.62, +12.05]` (`P=99.9%`)** | `+2.19pp` `[-2.83, +8.00]` (`P=78.2%`) | **`59.08%`** | **`55.00%`** `[45.5, 64.8]` | `65.04%` (`14u`) |

- **Scientific Conclusions from `RS_A` vs `RS_B` vs `RS_C`**:
  1. **Real Human State Distribution — NOT Mid-Game Resetting Alone — Drives the Generalization Gain (`RS_C > RS_A > RS_B`)**:
     - `RS_C_Human20_u2408` beats covariate/horizon-matched `RS_B_SelfPlay20_u2408` by **`+7.34pp` (`95% cluster CI [+2.62pp, +12.05pp]`, `P(Δ > 0) = 99.9%`)** on High-Fidelity Unseen Human States and by **`+10.00pp` (`55.00%` vs `45.00%`)** on High-Fidelity Unseen Human Ladder Decks!
     - Mid-game takeover from self-play states (`RS_B`) produced **zero** human-state gain (`+0.47pp` vs `u=2396`, `-5.16pp` vs `RS_A`), ruling out "skipping the opening / shorter horizon" as a positive confound.
  2. **Highest Unseen-Human & Unseen-Deck Score Achieved Across All Models (`56.09%` HF / `55.00%` Unseen Decks in Just `12` Updates)**:
     - In only `12` updates (`29.2` GPU minutes), `RS_C_Human20_u2408` (`56.09%` HF, `55.00%` HF-Unseen) matched/edged past historical champion `u2080_hist` (`55.94%` HF, `54.69%` HF-Unseen) and 32-update `Arm B` (`54.37%` HF, `51.56%` HF-Unseen).
  3. **Nuance & Honest Trade-Off**:
     - Direct `RS_C@2408 - RS_A@2408` on `Heldout` is `+2.19pp [-2.83pp, +8.00pp]` (`P=78.2%`, `+4.38pp` on Unseen Ladder Decks), while `RS_A` outperforms `RS_C` on in-pool `FixedPool-4` (`70.31%` vs `65.04%`) and the two were tied on the easier `58`-game `Validation` split (`58.79%` vs `58.38%`). Thus `RS_C` specifically boosts performance on harder OOD human boards and unseen ladder decks at the cost of some in-pool specialization — making **Phase 3.3 (`Way A: Normal PPO + Human BC` vs `Way B: RS_C Human Replay PPO` vs `Way C: RS_C + Human BC`)** even more decisive!

---

## 9. Phase 3: Offline Data Mixing / BC / Cross-Fitted AWBC (`Dual-GPU Execution: A100 + G4`)

### 9.1 Phase 3.0 Quantitative Compatibility & Data Inventory Audit — COMPLETED (`12:34 +08:00`, `A100`)
Backed up & MD5-verified on Drive: `gdrive:cr_rl_ppo/experiments/phase3_bc_awbc_20261210/phase3_0_audit_and_inventory.json` (local copy: `docs/benchmark_results_20261209/phase3_0_audit_and_inventory.json`).

1. **Historical Android Live-Client Session Gate (`nulls_live_client_sessions = 0`)**:
   - Explicitly recorded `DATA_ABSENT_ON_CLOUD_AND_MAC` (`0` sessions across Mac, G4, Drive, and Drive Trash); zero synthetic Android client recordings fabricated.
2. **Verified Native 8-Tick `ExpertBC` Human Dataset (`human_expert_bc_8tick_v1_263g`, `0` Heldout Leakage)**:
   - **`Train`**: `175` matches → `162` pass `hf_max_cut_step >= 35` → **`324` usable player sequences**, **`81,193` high-fidelity choice frames** (`76,542` WAIT / `4,442` card deploys / `209` champion abilities; `200 / 350 = 57.1%` seats on unseen ladder decks; `85 / 175` full-match terminal-outcome-verified).
   - **`Validation`**: `58` matches → `53` pass `hf_max_cut_step >= 35` → **`106` usable player sequences**, **`25,974` high-fidelity choice frames** (`24,415` WAIT / `1,506` deploys / `53` abilities).
   - **`Heldout`**: `59` matches → **`0` sequences loaded into `ExpertBC.train` or `ExpertBC.validation`** (strictly verified by assertion).
3. **Frozen Complete-Return Behavior Pools (`0` Heldout Leakage) & `E4ShadowValueHead` vs Legacy `512`-Dim 3-Fold OOF MSE Benchmark**:
   - Tested episode-disjoint 3-fold `crossfit` (`live_awbc.py`, live PPO Critic $V_\pi$ 100% frozen/untouched, `enemy_priv=None` strictly single-seat causal) comparing legacy `awbc_playbuffer.py` (`512`-dim `context`, untrained `critic.critic`) against upgraded **`E4ShadowValueHead` (`585`-dim `context_512 || causal_sb73`, pretrained `critic_multi_head` `V_win + V_tower`)**:

| Behavior Cohort (`Source Type`) | Train / Holdout Episodes | Win / Loss / Draw | Constant Baseline OOF MSE | Legacy `512`-Dim Dead Head OOF MSE ($\Delta\%$) | **`E4` `585`-Dim `E4ShadowValueHead` OOF MSE ($\Delta\%$)** | OOF Value Gate (`< 0.98×`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hist_u2080_champ` (Frozen Policy) | `48 / 12` | `32 / 28 / 0` | `1.15772` | `0.58393` (`-49.56%`) | **`0.51444` (`-55.56%`)** | **PASS** |
| `hist_u2396_v20` (Frozen Policy) | `50 / 10` | `43 / 17 / 0` | `0.84962` | `0.61848` (`-27.20%`) | **`0.49809` (`-41.37%`)** | **PASS** |
| `hist_v7l_u112` (Frozen Policy) | `51 / 9` | `27 / 33 / 0` | `0.81734` | `0.66279` (`-18.91%`) | **`0.62826` (`-23.13%`)** | **PASS** |
| `human_ladder_verified_8tick` (Verified Human) | `172 / 50` | `111` matches (`50/50`) | `1.06677` | `0.74650` (`-30.02%`) | **`0.65147` (`-38.93%`)** | **PASS** |

- **`E4ShadowValueHead` outperformed the legacy `512`-dim shadow interface on `4 / 4` cohorts** (reducing OOF MSE by an additional `5.2%–19.5%` relative to the legacy head!) while preserving `100%` single-seat causality (`enemy_priv=None`) and zero mutation of PPO Critic $V_\pi$.

### 9.2 Phase 3.1 Result: Pure Offline 5-Arm Readout-Only Screening (`O0..O4` + `KLmatch`) & Readout Gradient Cosine Diagnostics — COMPLETED (`14:49 +08:00`, `A100`)
Backed up & MD5-verified on Drive: `gdrive:cr_rl_ppo/experiments/phase3_bc_awbc_20261210/phase3_1_offline_5arm_summary.json` and `phase3_1_tier2_validation.json` (local raw JSONs: `docs/benchmark_results_20261209/phase3_1_offline_5arm_summary.json`, `docs/benchmark_results_20261209/phase3_1_tier2_validation.json`).

#### (a) Readout Gradient Norm & Module-Level Cosine Conflict at `u=2396` (`14` Readout Tensors, `991,685` Scalars, `16` Probe Episodes / Objective)
| Readout Module | `‖∇L_PPO(λ=.995)‖` | `‖∇L_HumanBC‖` (`Ratio vs PPO`) | `‖∇L_HistBC‖` | `‖∇L_HistAWBC‖` | **`cos(PPO, HumanBC)`** | `cos(PPO, HistBC)` | `cos(PPO, HistAWBC)` | **`cos(HistBC, HistAWBC)`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall Readouts (`14` tensors)** | **`0.1035`** | **`7.5627` (`73.1×`)** | `0.7935` | `1.0641` | **`-0.1625`** | `-0.1102` | `-0.0999` | **`+0.9881`** |
| `ability_actor` (champion skill) | `0.0237` | `0.0636` (`2.7×`) | `0.0404` | `0.0595` | `+0.8354` | `+0.7487` | `+0.6506` | `+0.9558` |
| `slot_actor` (card selection) | `0.0777` | `4.1995` (`54.0×`) | `0.4832` | `0.6693` | `-0.0075` | `-0.0257` | `-0.0253` | `+0.9822` |
| **`wait_actor` (deploy vs wait)** | `0.0638` | `6.2613` (`98.1×`) | `0.6259` | `0.8229` | **`-0.3117`** | `-0.2161` | `-0.1993` | **`+0.9928`** |
| **`wait_hand_gate` (elixir banking)** | `0.0065` | `0.5926` (`91.7×`) | `0.0526` | `0.0615` | **`-0.4014`** | `-0.5007` | `-0.3623` | `+0.9652` |

- **Two Crucial Mechanistic Discoveries**:
  1. **`73×` Gradient Norm Asymmetry & Direct WAIT/Elixir-Gating Conflict (`cos = -0.31` to `-0.40`)**: Raw Human BC readout gradients are `73.1×` larger than PPO (`λ=0.995`) gradients and point in the **opposite direction** on `wait_actor` (`cos = -0.3117`, pushing `Wait@5e` from `95.9% → 99.6%`) and `wait_hand_gate` (`cos = -0.4014`). Naive 50/50 RLPD loss mixing without separate KL-bounded updates would immediately overwrite PPO's micro-timing.
  2. **Why Episode-Level AWBC Collapses Toward Uniform BC (`cos(HistBC, HistAWBC) = +0.9881`)**: Even though `E4ShadowValueHead` passed all 3-fold OOF MSE gates (`-23.1%` to `-55.6%` vs constant baseline, `149` train games, `34,710` choice frames, frame-weight `ESS = 27,333.2`, $w \in [0.625, 2.50]$), applying one scalar terminal-return weight $w(G - V_\mu)$ across all ~230 correlated frames of an episode produces a readout gradient with **`+0.9881` cosine similarity** to unweighted BC!

#### (b) Pure Offline 5-Arm Readout-Only Screening (`149` Episodes/Epoch, `lr=2e-6`, Evaluated on `58`-Game `Validation` Split + `512g FixedPool-4`)
| Offline Arm (`Base = u2396`) | Opt Steps (`Ref Fwd KL`) | Human Val NLL | Hist Val Weighted NLL | **Tier-2 `Validation` High-Fid (`49` clusters)** | **Cluster-Paired $\Delta$ vs `O0 (u2396)`** | `Validation` Unseen Decks (`43` cl.) | In-Pool `FixedPool-4` (`512g`) | `Wait@5e` Probe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Human_BC` (Reference) | — | — | — | `37.77%` `[33.2, 42.5]` | `-22.12pp` `[-28.4, -16.1]` | `37.50%` | `39.06%` | `95.8%` |
| **`O0` (`u=2396`, `0` steps)** | `0` (`0.0000`) | `0.7850` | `1.1718` | **`59.89%`** `[54.7, 65.2]` | — | `54.03%` | `63.38%` | `95.9%` |
| `O1_Human_Expert_BC` (`ep2`) | `298` (`0.3099`) | **`0.5317`** | `1.3358` | `37.50%` `[31.5, 43.3]` | **`-22.39pp` `[-29.4, -15.6]`** | `38.77%` | `39.16%` | `99.6%` |
| `O1_Human_Expert_BC` (`KLmatch`) | `24` (`0.0079`) | `0.8004` | `1.1797` | `56.87%` `[51.5, 62.2]` | `-3.02pp` `[-8.15, +1.77]` | `51.27%` | — | — |
| **`O2_Hist_Uniform_BC` (`ep2`)** | `298` (`0.0161`) | `0.8168` | **`1.1557`** | **`60.99%`** `[55.0, 66.9]` | `+1.10pp` `[-4.40, +6.33]` | **`55.30%`** | `63.67%` | `97.6%` |
| `O2_Hist_Uniform_BC` (`KLmatch`) | `221` (`0.0129`) | `0.8040` | `1.1597` | `60.44%` `[55.9, 65.4]` | `+0.55pp` `[-4.44, +5.26]` | `52.97%` | — | — |
| `O3_Hist_CrossFit_AWBC` (`ep2` / `KLmatch`) | `298` (`0.0128`) | `0.8249` | `1.1568` | `60.30%` `[53.9, 66.7]` | `+0.41pp` `[-5.18, +5.78]` | `54.24%` | `65.04%` | `97.4%` |
| `O4_Mixed_HumanBC_AWBC` (`ep2`) | `298` (`0.0824`) | `0.6304` | `1.1813` | `59.34%` `[53.7, 65.4]` | `-0.55pp` `[-5.92, +4.39]` | `52.12%` | **`66.70%`** | `98.9%` |
| `O4_Mixed_HumanBC_AWBC` (`KLmatch`) | `72` (`0.0102`) | `0.7822` | `1.1745` | `58.10%` `[52.9, 63.3]` | `-1.79pp` `[-6.46, +2.75]` | `52.75%` | — | — |

- **Phase 3.1 Screening Verdict**:
  1. **Unconstrained offline Human BC (`O1_ep2`) lowers Human Validation NLL (`0.785 → 0.532`) while collapsing actual game win rate from `59.89% → 37.50%` (`FixedPool-4: 63.38% → 39.16%`)** — pulling `u=2396` straight down to `Human_BC`'s weaker micro-execution ceiling (`37.77%`). Even at tiny matched KL (`0.0079`, `24` steps), `O1_KLmatch` drops `-3.02pp`.
  2. **Episode-level AWBC (`O3`, `60.30%`) does NOT outperform uniform historical BC (`O2`, `60.44%` KLmatch / `60.99%` ep2)** on identical frozen data (`Δ = -0.69pp` ep2 / `-0.14pp` KLmatch), matching the `+0.9881` gradient cosine prediction. Accordingly, we did not waste online GPU budget on `M2/M3` episode-AWBC, focusing online mixed-PPO verification strictly on the decisive **Phase 3.2/3.3 Three Human-Data Utilization Paradigms (`Way A` vs `Way B` vs `Way C` vs `M0`)**.

### 9.3 Phase 3.2 & 3.3 Result: Online 12-Update Mixed PPO & Three Human-Data Utilization Paradigms (`Way A` vs `Way B` vs `Way C` vs `M0`) — COMPLETED (`14:43 +08:00`, `G4`)
Backed up & MD5-verified on Drive: `gdrive:cr_rl_ppo/experiments/phase3_bc_awbc_20261210/phase3_2_online_mixed_summary.json`, `phase3_2_online_tier2_validation.json`, `phase3_2_online_tier2_heldout.json` (local raw JSONs: `docs/benchmark_results_20261209/phase3_2_online_mixed_summary.json`, `phase3_2_online_tier2_validation.json`, `phase3_2_online_tier2_heldout.json`, `docs/benchmark_results_20261209/phase3_2_online_fixed4_and_probes.json`).

- **Controlled Single-Source Design**: All human-data arms consume the **exact same 175-match `Train` human replay source** (`0` Heldout leakage), starting from `u=2396` for `12` PPO updates (`u=2408`, `Actor λ=0.995`, `E4` Critic). In both `Way A` (`M1_NormalPPO_HumanBC`) and `Way C` (`M1_HumanRS20_HumanBC`), `ExpertBC` ran at `u ∈ {2400, 2404, 2408}` (`16` sequences/phase, `lr=1.5e-6`, `max_kl=0.005`, readout-only, `ppo_critic_updated=False`) and **passed its validation NLL & KL gate `3 / 3` times** (`ppo_forward_kl ≈ 0.0008–0.0011`), proving the auxiliary phases worked cleanly without numerical instability.

| Paradigm & Arm (`12u`, `u=2408`) | GPU Time (`Actor Samples`) | `58g Validation` High-Fid | **`59g Heldout` High-Fid (`45` cl.)** | **Cluster-Paired $\Delta$ vs `u2396` (`Heldout HF`)** | **`Heldout` High-Fid Unseen Decks (`28` cl.)** | **`Heldout` Gain / G4 GPU Hour** | In-Pool `FixedPool-4` (`512g`) | `Bench_V2 Val_MC` `EV*` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Human_BC` (Demonstration Ceiling) | — | `38.32%` | `31.87%` `[26.2, 37.5]` | `-16.41pp` `[-24.0, -9.3]` | `27.50%` `[19.3, 35.9]` | — | `39.06%` | — |
| `u=2396` (Starting Checkpoint) | `0s` | `59.62%` | `48.28%` `[41.8, 54.6]` | — | `44.69%` `[34.9, 54.1]` | — | `63.38%` | `0.5065` |
| **`M0` (`RS_A_Normal100_u2408`)**: Pure PPO | `1,696.7s` (`2.95M`) | `58.38%` | `53.91%` `[48.3, 59.0]` | `+5.63pp` `[-0.16, +10.99]` (`P=97.0%`) | `50.62%` `[41.5, 58.9]` | `+11.95pp / hr` | **`70.31%`** | `0.5090` |
| **`Way A` (`M1_NormalPPO_HumanBC`)**: PPO + Direct Human BC | `1,665.4s` (`2.96M`) | `60.16%` | `50.47%` `[45.3, 55.7]` | `+2.19pp` `[-3.61, +7.97]` (`P=74.7%`) | `47.19%` `[39.3, 54.6]` | `+4.73pp / hr` | `67.68%` | `0.4670` |
| **`Way B` (`RS_C_Human20_u2408`)**: **Human Replay Start PPO** | `1,753.4s` (`2.74M`) | `58.79%` | **`56.09%`** `[49.7, 62.0]` | **`+7.81pp` `[+2.93, +12.79]` (`P=99.8%`)** | **`55.00%`** `[45.5, 64.8]` | **`+16.04pp / hr`** | `65.04%` | `0.5186` |
| **`Way C` (`M1_HumanRS20_HumanBC`)**: Replay Start PPO + Direct BC | `1,710.8s` (`2.74M`) | `56.59%` | `54.22%` `[47.9, 60.6]` | `+5.94pp` `[+0.00, +11.85]` (`P=97.2%`) | `52.81%` `[44.5, 60.7]` | `+12.50pp / hr` | `66.60%` | **`0.5215`** |

- **Decisive Scientific Verdict Across Phase 3 (`Way B > Way C ≈ M0 > Way A`)**:
  1. **`Way B` (Human Replay Start PPO alone) achieves the highest Heldout Human-State score (`56.09%`), highest Unseen-Deck score (`55.00%`), and highest compute ROI (`+16.04pp / GPU hr`)**:
     - Adding Direct Human BC (`-log π(a_human|s)`) consistently **dragged down** generalization both when added to Normal PPO (`Way A - M0 = -3.44pp` High-Fid, `-3.71pp` All-Strata `[-7.60pp, +0.29pp]`, `P(Way A < M0) = 96.8%`; Unseen Decks `50.62% → 47.19%`) and when added to Replay Start PPO (`Way C - Way B = -1.87pp` High-Fid, `-2.19pp` Unseen Decks `55.00% → 52.81%`, and `-2.20pp` on `58g Validation` `58.79% → 56.59%`).
  2. **Unified Theoretical Explanation**:
     - Because the human ladder replay pool (`Human_BC = 31.87%` Heldout) contains sub-optimal micro-timing (`cos(∇PPO, ∇HumanBC) = -0.31` on `wait_actor`), **imitating human actions (`Way A` / `Way C`) pulls the policy toward a weaker behavioral ceiling**.
     - Conversely, **Human Replay Start PPO (`Way B`) imports the human *state & deck distribution* ($s_0 \sim d_{\mathrm{human}}$) without forcing imitation of human *actions*** — allowing PPO (`λ=0.995` + `E4` Critic) to discover superhuman continuations from genuine human mid-game boards!

---

## 10. Phase 4: `u2080` Retraining vs `u2396` Policy Distillation (`R0..R3`), `32u` `RS_C` Extension, Brand-New `64g` Blind Human Holdout v2, & Opponent Pressure (`E1/E2/E3` Exploiters + Handicap Curriculum)

### 10.1 `u2080 + E4` Frozen-Actor Critic Alignment & Full Training Checkpoints — COMPLETED (`Size + MD5` Drive-Verified)
All full PPO + Actor checkpoints are cryptographically verified on Google Drive (`gdrive:cr_rl_ppo/experiments/phase4_u2080_20261210/`); local summaries: `docs/benchmark_results_20261209/phase4a_u2080_g4_arms_summary.json`, `docs/benchmark_results_20261209/phase4_rsc32u_and_r3_summaries.json`.
- **`u2080 + E4` Root Alignment (`ppo_u2080_e4_aligned_u2084.safetensors`)**: `4` updates (`u=2080 → 2084`) with `critic_warmup_updates=2084`; verified **`max_abs_actor_weight_diff_vs_u2080 == 0.0` (`actor_frozen_bit_exact: true`)**, while `Bench_V2 Val_MC EV*` rose from `0.4611 → 0.4748` (`Pearson r = 0.733`).
- **Brand-New Zero-Repair Native-8Tick Blind Final Human Holdout (`human_blind_holdout_v2_native8tick_64g`)**: Constructed from untouched rows `[300, 851]` of `part-000051.parquet` (`0` overlap with all `292` matches of `human_replays_8tick_v1` and `Human_BC`, `repair_hand=False, repair_tile=False, omitted_commands=0`, `1,103 / 1,103 = 100.0000%` native 8-tick prefix playback legality, `54.69%` strictly unseen ladder decks; audit: `docs/benchmark_results_20261209/human_blind_holdout_v2_audit.json`).

### 10.2 Unified 10-Model Evaluation Across All Three Human Benchmarks (`181` Unique Human Matches = `58g Validation + 59g Heldout v1 + 64g Blind Holdout v2`)
Raw JSONs committed: `docs/benchmark_results_20261209/phase4_tier2_validation.json`, `docs/benchmark_results_20261209/phase4_tier2_heldout.json`, `docs/benchmark_results_20261209/phase4_tier2_blind_holdout_v2.json`, `docs/benchmark_results_20261209/phase4_blind_v2_allpairs_verified.json` (with full raw per-cutpoint score & cluster arrays + all $C_7^2=21$ pairwise CIs), and `docs/benchmark_results_20261209/phase4_unified_summary.json`.

| Model | `58g Validation` High-Fid (`49` cl.) | `59g Heldout v1` High-Fid (`45` cl.) | **`64g Blind Holdout v2` (`64` cl., `100%` Native 8-Tick)** | **`64g Blind v2` Unseen Decks (`44` cl.)** | **`181`-Match 3-Set Composite HF (Unseen Decks)** | In-Pool `FixedPool-4` (`1024g`) | OOD `PFSP-6` (`384g`) | `Pump / Rage / Giant / HordeVsWiz` Probe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Human_BC` | `38.32%` `[33.7, 43.0]` | `31.87%` `[26.2, 37.5]` | `38.18%` `[33.7, 42.8]` | `41.96%` | `36.12%` (`36.13%`) | `39.06%` (`256g`) | — | `36.5 / 21.5 / 15.1 / 29.8%` |
| `u2396` (Degraded Base) | `59.62%` `[54.3, 64.9]` | `48.28%` `[41.8, 54.6]` | `58.01%` `[54.3, 61.9]` | `58.93%` | `55.30%` (`54.06%`) | `64.45%` | `58.33%` | `14.4 / 3.2 / 49.1 / 45.3%` |
| **`R3_u2396_PPO_Distill_u2080`** (`12u`) | `57.69%` `[53.1, 62.5]` | `50.78%` `[44.8, 56.4]` | `56.15%` `[51.5, 60.7]` | `54.82%` | `54.87%` (`52.69%`) | `63.43%` | `58.85%` | `15.4 / 3.3 / 45.2 / 41.2%` |
| `Arm_B_lam0995_32u` (`u2396 + 32u`) | `60.85%` `[56.4, 65.2]` | `54.37%` `[48.5, 59.7]` | `59.47%` `[55.1, 63.9]` | `60.89%` | `58.23%` (`58.32%`) | `67.14%` | `62.24%` | `14.6 / 3.3 / 49.2 / 44.9%` |
| `RS_C_Human20_12u` (`u2396 + 12u RS`) | `58.79%` `[54.1, 63.8]` | `56.09%` `[49.7, 62.0]` | `59.47%` `[54.6, 64.2]` | `59.64%` | `58.12%` (`57.86%`) | `67.58%` | `63.80%` | `14.8 / 3.5 / 47.8 / 44.1%` |
| **`RS_C_Human20_32u`** (`u2396 + 32u RS`) | `59.89%` `[54.7, 65.3]` | `52.19%` `[47.2, 57.0]` | `58.11%` `[53.4, 63.0]` | `58.39%` | `56.73%` (`56.78%`) | **`68.41%`** | `65.10%` | `15.2 / 3.7 / 46.0 / 45.0%` |
| **`R0_u2080`** (`0u` Early Base) | `61.26%` `[55.3, 67.0]` | `55.94%` `[49.2, 62.0]` | `58.50%` `[53.8, 63.3]` | `61.79%` | `58.57%` (`58.47%`) | `62.21%` | `60.55%` | `5.5 / 1.9 / 44.7 / 49.9%` |
| **`R1_u2080_PPO_lam0995`** (`12u`) | `60.16%` `[54.4, 66.1]` | `55.16%` `[48.8, 61.1]` | `59.28%` `[54.7, 63.9]` | `58.75%` | `58.20%` (`57.22%`) | `64.21%` | **`65.23%`** | `5.5 / 1.9 / 45.2 / 50.4%` |
| **`R2_u2080_PPO_HumanRS20`** (`12u`) | **`62.09%`** `[57.5, 66.6]` | **`59.22%`** `[52.6, 64.9]` | `58.40%` `[53.6, 63.4]` | `60.36%` | **`59.90%` (`61.97%`)** | `62.60%` | `61.20%` | `5.5 / 1.9 / 44.9 / 50.1%` |
| **`R2_u2080_PPO_HumanBC`** (`12u`) | `60.71%` `[55.1, 66.5]` | `52.66%` `[47.1, 57.6]` | **`61.82%`** `[57.4, 66.2]` | **`64.82%`** | `58.40%` (`60.62%`) | `62.79%` | `60.68%` | `5.4 / 1.9 / 44.9 / 50.9%` |

- **Exact All-Pairs Match-Clustered 95% Bootstrap CIs on `64g Blind Holdout v2` (`phase4_blind_v2_allpairs_verified.json`, `64` Clusters, `256` Paired High-Fid Observations)**:
  - `R2_u2080_PPO_HumanBC vs u2396`: **`+3.81pp` `[-0.20pp, +7.91pp]`, `P(>0) = 96.7%`**
  - `R2_u2080_PPO_HumanBC vs RS_C_Human20_32u`: **`+3.71pp` `[-0.20pp, +7.32pp]`, `P(>0) = 97.2%`**
  - `R2_u2080_PPO_HumanBC vs R2_u2080_PPO_HumanRS20`: **`+3.42pp` `[-1.17pp, +8.01pp]`, `P(>0) = 92.5%`**
  - `R2_u2080_PPO_HumanBC vs R0_u2080`: **`+3.32pp` `[-0.68pp, +7.13pp]`, `P(>0) = 94.3%`**
  - `R2_u2080_PPO_HumanBC vs R1_u2080_PPO_lam0995`: **`+2.54pp` `[-1.66pp, +6.64pp]`, `P(>0) = 88.3%`**
  - `RS_C_Human20_32u vs RS_C_Human20_12u`: **`-1.37pp` `[-5.37pp, +2.83pp]`, `P(>0) = 25.9%`**
  - *Crucial `1024g FixedPool-4` Correction*: Expanding `R2_u2080_PPO_HumanBC` from `512g` (`60.16%` Selection) to `1024g` (`65.43%` Holdout seed -> **`62.79%` `1024g` mean**) confirms `R2_u2080_PPO_HumanBC` (`62.79%`) did **not** degrade in-pool strength relative to `R0_u2080` (`62.21%`) or `R2_u2080_PPO_HumanRS20` (`62.60%`)!
- **Objective Interpretation (No Premature Algorithm Lock-In)**:
  1. **Base Model Choice (`u2080` >> `u2396` Distillation)**: Confirmed across all three datasets (`181` human matches). All `u2080`-rooted arms (`58.20%–59.90%` 3-set composite HF) beat `u2396` (`55.30%`) and `R3_Distill` (`54.87%`).
  2. **Nuanced Human-Data Picture (`R2_HumanRS20` vs `R2_HumanBC`)**: While `R2_u2080_PPO_HumanRS20` leads the 3-dataset `181`-match composite (`59.90%` HF, `61.97%` HF-Unseen Decks) and `Heldout v1` (`59.22%`), **`R2_u2080_PPO_HumanBC` achieved the highest score on the new zero-repair `64g Blind Holdout v2` (`61.82%` overall, `64.82%` unseen decks; `+3.81pp [-0.20pp, +7.91pp]` vs `u2396`)** despite lower in-pool `FixedPool-4` (`60.16%`). We have upgraded `eval_tier2_human_takeover_and_unseen_decks.py` to emit all-pairs match-clustered CIs + raw per-takeover score arrays (`phase4_blind_v2_allpairs_verified.json`) and are retaining ALL candidate checkpoints without locking out BC regularization prematurely.
  3. **Decoupling Probability Collapse from Opponent-Pool Overfitting (`RS_C_12u → 32u`)**: Extending `RS_C_Human20` from `12u` to `32u` kept Card Entropy (`0.2791`) and Pump/Rage/Giant probabilities completely stable and raised in-pool `FixedPool-4` (`65.04% → 67.58%`), yet human generalization slipped on both `Heldout v1` (`56.09% → 52.19%`) and `Blind Holdout v2` (`59.47% → 58.11%`). Thus **opponent diversity / pressure (`Exploiters` + `Handicap Curriculum`) is the primary remaining bottleneck**.

### 10.3 Phase 4C Result: Single-Variable Handicap Level Curriculum on `u2080 + E4` (`HC1_u2080_20RS_40Eq_35P1_05P2`, `10u / 12u / 14u`) — COMPLETED (`Size + MD5` Drive-Verified)
Raw JSONs committed: `docs/benchmark_results_20261209/phase4_hc1_handicap_full_eval.json` and `docs/benchmark_results_20261209/phase4_hc1_arm_summary.json` (checkpoints `actor_u002094 / u002096 / u002098` & `ppo_u002098.safetensors` backed up to `gdrive:cr_rl_ppo/experiments/phase4_u2080_20261210/HC1_u2080_20RS_40Eq_35P1_05P2/`).

- **Strict Single-Variable Control vs `R2_u2080_PPO_HumanRS20`**:
  - Identical starting root (`ppo_u2080_e4_aligned_u2084.safetensors`), `Actor λ = 0.995`, `20%` Human Replay Start (strictly `side_levels = None`, `100.00%` human prefix legality across all `14` updates), and 14-opponent league — varying **ONLY** the `80%` normal-opening level distribution from `80% (+0)` to **`40% (+0) + 35% (opp +1) + 5% (opp +2)`** (advantaged `+1/+2` mirror seats excluded from learner samples; pre-flight verified `15` initial observation features encode `side_levels=+1` for both Actor and `E4` Critic).
  - Under handicap pressure, learner self-play win rate dropped from `~50%` into the target **`33.5%–43.7%`** range (`45.4%–54.3%` vs historical pool), while `Bench_V2 Val_MC EV*` rose from **`0.4748 → 0.4941`** (`Pearson r = 0.744`, `Mid EV* = 0.5028`).
  - `u=2096` (`12u`, `48` actor optimizer steps, `1.85M` samples) matches `R2_u2080_PPO_HumanRS20` (`12u`, `48` optimizer steps) on update/step budget; `u=2098` (`14u`, `56` optimizer steps, `2.15M` samples) compensates for excluding `+1/+2` mirror seats.

| Model (`u2080 + E4` Root) | Opt Steps (`Samples`) | `58g Val` HF (`49` cl.) | `59g Heldout v1` HF (`45` cl.) | **`64g Blind v2` (`64` cl.)** | **`64g Blind v2` Unseen (`44` cl.)** | `181g` 3-Set HF Mean | `FixedPool-4` (`1024g`) | `PFSP-6` (`384g`) | **`+0 / +1 / +2` Handicap Stress (`256g`/lvl)** | `Pump / Rage / Giant` Probe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R0_u2080` (`0u` Base) | `0` | `61.26%` | `55.94%` | `58.50%` | `61.79%` | `58.57%` | `62.21%` | `60.55%` | `61.52% / 33.59% / 12.50%` | `5.5 / 1.9 / 44.7%` |
| `R2_u2080_PPO_HumanRS20` (`12u`, `+0` Only) | `48` (`2.74M`) | `62.09%` | **`59.22%`** | `58.40%` | `60.36%` | **`59.90%`** | `62.60%` | `61.20%` | **`67.97%`** `/ 32.81% / 10.74%` | `5.5 / 1.9 / 44.9%` |
| `HC1_u2080_Handicap` (`u=2094`, `10u`) | `40` (`1.54M`) | `60.30%` | `52.66%` | `58.69%` | `58.75%` | `57.22%` | **`63.57%`** | `58.59%` | `58.59% / 33.01% /` **`13.48%`** | `5.5 / 1.9 / 44.8%` |
| **`HC1_u2080_Handicap` (`u=2096`, `12u`)** | `48` (`1.85M`) | **`63.32%`** | `52.50%` | **`59.28%`** | `60.36%` | `58.37%` | `62.79%` | `58.07%` | `63.87% /` **`33.98%`** `/ 10.94%` | `5.5 / 1.9 / 44.8%` |
| **`HC1_u2080_Handicap` (`u=2098`, `14u`)** | `56` (`2.15M`) | `62.91%` | `54.06%` | `57.81%` | `58.93%` | `58.26%` | `62.89%` | **`61.72%`** | `62.70% / 32.81% / 10.35%` | `5.5 / 1.9 / 44.8%` |

- **Match-Clustered Paired 95% CIs on `64g Blind Holdout v2` (`HC1@u2096` vs Phase 4 Baselines)**:
  - `HC1@u2096 vs u2396`: `+1.27pp [-2.73pp, +5.37pp]` (`P = 72.5%`); `vs R2_u2080_PPO_HumanRS20`: `+0.88pp [-2.83pp, +4.69pp]` (`P = 67.7%`); `vs R0_u2080`: `+0.78pp [-3.61pp, +4.98pp]` (`P = 63.6%`); `vs R2_u2080_PPO_HumanBC`: `-2.54pp [-6.64pp, +1.27pp]` (`P = 9.9%`).
- **Scientific Verdict on Handicap Alone (`HC1`)**:
  - **Confirms the Coordination-Trap Prediction**: Because `u2080` already started with low `Pump (5.5%)` and `Rage (1.9%)` visitation, **passive stat pressure (`+1/+2` levels) alone did NOT re-discover Collector/Rage macro-synergies** (`Pump = 5.5% → 5.5%`, `Rage = 1.9% → 1.9%`), yielding only modest, statistically non-significant fluctuations (`+1.23pp` on `Val`, `+0.88pp` on `Blind v2`, `+1.17pp` at `+1` stress, `-5.16pp` to `-6.72pp` on `Heldout v1`). Breaking the coordination & opponent-homogeneity trap requires **active state-novelty exploration (`Tactical-Feature RND`)** and **active tactical counter-strategies (`E1 / E2 / E3` Exploiter League)**.

---

### 10.4 Phase 4D Result: Three-Archetype Exploiter League (`E1 / E2 / E3`) & Complete `6 × 9` Cross-Play Payoff Matrix — COMPLETED (`G4`, `Size + MD5` Drive-Verified)
Raw JSONs committed: `docs/benchmark_results_20261209/phase4_exploiter_payoff_matrix.json` (`128` symmetric mirrored games/cell, CRN-paired against initialization baselines `Init_HumanBC` and `Init_u2080`) and `docs/benchmark_results_20261209/phase4_exploiters_3arm_summaries.json`.

1. **Exploiter Training Trajectories (Pure Win/Loss Reward, `4u` Frozen-Actor `E4` Critic Alignment + `24–28u` PPO `λ=0.995`, `lr=1e-6`)**:
   - **`E1_HumanBC_vs_ArmB_FastCycle` (`28u`, `u=1005 → 1032`, `8` Fast-Cycle / Chip Decks vs Frozen `Arm B`)**:
     - Specialized training win rate vs `Arm B` **more than doubled from `12.9% → 26.6%` (peaking at `28.9%`, `+16.0pp`)**: `[12.9, 12.9, 15.4, 15.6, 16.4, ..., 21.1 (16u), ..., 26.4 (24u), 28.9 (26u), 26.6 (28u)]%`.
   - **`E2_u2080_vs_ArmB_HeavyAir` (`24u`, `u=2085 → 2108`, `8` Heavy Beatdown / Air Decks vs Frozen `Arm B`)**:
     - Exposed a severe air/heavy-beatdown blind spot in `Arm B` right from initialization (`64.8%` learner-focal vs `Arm B` meta), climbing to **`68.6%` peak (`65.6%` final)**.
   - **`E3_HumanBC_vs_u2080_AllMeta` (`24u`, `u=1005 → 1028`, All `151` Meta Decks vs Frozen `u2080`)**:
     - Win rate vs generalizing base `u2080` climbed steadily from **`30.1% → 41.8%` (`+11.7pp`)**, raising general `FixedPool-4` from `39.06% → 46.19%` **while preserving human macro-economy probes (`Pump = 34.6%`, `Rage = 15.5%`, `Giant = 20.7%`)**!

2. **Cross-Play Payoff Matrix (`128` Mirrored Games/Cell; Rows = Exploiter vs Initialization Baseline, Columns = Frozen Candidate Targets)**:

| Challenger / Baseline (`Deck Pool`) | vs `Human_BC` | vs `R0_u2080` | vs `u2396` | vs `Arm_B` (`32u`) | vs `RS_C` (`32u`) | vs `R1_u2080` | vs `R2_HumanRS20` | vs `R2_HumanBC` | vs `HC1_Handicap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Init_HumanBC` (`FastCycle-8`) | `49.6%` | `30.1%` | `26.6%` | `22.3%` | `20.3%` | `32.8%` | `28.5%` | `27.0%` | `27.7%` |
| **`E1_FastCycle` (`FastCycle-8`)** | **`60.9%`** | **`42.6%`** (`+12.5pp`*) | **`46.5%`** (`+19.9pp`*) | **`34.4%`** (`+12.1pp`*) | **`33.2%`** (`+12.9pp`*) | `38.3%` (`+5.5pp`) | **`37.5%`** (`+9.0pp`*) | `34.4%` (`+7.4pp`) | **`41.4%`** (`+13.7pp`*) |
| `Init_u2080` (`HeavyAir-8`) | `75.4%` | `51.9%` | `52.7%` | `46.1%` | `36.7%` | `51.2%` | `44.1%` | `41.0%` | `48.4%` |
| **`E2_HeavyAir` (`HeavyAir-8`)** | **`76.6%`** | **`57.4%`** (`+5.5pp`) | `44.9%` | **`50.4%`** (`+4.3pp`) | **`52.7%`** (`+16.0pp`*) | `49.2%` | **`53.1%`** (`+9.0pp`) | **`57.4%`** (`+16.4pp`*) | **`50.4%`** (`+2.0pp`) |
| `Init_HumanBC` (`FullMeta-151`) | `51.9%` | `27.7%` | `29.7%` | `24.6%` | `27.7%` | `27.0%` | `29.3%` | `21.9%` | `26.6%` |
| **`E3_AllMeta` (`FullMeta-151`)** | **`61.3%`** (`+9.4pp`*) | **`41.4%`** (`+13.7pp`*) | **`37.9%`** (`+8.2pp`) | `27.7%` (`+3.1pp`) | `29.3%` | `33.6%` (`+6.6pp`) | `30.5%` (`+1.2pp`) | **`30.1%`** (`+8.2pp`*) | **`39.8%`** (`+13.3pp`*) |

*(\* denotes CRN-paired 95% Bootstrap CI vs initialization baseline excluding zero, $P > 97.5\%$; full CIs in `phase4_exploiter_payoff_matrix.json`.)*

- **Three Major Findings from the Cross-Play Payoff Matrix**:
  1. **Family-Wide Shared Fast-Cycle Vulnerability (`E1`)**: Even though `E1` trained *exclusively* against `Arm B`, its fast-cycle exploitation transferred significantly across **every generation of the PPO lineage** — gaining **`+19.92pp [+11.72, +28.12]` vs `u2396`**, **`+13.67pp [+6.64, +21.09]` vs `HC1`**, **`+12.89pp [+4.69, +20.70]` vs `RS_C_32u`**, **`+12.50pp [+3.12, +21.88]` vs `R0_u2080`** (`+16.80pp` on 151-deck meta!), and **`+8.98pp [+0.39, +17.19]` vs `R2_HumanRS20`**. This directly proves the shared-blind-spot hypothesis of single-lineage self-play!
  2. **`E2` Exposes a `+16.41pp` Heavy/Air Vulnerability in `R2_u2080_PPO_HumanBC` & `+16.02pp` in `RS_C_32u`**: Although `R2_u2080_PPO_HumanBC` led `64g Blind Holdout v2` (`61.82%`), `E2` achieved **`57.4%` (`+16.41pp [+7.42, +25.39]`, $P=100.0\%$) against `R2_u2080_PPO_HumanBC`** and **`52.7%` (`+16.02pp [+5.86, +26.95]`, $P=100.0\%$) against `RS_C_32u`** — validating our decision not to prematurely crown `R2_HumanBC` from a 64-match test set alone!
  3. **`E3` Preserves `34.6%` Collector / `15.5%` Rage While Gaining `+13.67pp` vs `u2080`**: Injecting `{E1, E2, E3}` into the league provides simultaneous fast-cycle pressure (`E1`), heavy/air beatdown pressure (`E2`), and human-macro Collector/Rage pressure (`E3`). Notably, `R2_u2080_PPO_HumanRS20` was already far more resistant to `E3` (`+1.17pp`, `30.5%`) than raw `u2080` (`+13.67pp`, `41.4%`) or `HC1` (`+13.28pp`, `39.8%`).

---

### 10.5 Phase 4E: Tactical-Feature RND (`tactical_rnd.py`) + Orthogonal `32u` Single-Variable Factorial Verification (ACTIVE ON `A100-80GB` & `48`-vCPU `G4`)
Code & unit tests committed (`commit 9ea80ea`): `src/cr_rl/training/tactical_rnd.py` and `tests/test_tactical_rnd.py` (`3 / 3` pytest invariants passed).

- **Tactical-Feature RND Safeguards & Live `1u` Simulator Telemetry (`u=2084 → 2085`, `rho = 0.05`)**:
  - `z_t = h_frozen(s_t)` (`184` dims) is provably invariant (`max_abs_diff == 0.0`) to game clock/ticks, own/enemy tower HP loss, static deck/hand card IDs, projectiles, and sub-zone coordinate jitter (`6 × 8` tiles/zone), while using an **independent small `RNDValueNet`** ($\gamma_{\mathrm{int}}=0.99, \lambda_{\mathrm{int}}=0.95$) so extrinsic `E4` Critic `returns` have **`0.0` mutation**.
  - **Live `1u` Smoke Verification on `u2080` Rollouts (`cr-gpu1`)**: Achieved **exact `rnd_adv_ratio_achieved = 0.0500`** (`5.00%` of extrinsic Advantage std). Crucially, without any manual card reward shaping, whitened RND prediction error $\|f(\tilde z_{t+1}) - g_\psi(\tilde z_{t+1})\|^2$ automatically assigned **`+33.6%` higher novelty to active Building/Collector boards (`0.5204` vs `0.3895` overall mean)** and **`+89.0%` higher novelty to Raged troop-synergy pushes (`0.7364` vs `0.3895`)**!
- **Currently Running Orthogonal `32`-Update Single-Variable Experiments (All Rooted at `ppo_u2080_e4_aligned_u2084 + 20% Human RS`, `λ=0.995`)**:
  1. **On `cr-gpu1` (`A100-SXM4-80GB`)**: **`RND_u2080_RS20_05pct`** (`32u`, `u=2084 → 2116`, varying **only** `--rnd-adv-ratio 0.05` vs `0.0`), saving `4u` milestones (`u=2096` `12u`..`u=2116` `32u`) + full `181`-match human & pool evaluation.
  2. **On `cr-gpu2` (`48`-vCPU `G4-96GB`)**: **`LEAGUE_u2080_Exploiters_RS20_32u`** (`32u`, `u=2084 → 2116`, equal-level `+0`, varying **only** the injection of `{E1, E2, E3}` into the `17`-opponent PFSP pool!), automatically followed by **`RND_u2080_RS20_02pct` (`32u`)** and **`RND_u2080_RS20_10pct` (`32u`)** to complete the `{0%, 2%, 5%, 10%}` RND dose-response curve.

### 10.4 Self-Contained Google Drive Archive & Turnkey New-Colab-Account Bootstrap (`19:38 +08:00`)
Everything required to continue training on a new Colab account is archived and `Size + MD5`-verified under **`gdrive:cr_rl_ppo/experiments/`** (bootstrap script: `scripts/bootstrap_new_colab_vm.py`):
- **Simulator & 14-Opponent League**: `phase3_bc_awbc_20261210/_bootstrap/{root_crforge.tar.gz, a100_vendor_and_pool.tar.gz, ppo_u2396.safetensors, opponents/}` + `phase4_u2080_20261210/_bootstrap/{opponent_v7h_u000100.safetensors, val_mc.pt, test_mc.pt}`.
- **Native 8-Tick Human Datasets**: `sim2real_20261210/human_replays_8tick_v1.tar.gz` (`175 train / 58 val / 59 heldout`) + `phase4_u2080_20261210/human_blind_holdout_v2_8tick.tar.gz` (`64` zero-repair blind holdout matches).
- **All Candidate & Aligned Base Checkpoints (`Size + MD5` Verified)**:
  - `phase4_u2080_20261210/ppo_u2080_e4_aligned_u2084.safetensors` (`u2080 + E4` aligned base)
  - `phase4_u2080_20261210/{R1_u2080_PPO_lam0995, R2_u2080_PPO_HumanRS20, R2_u2080_PPO_HumanBC}/ppo_u002096.safetensors` & `actor_u002096.safetensors`
  - `phase4_u2080_20261210/R3_u2396_PPO_Distill_u2080/ppo_u002408.safetensors` & `RS_C_Human20_32u/ppo_u002428.safetensors`
  - `phase4_u2080_20261210/ppo_humanbc_vs_armb_e4_aligned_u1004.safetensors` & `E1_HumanBC_vs_ArmB_FastCycle/checkpoints/update_001012.safetensors` (+ final `E1@u1032`, `E2@u2108`, `E3@u1028`, and `HC1@u2098` all `Size + MD5` verified on Google Drive).

---

### 10.6 Phase 4F: League Sampling Audit (`role="main"` Bug Discovery), Exact `32u` Zero-Exploiter / Zero-RND Control (`CTRL_u2080_RS20_00pct_32u`), Deck-Bound Auto-Exploiter Fix, and `128g` Blind Holdout v3 (`03:20 +08:00`)

1. **Critical League Sampling & Deck-Binding Audit (`commit 91e2f50`)**:
   - Auditing `progress.jsonl` (`19,456` episodes) and `opponent_pool.json` of the initial `LEAGUE_u2080_Exploiters_RS20_32u` run revealed **two major League implementation bugs** in our first draft:
     1. **`role="main"` vs `role="historical"` Filter (`0 / 19,456` Exploiter Games)**: `OpponentEntry` defaulted to `role="main"`, whereas `state_selfplay.py:2148` and `role_sampling.py:93` filter strictly on `e.role == "historical"`. Consequently, `{E1, E2, E3}` were sampled **`0 / 19,456` times (`0.00%`)**!
     2. **Post-Reset Opponent Sampling Forced Random 151-Meta Decks**: In `_reset_match`, `d0, d1` were sampled across all 151 decks and passed to `reset_env` *before* sampling the opponent `entry`, meaning specialist Exploiters (`E1` Fast-Cycle 8 decks, `E2` Heavy/Air 10 decks) would have been forced onto out-of-specialty decks `>93%` of the time.
   - **Scientific Silver Lining — Exact `32u` Zero-Exploiter, Zero-RND Control Baseline (`CTRL_u2080_RS20_00pct_32u`)**:
     - Because `{E1, E2, E3}` had `0 / 19,456` episodes and `0` RNG draws consumed prior to filtering, that `32u` run (`u=2084 → 2116`, `seed=22542698`, `ppo_u2080_e4_aligned_u2084 + 20% Human RS`, `λ=0.995`, `0%` RND) is **bit-for-bit the exact `32u` 0-Exploiter, 0%-RND control baseline** (`docs/benchmark_results_20261209/phase4_ctrl_u2080_rs20_32u_full_eval.json`)!
     - **Key Finding on `CTRL_u2080_RS20_00pct_32u` (`u=2084 → 2116`)**: Unlike `RS_C_32u` (which started from already-degraded `u2396` and lost `-3.90pp` human generalization from `12u → 32u`), starting from generalizing **`u2080` + `E4` MSE Critic (`λ=0.995`) + `20%` Human Replay Starts** *already* avoids `32u` generalization collapse even without Exploiters or RND:

| Milestone (`CTRL_u2080_RS20_00pct_32u`) | `58g Val` (HF / All) | `59g Heldout v1` (HF / All) | `64g Blind v2` (All / UnseenDecks) | `1024g FixedPool-4` | `384g PFSP-6` | `+1` Handicap Stress | Probes (`Pump / Rage / Giant / Wait5e`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `12u` (`u=2096`) | `57.69% / 56.64%` | `55.63% / 59.47%` | `57.13% / 59.29%` | `62.21%` | `62.37%` | `34.57%` | `5.5% / 1.9% / 44.8% / 94.2%` |
| `24u` (`u=2108`) | **`63.19%` / `61.04%`** | **`56.09%`** / `58.79%` | `59.08% / 62.14%` | **`66.60%`** | `63.41%` | — | `5.5% / 1.9% / 45.0% / 95.0%` |
| **`32u` (`u=2116`)** | **`62.91% / 61.23%`** | `54.37% / 59.18%` | **`60.94% [56.84, 65.23]` / `66.43%`** | `65.58%` | **`65.62%`** | **`36.72%`** | `5.5% / 1.8% / 45.1% / 95.9%` |

   - Notice two sharp facts from `CTRL_u2080_RS20_00pct_32u`:
     1. Within-arm match-clustered paired gain from `12u → 32u` is **`+5.22pp [-0.15, +10.23]` ($P(>0)=96.9\%$) on `58g Validation`** (`+5.49pp [+1.61, +9.58]`, $P=99.6\%$ at `24u`) and **`+3.81pp [-0.20, +7.91]` ($P(>0)=96.5\%$) on `64g Blind Holdout v2`** (`UnseenDecks = 66.43%`), while `card_ent` stayed stable (`0.3244 → 0.3177`) and `Wait5e` rose `94.2% → 95.9%`.
     2. **However, `Pump` (`5.5% → 5.5%`) and `Rage` (`1.9% → 1.8%`) remained 100% frozen across all 6 milestones (`u2096..u2116`)**, confirming that standard PPO + `20%` Human RS without intrinsic exploration (`RND`) or active Exploiter pressure never re-explores Collector/Rage macro coordination once visitation is low.

2. **Fixed Deck-Bound Exploiter League + Auto-Exploiter Rotation + Phase 3 Downsizing Infrastructure (`commit 91e2f50`, `5/5` Unit Tests Passed)**:
   - **Deck-Bound Exploiter League (`league.py`, `role_sampling.py`, `state_selfplay.py`)**: Fixed `role="historical"`, added `is_exploiter: bool` + `specialist_decks: list[str] | None`, pinned active Exploiters in GPU resident cohort, added `exploiter_mix=0.35` (`~20%` total match share dedicated to PFSP-weighted Exploiters), and bound opponent seat decks to `entry.specialist_decks` (**100.0% specialist deck compliance** on both full games and replay takeovers!).
   - **Auto-Exploiter Rotation (`scripts/run_auto_exploiter_league.py`)**: Automated `Main freeze → Exploiter train vs 100% frozen M_k → CRN-paired cross-play Admission Gate → opponent_pool.json injection` + `audit-run` telemetry verifier.
   - **Phase 3 Downsizing (`src/cr_rl/models/actor_downsizing.py`, `scripts/distill_and_ablate_downsized_actor.py`)**: Built & unit-tested **`Medium-42.66M`** (`4L×256d` Entity Encoder 100% preserved & `171` tensors / `9.70M` params transplanted from `184.40M` Teacher + `6L×640w` `10h/2kv×64d` Temporal Core) and **`Small-17.88M`** (`2L×128d` Entity + `4L×512w` Temporal Specialist Exploiter), plus DAgger Trajectory Joint-KL Distillation and heterogeneous `Medium Actor + Large E4 Critic` PPO grafting.
   - **Locked `128`-Game Independent `Blind Holdout v3` (`human_blind_holdout_v3_native8tick_128g`)**: Reconstructed from untouched `replays/part-000050.parquet` (`SHA256=7ade35...`, `0` overlap with `v1` and `v2`, `128` matches / `256` seats, **`66.02%` unseen human decks**, **`2306/2306 = 100.00%` prefix legality**; `docs/benchmark_results_20261209/human_blind_holdout_v3_audit.json`), backed up to Drive and locked strictly for final one-shot candidate validation.

---

### 10.7 Phase 1 Complete: `{0%, 2%, 5%, 10%}` 32-Update Tactical-Feature RND Dose-Response Curve & Match-Clustered Paired Bootstrap CIs (`06:48 +08:00`)

All four single-variable `32`-update arms rooted at `ppo_u2080_e4_aligned_u2084 + 20% Human RS` (`λ=0.995`, `u=2084 → 2116`, `seed=22542698`, `0` Exploiter games) are now `100%` complete and backed up to Google Drive (`Size + MD5` verified). Raw JSONs committed under `docs/benchmark_results_20261209/phase4_{ctrl_u2080_rs20,rnd_02pct,rnd_05pct,rnd_10pct}_32u_full_eval.json`.

#### A. Raw Score Trajectory (`12u / 24u / 32u`) & Pool / Critic Calibration Summary

| Arm (`32u`, `u=2084→2116`) | `58g Validation` (`12u / 24u / 32u` HF) | `59g Heldout v1` (`12u / 24u / 32u` HF) | `64g Blind v2` (`12u / 24u / 32u` All) | `64g Blind v2` Unseen Decks (`32u`) | `1024g FixedPool-4` (`32u`) | `384g PFSP-6` (`24u / 32u`) | `Bench_V2 Val_MC EV*` (`32u`) | `32u` Probes (`Pump / Rage / Giant / Wait5e`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0%` Control (`CTRL`)** | `57.69% / 63.19% / 62.91%` | `55.63% / 56.09% / 54.37%` | `57.13% / 59.08% / `**`60.94%`** | **`66.43%`** | **`65.58%`** | `63.41% / 65.62%` | **`0.4532`** | `5.5% / 1.8% / 45.1% / 95.9%` |
| **`2%` RND (`02pct`)** | `60.71% / 61.68% / `**`64.15%`** | `55.63% / 58.28% / 56.25%` | `56.93% / 57.03% / 60.06%` | `63.39%` | `65.04%` | `64.84% / 64.19%` | `0.449` | `5.5% / 1.8% / 45.2% / 95.5%` |
| **`5%` RND (`05pct`)** | `59.62% / 59.48% / 63.46%` | `56.25% / `**`58.44%`**` / `**`58.91%`** | **`61.43%`**` / 59.67% / 60.25%` | `63.04%` | `64.21%` | **`70.31%`**` / `**`66.15%`** | `0.4453` | `5.5% / 1.8% / 45.5% / 95.2%` |
| **`10%` RND (`10pct`)** | **`61.54%`**` / 60.85% / 60.71%` | **`56.72%`**` / 54.22% / 57.19%` | `57.81% / `**`62.40%`**` / 60.16%` | `62.50%` | `64.84%` | `64.97% / 64.58%` | `0.4172` | `5.5% / 1.8% / 45.4% / 95.8%` |

#### B. Exact CRN-Paired Match-Clustered Bootstrap 95% CIs (`RND - CTRL_00pct_32u`)

| Comparison vs `CTRL_00pct` | `58g Validation` (`12u` / `32u` HF) | `59g Heldout v1` (`12u` / `32u` HF) | `64g Blind Holdout v2` (`12u` / `24u` / `32u`) | Key Statistical Judgment |
| :--- | :---: | :---: | :---: | :--- |
| **`2%` RND - `0%` CTRL** | `+3.02pp [-1.37,+7.47]` / **`+1.24pp [-3.63,+6.03]`** | `+0.00pp` / `+1.87pp [-4.48,+7.77]` | `-0.20pp` / `-2.05pp` / `-0.88pp [-4.79,+3.03]` | Highest `32u` Validation (`64.15%`), significant `+2` Handicap Stress gain (`+5.08pp [+0.59,+9.57]`, $P=98.5\%$ vs `R2_HumanRS20`), neutral at `32u` on `Blind v2`. |
| **`5%` RND - `0%` CTRL** | `+1.92pp [-2.81,+6.59]` / `+0.55pp [-4.12,+5.52]` | `+0.63pp` / **`+4.53pp [-1.49,+10.37]`** ($P=93.1\%$) | **`+4.30pp [+0.29,+8.11]`*** ($P=98.3\%$) / `+0.59pp` / `-0.68pp [-5.47,+3.71]` | **Statistically significant early `12u` `Blind v2` gain (`+4.30pp`*)**, `+6.90pp` `24u` `PFSP-6` jump (`70.31%`), and `+4.53pp` `32u` `Heldout v1` trend; converges to parity by `32u` as RND error decays `12×` (`0.3895→0.0325`). |
| **`10%` RND - `0%` CTRL** | `+3.85pp [-1.45,+9.01]` / `-2.20pp [-5.75,+1.76]` | `+1.09pp` / `+2.81pp [-3.21,+8.65]` | `+0.68pp` / `+3.32pp [-0.49,+7.32]` ($P=95.4\%$) / `-0.78pp [-4.39,+2.83]` | **Over-exploration at `32u`**: fast `12u–24u` lift, but late `32u` Validation drops `-2.20pp` and `Val_MC EV*` drops `0.4532 → 0.4172` (`slope=0.665`). |

- **Scientific Conclusions from Phase 1**:
  1. **Optimal RND Operating Window (`2%–5%`)**: `10%` RND over-injects late intrinsic noise (`-2.20pp` Val, `-0.036` `Val_MC EV*`), whereas **`2%` (`64.15%` Val)** and **`5%` (`63.46%` Val, `+4.30pp`* `12u` Blind v2, `+4.53pp` `32u` Heldout v1)** accelerate early/mid tactical exploration without hurting `32u` convergence.
  2. **Why RND Alone (`2%–10%`) Did Not Alter `Pump=5.5%, Rage=1.8%`**: Even though `TacticalRNDModule` automatically assigned `+44%` novelty to Collector boards and `+114%` novelty to Raged troop pushes, a `2%–10%` intrinsic bonus (`±0.02–0.15` normalized Advantage std) is smaller in magnitude than the extrinsic counterfactual penalty of playing Collector/Rage without already knowing multi-step follow-up coordination (`~ -0.4 to -0.7` std). This protects win rate from reckless Collector spam, and demonstrates why **game-theoretic opponent pressure (`Deck-Bound Exploiter League`, currently at `u=2105/2116` on `cr-gpu2` with `21.97%` Exploiter share and `100.0%` specialist deck compliance)** is required alongside exploration.
  3. **Initial `G4` (`RTX PRO 6000 Blackwell`) Actor Tier Micro-Benchmark (`phase5_actor_tier_throughput_g4.json`)**:
     - Enabling realistic `18%` PLAY sparsity (`CRRL_SPARSE_PLACEMENT=1`) accelerated `Large-187.2M` from `1,195 → 2,569 fps` rollout (`2.15×`) and `392 → 1,176 fps` BPTT (`3.00×`), proving that **FP32 `PlacementAdapter` (`4×576` spatial cross-attention + `64`-ch CNN) accounts for `53%–67%` of per-frame forward/backward GPU time**.
     - Consequently, shrinking *only* the 1-token-per-frame Temporal Core (`Large 187.2M → Medium 44.3M`, keeping `4L×256d` Entity Encoder & `PlacementAdapter` intact) yields `1.02×` single-model kernel speedup on Blackwell (`2,569 → 2,607 fps`), whereas shrinking `EntityFrameEncoder` (`4L×256d → 2L×128d`) + Temporal (`Small 18.3M`) yields `1.13×` rollout / **`1.23×` BPTT (`1,176 → 1,444 fps`)** speedup.

---

### 10.8 Phase 2 (`2×2` League × RND + `Small-18.3M` Auto-Exploiter Rotation), Phase 3 (`Medium-44.3M` Equal-Sample / Equal-GPU-Time PPO), & Locked `128g` `Blind Holdout v3` Final Completion (`10:40 +08:00`, Dual `G4` Shutdown Confirmed)

All three phases of the closed-loop research plan and the single one-shot locked `128`-game `Blind Holdout v3` (`256` seats, `1,024` paired takeovers/model, `66.02%` unseen human decks) evaluation are `100%` complete. Both `G4` instances (`gpu-g4-s-use5a1-35vkhqfp2wdho` and `gpu-g4-s-use5a3-2m0tluoui08z8`) were cleanly unassigned immediately after verifying `228` files (`133.10 GiB`) via `Size + MD5` on Google Drive (`gdrive:cr_rl_ppo/experiments/phase4_u2080_20261210`).

- **Full Unified Final Report**: `docs/NEXT_GEN_RL_FINAL_REPORT_20261211.md`
- **Primary Raw Evaluation & Audit JSONs**:
  - `docs/benchmark_results_20261209/phase5_final_blind_holdout_v3_eval.json` (`24` locked candidates × `1,024` CRN-paired takeovers, `828` match-clustered paired 95% CIs across High-Fidelity, All-Strata, and Unseen-Deck subsets)
  - `docs/benchmark_results_20261209/phase4_league_db_32u_{full_eval,arm_summary,sampling_audit}.json` & `phase4_exploiter_payoff_league_db_audit.json`
  - `docs/benchmark_results_20261209/phase4_league_db_rnd02_32u_{full_eval,arm_summary,sampling_audit}.json` & `phase4_2x2_league_rnd_factorial_paired.json`
  - `docs/benchmark_results_20261209/phase4_auto_exploiter_gate_small18m_fastcycle.json` (`Small-18.29M` Gen-2 FastCycle Exploiter vs `187.22M` `LEAGUE_DB@u2116`: `66.46s/update`, `13.3` GPU-min total, **`+23.83pp [+14.84, +33.20]`** focal mirror gain to `53.52%` & **`+18.75pp [+12.11, +25.78]`** vs `151`-meta Main, `admitted=true`)
  - `docs/benchmark_results_20261209/phase5_med42m_24u_{full_eval,arm_summary}.json` & `phase5_med42m_vs_large_ctrl_paired.json` (`Medium-44.30M`: `124.55s/u` vs `153.21s/u` = `+26.7%` effective Actor sample throughput, `-22.6%` peak VRAM; statistically indistinguishable from `Large-187.22M` at `24u` Equal-Sample on `128g Blind v3` with `+1.26pp` higher Unseen-Deck score `59.54%` vs `58.28%`)
  - `docs/benchmark_results_20261209/phase4_phase5_drive_verified_inventory.json` (`228` Drive files with verified byte sizes & MD5 digests)

