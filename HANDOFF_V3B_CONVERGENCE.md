# Clash Royale RL (`cr_rl`) `Plan B v3b` 交接文档

> 生成时间：2026-12-01 11:32 (UTC+8)  
> 仓库路径：`G:\Code\cr_rl`（分支：`codex/training-game-budget`，HEAD：`f0dd936` + 本地未提交 `v3/v3b` 改造，54 项本地 `pytest` 全绿）  
> 目标：在不引入任何客户端硬编码启发式的前提下，训练并收敛架构 v3 PPO 策略，兼顾通用 1,264 套天梯卡组实力与用户实打升级卡组（**Evo Wizard + Evo MinionHorde + Hero Giant**：`[ZapMachine, Elixir Collector, Wizard, Rage, Giant, DarkPrince, MiniPekka, MinionHorde]`，`slots: [0, 0, 1, 0, 2, 0, 0, 1]`，`King_PrincessTowers`）。

---

## 1. 当前实机与云端状态（先看这里，付费 L4 正在运行！）

- **Google Colab 运行时**：用户刚开启了一台**付费 NVIDIA L4**（`22.03 GiB` VRAM，`BF16: True`，`12` vCPUs，Google Drive 已挂载于 `/content/drive/MyDrive/cr_rl_ppo`）。
  - **绝对红线**：不要空转浪费付费 GPU；发现确定性错误或发散红线必须立停！
- **当前训练进程状态**：`longrun_plan_b_bc1264_v3b_anc003` **已于 11:34 在 L4 上成功启动**（`RESTORED_AND_STARTED_OK`，从 Drive `v3_u80` 恢复，`controller_pid=5156`，7 条联盟池完整校验通过，详见第 6 节回执）。
- **本机环境**：
  - OS：Windows PowerShell（注意命令分隔用 `;`，**不要用 `&&`**）。
  - **Colab CLI Python**（含 `colab_cli`）：`F:\yzc\Miniconda\python.exe`
  - **PyTorch / pytest / pyarrow Python**：`F:\yzc\Miniconda\envs\cs285\python.exe`（需设置 `$env:PYTHONPATH="G:\Code\cr_rl\src"`）
  - **本机 RTX 4090 功耗墙硬约束**：必须保持在 **250W**。
  - **MuMu 模拟器**：`127.0.0.1:16416`（测试 Hero Giant 技能按钮前，需先校准 `configs/nulls_abilities_900x1600.json` 的英雄技能坐标再传 `-EnableAbilities`）。
- **Google Drive 重要资产（严禁删除！）**：
  - 通用 `u=0` BC 锚点：`/content/drive/MyDrive/cr_rl_ppo/preparation/anchor_actor.pt`（SHA16 = `e0f881b126503bed`）
  - 通用 `u=0` BC 种子：`/content/drive/MyDrive/cr_rl_ppo/preparation/best_with_v3_critic_v2.pt`（SHA16 = `3904a8c2428aa5d4`）
  - 固定历史验证对手：`/content/drive/MyDrive/cr_rl_ppo/preparation/validation_history_u2080.pt`
  - **当前实测冠军 `v3_u80`（安全备份）**：`/content/drive/MyDrive/cr_rl_ppo/training/longrun_plan_b_bc1264_v3/best_validation/`
    - `ppo_best_val.pt`（`updates=80`，含 actor/critic/双 Adam/RNG）
    - `actor_best_val.pt`（708.7 MiB，**用户希望尽快下回本机试打 MuMu 真人！**）
    - `best_validation.json`
  - 发散对照组 `v3_u180`：`/content/drive/MyDrive/cr_rl_ppo/training/longrun_plan_b_bc1264_v3/generations/update_000180/`
  - 6 个已校验的历史 PPO 种子（`[60, 170, 240, 929, 2080, 2140]`）：见 `scripts/colab_g4_ops.py` `_v3b_candidates`。
- **后台定时器 / 子任务**：本会话无遗留 cron 定时器。

---

## 2. 已完成的实证结论：为何 `v3` 在 `u=80` 达峰后于 `u=80→180` 发散崩盘

### 2.1 同版本 256 局配对实测基准（`bf16`，双边 A1 解码器，同随机种子）

| 检查点 | Panel A 总分 (192局) | vs BC (96局) | vs BC 留出 (66局) | vs Hist `u2080` (96局) | vs Hist 留出 (66局) | **Hero Giant 专项 (64局)** |
|---|---:|---:|---:|---:|---:|---:|
| `u0` 通用 BC | `47.92%` (`92/192`) | `55.21%` | `53.03%` | `40.62%` | `31.82%` | `78.12%` (`50/64`) |
| `v1_u135` (32套, `anc=0`) | `48.44%` (`93/192`) | `46.88%` | `39.39%` | `50.00%` | `42.42%` | `81.25%` (`52/64`) |
| `v3_u41` (1264套, `anc=0`) | `49.48%` (`95/192`) | `58.33%` | `57.58%` | `40.62%` | `34.85%` | `84.38%` (`54/64`) |
| **`v3_u80`（当前冠军）** | **`57.81%` (`111/192`)** | **`60.42%`** | **`56.06%` (`37/66`)** | **`55.21%`** | **`48.48%` (`32/66`)** | **`85.94%` (`55/64`: BC 96.9% / Hist 75.0%)** |
| **`v3_u180`（发散崩盘）** | **`42.71%` (`82/192`)** | `46.88%` | `39.39%` | `38.54%` | `34.85%` | **`65.62%` (`42/64`: BC 81.3% / Hist 50.0%)** |

### 2.2 已查明的三大根因（已与 Codex Astra 达成共识）

1. **数值根因（100% 实证）：`CRRL_ALLOW_TF32=1` 把 rollout/重算误差放大 1,000 倍**
   - 在 `v3_u185` 同一批 8 局长对局（1,841 步）上做 4 臂对照（均开启 compact / fused_proj / gqa_append）：
     - `TF32=1, kda_fused_step=1`：`max |Δlogp| = 0.004572`
     - `TF32=1, kda_fused_step=0`：`max |Δlogp| = 0.004124`
     - **`TF32=0, kda_fused_step=1`：`max |Δlogp| = 0.000005`（下降 1,000 倍！）**
     - **`TF32=0, kda_fused_step=0`：`max |Δlogp| = 0.000004`**
   - 证明 4 项 Triton/Compact 加速全清白；但 `TF32=1` 在后期锐化权重下导致 `initErr` 飙到 `0.15–0.56–1.11`，突破旧 `.40` 安全阀并让首步 PPO ratio 直接越过 `clip=0.15`。
   - 额外已修复的缓存 bug：`CRRL_KDA_FUSED_PROJECTIONS=1` 下 `AdamW(fused=True)` / `.data.copy_()` 不递增 `p._version` 导致 `_projection_cache` 过期，已用 `StateTemporalCore.invalidate_caches()` + `mark_weights_updated()` 彻底修复并加了 CUDA 回归单测。
2. **训练动力学根因：`anchor_kl_coef=0`（无固定锚点）+ 峰值后维持偏高固定步长 `3.5e-6`**
   - `reference_kl=0.01` 只拉住上一轮移动参考点；连续 100 轮合规更新（`rej=0`）仍将策略漂离 `u80` 有效流形，伴随 `tKL` 涨 25 倍（`0.00008 → 0.00195`）、裁剪前 `gn` 涨至 `3.1–3.8`（峰 `6.99`）。
3. **基础设施与备份缺口（均已修复）**：
   - `cr_train_pipeline.py` 以前把确定性 `log-prob mismatch` 无差别重试 40 次白烧 GPU → 已改为专用退出码 `42` 立停。
   - `best_validation` 以前不保存配套 `opponent_pool.json`，且 `--resume` 缺池时会静默退化为 1 条 anchor 空池并跳过 6 个历史种子 → 已修。

---

## 3. 本轮已完成的所有代码改造（全部位于 `G:\Code\cr_rl`，尚未 git commit）

54 项本地 `pytest`（`test_deck_augmentation`, `test_league_governance`, `test_factorized_ppo_kl`, `test_adaptive_kl`, `test_state_temporal`）已于 11:29 **100% 全绿通过**。

| 文件 | 改动说明 |
|---|---|
| `configs/decks_bc_ladder_verified_1264.yaml` | 1,264 套 0-fault 真实天梯卡组（严格排除 8 个 `holdout_*` 家族零泄漏），`explicit_weights`: `0.98 * √freq/Z + 0.02 * user_hero_giant`（`eff_N=578.9`） |
| `configs/decks_eval_plan_b_hero_giant.yaml` | 64 局 Hero Giant 专项评测面板（24 局 vs 3 个镜像/对阵族） |
| `src/cr_rl/training/deck_augmentation.py` + `tests/test_deck_augmentation.py` | 支持 `deck_sampling.mode = explicit_weights` |
| `scripts/evaluate_state_policy.py` | 支持 `hero_giant_sparky` cohort 统计 |
| `src/cr_rl/models/state_temporal.py` & `state_policy.py` & `tests/test_state_temporal.py` | 修复 `KDA_FUSED_PROJECTIONS` 在 `fused AdamW` / `.data.copy_()` 下的过期投影缓存 bug + CUDA 回归单测 |
| `src/cr_rl/training/state_selfplay.py` | ① L796 显式控制 `TF32`（`matmul` & `cudnn` 按 `CRRL_ALLOW_TF32==1` 开关，记录 `self.tf32_effective`）；② 保存 `best_validation` 时同步快照 `opponent_pool_best_val.json` |
| `src/cr_rl/training/state_ppo.py` | ① 新增 `NonRetryableTrainingError`，两条 log-prob mismatch 均抛此异常；② 拆分并记录 `anchor_card_kl` 与 `anchor_tile_kl`；③ `anchor_kl_coef > 0` 时硬断言 anchor 存在且每个有效 segment 缓存行数精确匹配，杜绝静默失效 |
| `scripts/train_selfplay.py` | 捕获 `(NonRetryableTrainingError, ValueError, KeyError, AssertionError)` 直接以退出码 **`42`** 退出 |
| `scripts/cr_train_pipeline.py` | ① 显式注入 `CRRL_ALLOW_TF32=0/1` 及 5 项 rollout 优化开关（`rollout_frame_graphs=False`）；② 收到子进程退出码 **`42`** 立刻终止 watchdog（`trainer_non_retryable_stop`，0 次盲目重试） |
| `scripts/colab_g4_ops.py` | ① `is_v3b_fork` 自动从 Drive `v3/best_validation/ppo_best_val.pt` (`u=80`) 恢复并重建完整 7 条联盟池（1 anchor + 6 已校验历史种子，缺任意一条直接报错）；② `plan_b` 跳过无用的多 GB BC/replay zip 拷贝提速启动；③ **L4 22GB 适配**（`bf16`, `ppo_actor_fp32=True`, `gradient_checkpointing=True`, `temporal_checkpoint_mode="block"`, `envs=48 × steps=400 = 19,200` 与 G4 `96×200` 等样本量，`actor_batch_size=2`, `critic_batch_size=2`, `frame_microbatch=128`, `cache_reference=True`）；④ `v3b` 配方：`actor_lr=2.5e-6` 四项锁死、`critic_lr=1.5e-5`、`anchor_kl_coef=0.003`、`allow_tf32=False`、`max_initial_logp_error=0.05` |

> 注：`src/cr_rl/models/{gqa_triton.py, rollout_frame_graph.py, kda_triton.py, policy.py}`, `src/cr_rl/envs/crforge.py`, `scripts/{run_nulls_policy.py, start_nulls_policy.ps1}`, `configs/nulls_abilities_900x1600.json` 等既有工作区修改来自先前并行优化/客户端改动，**请勿 `git checkout --` 误删**！

---

## 4. 接手后立即要做的 4 件事（按优先级）

### 优先级 1：检查 L4 上 `v3b` 的首轮 `u=81` 验收（绝不盲跑！）
运行监控脚本（已更新支持 `ancC / ancT / vram / exit.json`）：
```powershell
& F:\yzc\Miniconda\python.exe -c "import sys; sys.path.insert(0, r'G:\Code\cr_rl\scripts'); import colab_g4_ops as c; conn=c._connect_existing_colab(); print(conn['exec'](open(r'C:\Users\Administrator\.gemini\antigravity-cli\brain\8f328ba1-51f9-4a6e-9b25-8766021cdd07\scratch\g4_longrun_status.py', encoding='utf-8').read(), timeout_sec=60))"
```
**必须逐项核对 `u=81` 输出**：
1. **无 OOM**：`vram < 21.0G`（若 `envs=48` 或 `actor_batch_size=2` OOM，立刻把 `colab_g4_ops.py` L4 改成 `envs=32, steps=600` 或 `actor_batch_size=1` 重启）。
2. **数值锁定**：进程环境变量有 `CRRL_ALLOW_TF32=0`，且 `initErr <= 0.05`（预期 `~0.000005–0.001`）。
3. **Anchor 真正生效**：`ancKL > 0` 且 `C > 0` (`anchor_card_kl`)、`T > 0` (`anchor_tile_kl`)。
4. **LR 与联盟池**：`lr = 2.50e-06`、`pool = 7`、`fault = 0`、`CRRL_ROLLOUT_FRAME_GRAPHS` 不存在、其余 4 项 Triton/Compact 标志为 `1`。

### 优先级 2：把 Drive 上的冠军 `v3_u80/actor_best_val.pt`（709 MiB）下载回本机供用户测 MuMu 真人
用户明确要求“另外你可以下了”，趁 L4 跑着可直接通过 Colab HTTP 下载（不影响训练进程，走 `best_val`）：
```powershell
& F:\yzc\Miniconda\python.exe G:\Code\cr_rl\scripts\colab_g4_ops.py --run longrun_plan_b_bc1264_v3 download-actors --out G:\Code\cr_rl\artifacts\v3_u80
```
（注：该命令会把 `latest` 和 `best_val` 都拉下来；如果只想拉 `best_val` 省时间，可微调或直接让它下完，拿到 `G:\Code\cr_rl\artifacts\v3_u80\actor_best_val.pt` 后验证 `updates == 80` 即可通知用户测试 MuMu！）

### 优先级 3：严格执行 `+20` 轮分段门禁监控（绝不放任发散烧 GPU！）
每满 20 轮（`u=100`, `u=120`, `u=140`, `u=160`）检查指标与验证，**先确认过门再放行下一段**：

- **每轮自动红线**：
  - 硬停（退出码 42，0 重试）：`initErr > 0.05`、NaN/Inf、anchor segment 漏算。
  - 提前报警（立刻暂停做完整 256 局面板）：近 5 轮中位数**同时**满足 `tKL > 0.0012` 且裁剪前 `gn > 3.0`。
- **分段成绩门**（四项基础底线须同时满足：`Panel A >= 105/192`、`Hero64 >= 52/64`、`BC 留出 >= 34/66`、`Hist 留出 >= 29/66`）：
  - **`u=100`**：过数值门 + 过四项底线 → 放行至 `u=120`；若 `A <= 99/192` 或 `Hero <= 47/64`，**立刻停机止损！**
  - **`u=120`**：过四项底线 **且**（`A >= 111/192` 或 `Hero >= 55/64`）→ 放行至 `u=140`；若两项均低于 `v3_u80` 冠军即停训，按诊断切换单变量对照：
    - 若相对 `u0` 的 `anchor_card_kl / anchor_tile_kl` 持续拉大且掉分 → 从最后通过点改 **`anchor_kl_coef: 0.003 → 0.005`**。
    - 若相对 `u0` 距离平稳但单轮 `tKL / gn` 抬头 → 从最后通过点改 **`actor_lr: 2.5e-6 → 2.0e-6`**。
  - **`u=140` / `u=160`**：用新封存随机种子与冻结 `v3_u80` 同局配对，确认至少一项主指标正向提升且不弱于非劣界（`A: -3pp / Hero: -5pp`）才晋升新冠军。
- **L4 云盘上传配额**：当前 `publication_interval=20`（L4 约 30-45 分钟发一次 ~1.8 GB），日均上传 <100 GB，远低于 Google Drive 750 GB/天限额，安全。

### 优先级 4：整理干净的本地 `git commit`
等 `u=81` 实测确认 L4 跑稳且无 OOM 调整后，可将本地 `v3/v3b` 改动整理成干净 commit（注意把不相关的客户端本地修改分开）。

---

## 5. 常用操作速查

- **停止 Colab 训练**（优雅停机，保存断点）：
  ```powershell
  & F:\yzc\Miniconda\python.exe G:\Code\cr_rl\scripts\colab_g4_ops.py --run longrun_plan_b_bc1264_v3b_anc003 stop
  ```
- **重推本地代码并重启训练**：
  ```powershell
  & F:\yzc\Miniconda\python.exe G:\Code\cr_rl\scripts\colab_g4_ops.py --run longrun_plan_b_bc1264_v3b_anc003 restore-and-start
  ```
- **完整 256 局配对评测**（`192g Panel A` + `64g Hero Giant Panel B`）：
  参考 `scripts/evaluate_state_policy.py`（`--decks configs/decks_eval_plan_b.yaml` 及 `configs/decks_eval_plan_b_hero_giant.yaml`，`--action-mode factorized_sample --precision bf16`，对手分别为 `anchor_actor.pt` 和 `validation_history_u2080.pt`）。
- **本会话相关设计文档与记录**：
  - 完整收敛计划：`C:\Users\Administrator\.gemini\antigravity-cli\brain\8f328ba1-51f9-4a6e-9b25-8766021cdd07\v3b_convergence_plan.md`
  - Codex Astra 评审原文：`C:\Users\Administrator\.gemini\antigravity-cli\brain\8f328ba1-51f9-4a6e-9b25-8766021cdd07\scratch\astra_convergence_plan_output.md`
  - 监控脚本：`C:\Users\Administrator\.gemini\antigravity-cli\brain\8f328ba1-51f9-4a6e-9b25-8766021cdd07\scratch\g4_longrun_status.py`

---

## 6. L4 实时启动回执（11:34:30 已确认成功启动）
```text
[plan_b] Verified fixed u=0 anchor sha=e0f881b126503bed (v3b fork mode)
[v3b_fork] Forked u=80 from Drive v3/best_validation with 7 pool entries (seeds=[60, 170, 240, 929, 2080, 2140])
status: RESTORED_AND_STARTED_OK
gpu: NVIDIA L4 (22.0 GiB VRAM, 12 CPUs)
profile: l4_22g_plan_b_sym32_bc1264_v3_anc003
run_name: longrun_plan_b_bc1264_v3b_anc003
restored_from_update: 80
controller_pid: 5156
elapsed_sec: 206.7
```
> 下个 agent 接手后请立刻执行第 4 节优先级 1（核对 `u=81` 显存/数值/`ancC`/`ancT`/`TF32=0`）和优先级 2（把 `v3_u80/actor_best_val.pt` 拉回本机）。
