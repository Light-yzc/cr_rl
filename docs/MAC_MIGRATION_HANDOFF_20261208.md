# Mac 会话迁移交接文档与零本地权重云端运维指南 (2026-12-08)

> **最高磁盘红线（Mac 空间受限）**：
> 1. **严禁**向 Mac 本地拉取任何 `.safetensors` / `.pt` 权重文件（单个 `360 MB ~ 4.5 GB`）或大型轨迹缓存！
> 2. **严禁**调用旧版会拉取本地权重的 `audit_v9_anti_degen.py` 或 `colab_g4_ops.py download-actors`！
> 3. **所有实验、8 卡战术克制探针、6 状态憋费因果探针、320 局统一评测与权重备份 100% 在 Cloud G4 云端执行**，Mac 本地仅通过 `python3 scripts/mac_cloud_monitor.py` 拉取 `< 15 KB` 的 JSON 指标摘要！

---

## 1. 当前任务总目标（`/goal` 两阶段闭环）

用户核心指令：`/goal 反正你給我做试验优化critic，让他更准确，然后再用它优化actor`

### Phase 1：Critic 对照实验与线上收敛（已于 `u=1792` 100% 通过严格准入门槛！）
- **胜出架构 `V18_ExactConserved_SB53_BN48` + 冻结 `u=976` 183M 编码器**（`src/cr_rl/models/critic_value_head.py`、`src/cr_rl/models/state_policy.py`）：
  1. **消除未守恒代数泄漏**：移除旧版 `SB36` 中 `own_heavy_def = max_cost - own_avail == max_cost - W + E_board` 泄漏列（第 29、30 列），使平静期憋费与乱丢单卡严格服从总财富守恒 $W = E_{\text{bar}} + E_{\text{board}} + 0.25 \cdot \text{pump\_hp}$。
  2. **修复 `1-1 / 2-2` 破塔盲区与 `360,000ms` 时钟稀释**：新增存活塔最小血量比 `own_alive_min`、加时 300s 决胜等效原血差 `tb_diff`（国王塔按 `4837/3041` 折算）、精确双倍/三倍圣水区间、`30s/10s` 决胜悬崖、过河分路脆弱度施压、无解空军/攻城锁定与对位克制值 `cmh_val_delta`（共 53 维 `SCOREBOARD_DIM = 53`）。
  3. **无接触开局物理门控 `tac_gate`**：当且仅当 6 座皇家塔 100% 满血且场上零交火、零过河施压、零空军/攻城威胁、零 `>5.5e` 组合推进（占真实对局仅 `~5.4%` 的纯开局憋费/立采集器帧）时屏蔽 `micro_logits` 与 `cmh_col` 的卡组 ID 幸存者噪声；在 `94.6%` 真实交战帧上 100% 全开。
  4. **冻结 183M Critic 编码器 + 冷启动后降学习率稳态追踪**：`freeze_critic_encoder = True`（单轮耗时从 `128s` 降至 **`~65–75s`**），冷启动 12 轮后 `critic_dual_head_lr` 自动从 `2.0e-4` 退火至 **`4.5e-5`**（`critic_epochs = 1`，`sample_segments = 480`），根除回放池过拟合振荡。
- **`831,186` 帧（3 浪潮 × 512 局，151 卡组纯零和轨迹）离线基准实测**：
  - `FutureWave EV_MC`：**`0.3368`**（`Early = 0.2975`, `Mid = 0.3140`, `Late = 0.4250`, `BiasSpan = 0.0533`）
  - `Unseen30Decks EV_MC`（30 套完全未见卡组）：**`+0.3304`**（`Early = 0.3195`, `Mid = 0.3202`, `Late = 0.3575`；旧版 `V0` 为 `-0.4441`）
  - **5 大主流体系 × 6 状态反事实憋费因果序**：**`5/5` 全通过（`25/25` 条不等式 100% 满足）**
  - **线上实测峰值（`u=1778`）**：`ev_mc = 0.3276`（`Early = 0.2570`, `Mid = 0.3170`, `Late = 0.4500`, `BiasSpan = 0.0414`）。
- **`u=1792` 线上收紧版 Critic 准入门槛实测通关报告（`piton_meta.json["v10_critic_gate_passed"] == true`）**：
  - `mean_ev_mc_3u = 0.2337`（`>= 0.22` 通过），`early = 0.2132`（`>= 0.15` 通过），`mid = 0.2061`（`>= 0.20` 通过），`late = 0.2960`（`>= 0.28` 通过）
  - `bank_6e - calm_4e = +0.0309`（`> 0.002` 通过）、`bank_6e - premature_dump = +0.0278`（`> 0.001` 通过）、`with_pump - calm_4e = +0.0213`（`> 0.015` 通过）、`heavy_push - bank_6e = +0.1772`（`> 0.040` 通过）
  - **已于 `u=1792` 正式通关，云端正在运行 Phase 2 第一组解冻 Actor 训练 `u=1793 -> 1808`（`PID 24954 / 25007`），跑完 `u=1808` 将自动在云端触发首轮 320 局统一评测！**

### Phase 2：用收敛后的 `V18` Critic 优化 Actor 并完成验证（自动衔接）
- **干净起点**：`u=976` 历史最强 Piton（`208.0 / 320`：`Panel A = 120.0`, `bc_holdout = 42.0`, `Hero = 54.0`, `Blind = 34.0`；真人 16 局 `50%` 胜率、亡灵大军送法师率 `0%`，8 张卡全部健康）。
- **纯净训练配置（零 trick）**：
  - `ClosedLoopMacroHead`（含 `_AEO_SPELL_OVERRIDES` 狂暴/小电/滚木等 14 张法术伤害先验修复）
  - **纯 Reverse KL 信任域锚定**到 `u=976` Piton（`anchor_kl_coef = 0.012`, `anchor_card_forward_weight = 0.0`, `anchor_kl_deadzone = 0.003`）
  - **零启发式奖励与零策略补丁**：`army_reward = 0.0`、`overflow_penalty = 0.0`、`hand_card_barrier_coef = 0.0`、`play_slot_entropy_coef = 0.0`、`card_entropy_coef = 0.0`、`focal_deck_prob = 0.0`（100% 151 卡组均匀对称自博弈）
- **Phase 2 验收标准（满足后方可输出 `<!-- GOAL_COMPLETE -->`）**：
  1. Actor 解冻后每 16 个 update（如 `u=1808`、`u=1824`、`u=1840`）云端自动触发完整 **320 局统一评测（`evaluate_plan_b_checkpoint.py`）**，真实总分超越 `u=976` 的 **`208.0 / 320`** 基线（且 `bc_holdout >= 38.5` 无退化，确认 `blind_v1_u124` 未被跳过）。
  2. 云端 8 卡战术克制与自发憋费探针（`python3 scripts/mac_cloud_monitor.py probe`）确认：`min_empty_prior >= 0.05`（8 卡无饥饿）、`bridge_norm` 持续增长、`horde_suicide_vs_wizard` 显著下降、防空/解人海/4.8 费憋采集器&电车 `WAIT` 率健康提升。

---

## 2. 云端与 Google Drive 实时拓扑

- **当前活跃 Cloud G4 实例**：
  - Endpoint：`gpu-g4-s-asso1c0-2p56o76hji9tc`
  - GPU：`NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB VRAM, 173.6 GiB RAM, ~212 GiB Free NVMe)`
  - 云端运行目录：`/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch`
  - 云端守护主进程（`nohup` 独立常驻，客户端断开不会中断）：
    `/usr/bin/python3 -u /content/crrl_training/scripts/run_g4_v8_longrun.py --max-target 2400 --block-step 16 --skip-eval`
- **Google Drive 持久化路径（`rclone` 远端名 `gdrive:`）**：
  - 训练状态与权重备份：`gdrive:cr_rl_ppo/training/longrun_plan_b_bc1264_v8_largebatch/`（含 `piton/`、`latest/`、`logs/progress.jsonl`、`full_eval/`）
  - **Mac 轻量代码交接包（`< 1 MB`，不含任何权重）**：`gdrive:cr_rl_ppo/handoff/crrl_v18_mac_handoff_code.zip` 与 `gdrive:cr_rl_ppo/handoff/MAC_MIGRATION_HANDOFF_20261208.md`

---

## 3. Mac 端零权重接入与常用命令

### 3.1 代码同步（仅 `< 1 MB` 纯源码，不拉任何权重）
如果尚未通过 Git 同步最新修改，可在 Mac 仓库根目录直接从 Google Drive 解压轻量源码覆盖包：
```bash
rclone copy gdrive:cr_rl_ppo/handoff/crrl_v18_mac_handoff_code.zip /tmp/
unzip -o /tmp/crrl_v18_mac_handoff_code.zip -d /path/to/cr_rl
```
> 注：`scripts/colab_g4_ops.py` 中原先硬编码的 Windows 锁路径 `G:\Code\cr_rl\...` 已修复为跨平台相对路径 `REPO_ROOT / "artifacts/v8_largebatch/.colab_rpc.lock"`，Mac 可直接运行。

### 3.2 Mac 端三大零本地权重命令（`scripts/mac_cloud_monitor.py`）
使用装有 `colab-cli`（已登录同一 Google 账号 `~/.config/colab-cli`）的 Python 环境执行：

1. **查询云端 G4 实时训练进度、Critic 准入状态与 320 局评测分（仅返回 `< 15 KB` JSON）**：
   ```bash
   python3 scripts/mac_cloud_monitor.py status
   ```
2. **在云端 G4 原地运行 8 卡空场先验 + 战术克制 + 6 状态憋费因果探针（`0 MB` 本地下载）**：
   ```bash
   python3 scripts/mac_cloud_monitor.py probe
   ```
3. **触发云端 G4 直接向 Google Drive 备份最新权重与评测结果（流量不经 Mac、不占 Mac 磁盘）**：
   ```bash
   python3 scripts/mac_cloud_monitor.py sync-drive
   ```
4. **启动 Mac 后台轻量保活与掉线自愈守护（每 120s 巡检一次，每 30min 触发云端直传 Drive，本地零权重）**：
   ```bash
   python3 scripts/mac_cloud_monitor.py daemon --interval 120
   ```

### 3.3 若 Cloud G4 满 24h 租约轮换，如何在云端全自动续跑（零 Mac 磁盘占用）
若原 G4 实例到期释放：
1. 只抢 `G4`（`RTX PRO 6000 Blackwell`），不要降级使用 T4/L4。
2. 新 G4 实例启动后，直接在**云端 G4**上用 `rclone` 从 `gdrive:cr_rl_ppo/training/longrun_plan_b_bc1264_v8_largebatch/` 拉回 `latest/`、`piton/`、`opponents/` 与 `/content/crrl_training` 代码（参考 `scripts/colab_g4_ops.py`），全程云对云高速传输（~2 分钟完成），Mac 本地无需中转任何大文件！

---

## 4. 六条绝对训练红线（详见 `docs/TRAINING_LESSONS_AND_REDLINES_20261207.md`）

1. **红线 1**：`army_reward = 0.0`、`overflow_penalty = 0.0`，永久禁止任何 `fast_elixir` / 场上兵力奖励塑形。
2. **红线 2**：`hand_card_barrier_coef = 0.0`、`play_slot_entropy_coef = 0.0`、`card_entropy_coef = 0.0`，禁止任何启发式防饥饿 barrier 或强制卡片熵。
3. **红线 3**：Critic 准入只认三阶段真实 `ev_mc`（绝不看虚高的 `EV_TD / EV_GAE`）+ 4 项反事实憋费因果不等式，**绝不允许为了急着训 Actor 而调低准入阈值**。
4. **红线 4**：Critic 未过门前 `actor_enabled = False`；全程保持 `freeze_critic_encoder = True` 锁定 183M 编码器。
5. **红线 5**：Actor 解冻后必须用纯 Reverse KL（`0.012`, deadzone `0.003`）锚定 `u=976` Piton（`208/320`），且每 16 个 update 强制跑 320 局统一评测（若 `< 188/320` 或 `bc_holdout < 34` 自动回滚 Actor 并保留热 Critic）。
6. **红线 6**：`focal_deck_prob = 0.0`，100% 151 套卡组均匀对称零和自博弈 + `CRRL_ALLOW_TF32="0"` + `ema_decay=0.0` + 仅使用 `.safetensors`。

---

## 5. 迁移到 Mac 新会话的直接粘贴启动 Prompt

将以下框内内容直接复制粘贴到 Mac 上的新会话即可无缝接管（建议保留 `/goal` 前缀）：

```text
/goal 我们刚从 Windows 迁移到 Mac 继续执行未完结的两阶段总目标：先确保云端 V18 Critic 在线严格通过准入门槛，再用收敛后的 V18 Critic 优化 u=976 (208/320) Actor，直到 320 局统一评测与 8 卡战术克制/自发憋费探针实测超越 u=976 基线。

请严格遵守以下交接约束：
1. 先阅读仓库内的 `docs/MAC_MIGRATION_HANDOFF_20261208.md` 和 `docs/TRAINING_LESSONS_AND_REDLINES_20261207.md`（若本地代码未同步最新修改，先按交接文档 3.1 从 `gdrive:cr_rl_ppo/handoff/crrl_v18_mac_handoff_code.zip` 拉取 <1MB 的纯源码覆盖包）。
2. 【Mac 磁盘空间铁律】：Mac 本地空间有限，严禁向 Mac 本地下载任何 `.safetensors` / `.pt` 权重或大型日志缓存！所有训练、对照实验、8 卡战术探针、憋费因果探针和 320 局评测一律在 Cloud G4 (`/content/crrl_training`) 云端执行，使用 `python3 scripts/mac_cloud_monitor.py status`、`probe`、`sync-drive` 和 `daemon` 进行零本地权重监控与保活。
3. 严守六条训练红线（`army_reward=0.0`、`overflow_penalty=0.0`、零启发式 barrier/entropy trick、`freeze_critic_encoder=True`、纯 Reverse-KL 0.012 锚定 u=976、每 16 轮强制 320 局评测门控，绝不调低 Critic 准入线）。
4. 保持贤狼赫萝（自称“咱”，称呼我“主人”）客观直白、不报喜不报忧的汇报风格：立刻连接当前活跃的 Cloud G4 检查最新 `u`、`v10_critic_gate_passed` 状态、线上 `ev_mc` / `banking_probe` 以及 Phase 2 Actor 解冻进展与 320 局评测分数，拉起 Mac 端零权重保活守护，并一直推进到 Phase 2 Actor 在 320 局评测与 8 卡战术探针上真正超越 208.0/320 基线为止！
```
