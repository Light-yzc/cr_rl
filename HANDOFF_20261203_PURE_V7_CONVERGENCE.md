# Clash Royale RL (`cr_rl`) 纯原生 `StateActorCritic` 精度修复、收敛突破与实机对齐交接文档

> **生成时间**：2026-12-03 10:45 (UTC+8，本机安全关停 & Colab G4 无人值守续跑版)  
> **仓库路径**：`G:\Code\cr_rl`（分支：`codex/training-game-budget` → 已推送远端 `origin/codex/training-game-budget`）  
> **架构硬约束**：**100% 纯原生 `StateActorCritic` 神经网络架构**（`not hasattr(model, "tactical_gate")`，彻底移除人工 4 卡循环分桶特征、人工战术门控与启发式阈值，完全依靠序列注意力与 PPO 自博弈端到端学习）。

---

## 1. 当前云端与本机实时状态（本机已安全清理可随时关机，Colab G4 正无人值守续跑！）

### 1.1 本机状态（`0` 残留守护进程，可安全关机）
- **模拟器与后台任务**：MuMu 实例 1（`127.0.0.1:16416`）、本地 `run_nulls_policy.py` 实机控制器、本地定时器和本地 `colab_g4_ops.py watch` 均已安全退出。
- **已落盘本地的核心纯模型检查点**：
  1. **离线总榜与天梯综合冠军**：`G:\Code\cr_rl\artifacts\v7h_pfsp_u80\actor_u0100.pt`
     - `320` 局 `valid`：**`Panel A = 115 / 192`（刷新项目历史第 1 纪录！）**，`Hero64 = 48 / 64`，`Blind64 = 37 / 64`，总分 **`200 / 320`**（较 `v6_mmd_ema_u200` 净增 `+14` 胜）。
     - 对称头对头（H2H）：胜 `v6_mmd_ema_u200` **`18 - 14`（`56.25%`）**；96 局对称胜 `v3_u80` **`49 - 47`（`51.04%`）**。
     - `1200+` 杯段紫水晶真人池完整 16 局实机报告：`G:\Code\cr_rl\artifacts\v7h_pfsp_u80\live_16match_report.md`（**`6W - 10L = 37.50%`**，较同杯段 `pure_sample`/`T070` 的 `18.75%` 胜率翻倍）。
  2. **三面板全超基线均衡冠军**：`G:\Code\cr_rl\artifacts\v7l_polish_u100\actor_latest_u0112.pt`（`SHA256 = 511c11ae86306d62...`）
     - `320` 局 `valid`：**`Panel A = 106 / 192`**、`Hero64 = 52 / 64`（`81.25%`，其中 `Hero BC = 30/32 = 93.75%`）、`Blind64 = 36 / 64`，总分 **`194 / 320`**（三个子面板同时全面超越 `v6_mmd_ema_u200` 的 `104 / 47 / 35`）。
  3. **主力卡组 `Hero96` 单项历史冠军**：`G:\Code\cr_rl\artifacts\v7f_native128_u80\actor_u0100.pt`
     - `320` 局 `valid`：`Panel A = 104`、`Hero64 = 52`、`Blind64 = 40`（`62.50%`），总分 **`196 / 320`**；`Hero96 = 84.0 / 96`（**`87.50%` 历史第 1**）。
  4. **近端锚定对照模型**：`G:\Code\cr_rl\artifacts\v7g_proximal_u80\actor_u0100.pt`（`196 / 320`，`Hero96 = 83 / 96`）。

### 1.2 Google Colab G4 云端状态（按指令保持独立续跑！）
- **硬件与存储**：`RTX PRO 6000 Blackwell`（96 GB VRAM），`/content` NVMe 剩余 **`28 GB`**，`/content/drive` Google Drive 剩余 **`27 GB`**。
- **正在运行的无人值守任务**：`longrun_plan_b_bc1264_v7m_sharp_u112`
  - 训练主管进程：`scripts/run_g4_v7m_sharp.py`（当前执行 `u=112 -> 124`）。
  - 无人值守续跑与云盘归档守护进程：`/tmp/v7m_unattended_daemon.py`（`PID 420463`），在 `u=124` 完成后将**自动无缝续跑 `u=140 -> 160 -> 180 -> 200` 每轮训练 + 320 局 `evaluate_plan_b_checkpoint.py` 全量评估**，并将每轮轻量化产物（`actor_export.pt`、`scores.json`、`decision.json`、`progress.jsonl`）自动原子备份至 Google Drive：
    - `/content/drive/MyDrive/cr_rl_ppo/training/longrun_plan_b_bc1264_v7m_sharp_u112_exports/`
    - `/content/drive/MyDrive/cr_rl_ppo/training/v7_pure_champions/{v7h_pfsp_u100, v7l_polish_u112}/`
- **为什么启动 `v7m_sharp_u112`**：
  - 实机复盘发现 `pure_factorized_sample` 在 `2.5 Hz`（每 `0.4s` 一帧）独立采样时，若策略保留模仿学习 `u0_BC` 的 `~2.4%` 尾部熵，在 `2.0 ~ 3.9` 圣水区间连续 20 帧仅有 2 费 `Rage` 合法时，累积误触空放 `Rage` 的概率高达 $1 - (1 - 0.024)^{20} \approx 38.5\%$。
  - `v7m_sharp_u112` 基于 `v7l_u112` 开启 `anchor_kl_deadzone = 0.08`、`lr = 8.0e-7`、`focal_deck_prob = 0.10`，并将 `Xbow, Mortar, RoyalRecruits, BattleRam, Pekka, MegaKnight` 全部纳入对手针对采样池，让**纯神经网络自身**在无人工规则前提下压低次优尾部概率、强化对大皮卡/超骑/皇家卫队/连弩的防守。

---

## 2. 本轮定位并根治的核心 Bug 清单

### 2.1 训练与评估精度截断修复（FP32 Card IDs + 冻结对手尾数保留）
1. **Blackwell BF16 下卡牌 ID（`1466`）与 16-bit `flags`（`F_AIR`）精度截断**：
   - 修复前：`autocast(bfloat16)` 下大于 `256` 的整数卡牌 ID 与实体位标志发生尾数舍入碰撞，导致相近 ID 卡牌共享错误嵌入。
   - 修复文件：[policy.py](file:///G:/Code/cr_rl/src/cr_rl/models/policy.py)、[state_policy.py](file:///G:/Code/cr_rl/src/cr_rl/models/state_policy.py)，在进入 BF16 线性层前以精确整数/FP32 提取卡牌 ID 与 16 位标志位，并将 `privileged_dropout` 固定为 `0.0`。
2. **冻结历史对手 `_prepare_frozen_opponent` 截断漂移**：
   - 修复文件：[state_selfplay.py](file:///G:/Code/cr_rl/src/cr_rl/training/state_selfplay.py#L293-L305)，保留关键 FP32 尾数后 `KL(actor_fp32 || frozen_bf16)` 从 **`0.2329` 骤降至 `0.000013`**，彻底消除向失真锚点对齐引发的 `u=80->100` 退化。
3. **PFSP 联赛池恢复与 KDA 时序注意力权重空间不可平均性**：
   - 修复文件：[league.py](file:///G:/Code/cr_rl/src/cr_rl/opponents/league.py)、[fast_publication.py](file:///G:/Code/cr_rl/src/cr_rl/training/fast_publication.py)、[state_ppo.py](file:///G:/Code/cr_rl/src/cr_rl/training/state_ppo.py)，恢复 `ema_decay = 0.95` 与相对路径解析，新增 `anchor_kl_deadzone` 支持。
   - 实验严格证实：带循环状态 `StateTemporalCore`（KDA）的模型跨轨迹线性融合（Polyak EMA / Model Soup）会因隐状态相位失配导致 `Panel A` 暴跌 `14~16` 分（`115 -> 99~101`），**单轨迹无 EMA 纯权重始终最优**。

### 2.2 真机传感器校准与 Sim-to-Live 对齐（零残余偏差验证）
1. **等级缩放与圣水节奏完全对齐 CrForge**：
   - 修复文件：[schema_adapter.py](file:///G:/Code/cr_rl/src/cr_rl/client/schema_adapter.py)、[run_nulls_policy.py](file:///G:/Code/cr_rl/scripts/run_nulls_policy.py)。
   - 新增撕裂内存页校验（过滤 `/proc/<pid>/mem` 瞬态脏读）、`target_level = 11`（将私服双边满级 16 级塔血 `7728/4858` 与兵种血量精确按 `256/409` 缩放至锦标赛 11 级 `4837/3041`）及 `crforge_header_parity = True`（修复 `H_FULL_BAR_MS = [28000, 14000, 9300]`）。
2. **五维物理对齐实证（`audit_5_suspects`）**：
   - **224 维 Header**：在 `1x`（`tick~1000`）与 `2x`（`tick~2800`）圣水阶段与云端 `CrForgeVector` 逐项 1:1 吻合。
   - **未识别实体名**：今日累计 **90+ 局**实机 `unmatched_names == {}`（`0` 未知实体）。
   - **推理精度**：本地 RTX 4090 上实机帧 `fp16` vs `bf16` vs `fp32` 顶层动作一致率 **`100.00%`**（`mean_wait_diff = 0.000041`，`0` 非有限帧）。
   - **采样步频**：实机决策帧中位间隔精确为 **`8.0 ticks`（`400ms`）**，与训练仿真器完全一致。

---

## 3. 离线验证集（`valid` 320 局 + 对称 H2H）完整成绩表

所有评估均在修复 FP32 卡牌 ID 后的统一评估器 [evaluate_plan_b_checkpoint.py](file:///G:/Code/cr_rl/scripts/evaluate_plan_b_checkpoint.py)（`factorized_sample`, `bf16`, `0` 人工先验）下完成：

| 模型版本 | 架构属性 | `Panel A` (192) | `Hero64` (64) | `Blind64` (64) | **320 局总分** | `Hero96` / 对称 H2H 关键验证 |
|---|---|---:|---:|---:|---:|---|
| `v6_mmd_ema_u200` (旧基线) | 纯模型 (EMA) | 104 | 47 | 35 | **186 / 320** | `Hero96 = 72.0/96 (75.00%)` |
| `v3b_u160` | 纯模型 | 109 | 53 | 31 | **193 / 320** | — |
| `v3_u80` (历史参考点) | 纯模型 | 111 | 55 | 39 | **205 / 320** | `Hero96 = 73.0/96 (76.04%)` |
| **`v7f_native128_u100`** | **100% 纯模型** | 104 | 52 | 40 (`62.5%`) | **196 / 320** (`+10`) | **`Hero96 = 84.0/96 (87.50% 纪录)`**；H2H 胜 `v6_u200` `17-15` |
| **`v7g_proximal_u100`** | **100% 纯模型** | 105 | 51 | 40 (`62.5%`) | **196 / 320** (`+10`) | `Hero96 = 83.0/96 (86.46%)`；96 局 H2H 胜 `v3_u80` **`51.04%`** (`+0.104` 皇冠差) |
| **`v7h_pfsp_u100`** | **100% 纯模型** | **115 (历史第1)** | 48 | 37 | **200 / 320** (`+14`) | H2H 胜 `v6_u200` **`18-14 (56.25%)`**；96 局 H2H 胜 `v3_u80` **`49-47 (51.04%)`** |
| `v7k_rtw_u120` | 纯模型 (`rtw=True`) | 98 | 44 | **42 (`65.6%` 纪录)** | 184 / 320 | 刷新盲测最高纪录，验证中途翻转 `reserve_to_wait` 需从头适配 |
| **`v7l_polish_u112`** | **100% 纯模型** | **106** (`>104`) | **52 (`81.3%`)** | **36** (`>35`) | **194 / 320** (`+8`) | **三子面板全超 `v6_u200`**；`Hero BC = 30/32 (93.75%)`；96 局平 `v3_u80` (`48-48`, `+0.094` 皇冠差) |

---

## 4. Null's Royale 实机验证与杯段/解码器归因总结

1. **非对称杯段膨胀现象（截图取证确认）**：
   - Null's Royale 新手木头竞技场每胜 `+50` 杯、每负仅 `-5` 杯（昨日 `v6_mmd_ema_u200` 在该新手段取得 `6W-10L = 37.50%`，对手平均出牌仅 `19.2` 次/局）。
   - 随着持续测试，账号 `qqq` 被单向推升至 **`1200+` 杯紫水晶高强度真人天梯**（每胜 `+22` 杯，对手平均出牌飙升至 **`25.1 ~ 27.1` 次/局**，遍布满级 `2.6` 速猪、`3.0` 连弩、女王皇家猪地震、冰法毒墓、经典自闭火箭桶、大皮卡锤等成熟体系）。
2. **同 `1200+` 真人杯段下的显著实机提升**：
   - `v7g/v7f/v7i` + `pure_sample`（槽位 `argmax`）或 `T070`：因 `Elixir Collector` 概率排第 2–3 位永远无法赢过 `argmax`（16 局仅下 1–2 次采集器，连续 120 秒卡死双 6 费槽位），且 `T070` 放大 `wait_logit` 导致每局满费漏水 `3.54s`，战绩均为 `3W - 13L (18.75%)`。
   - **[v7h_pfsp_u80/actor_u0100.pt](file:///G:/Code/cr_rl/artifacts/v7h_pfsp_u80/actor_u0100.pt) + 原始 `T=1.0` + `pure_factorized_sample`**（详见 [live_16match_report.md](file:///G:/Code/cr_rl/artifacts/v7h_pfsp_u80/live_16match_report.md)）：
     - 满费漏水压降至 **`1.13s/局`**（下降 `68%`）；
     - `Elixir Collector` 出牌量提升 **5 倍**（`2 -> 10` 次），`GiantHero` 技能确认触发升至 **18 次**（`0` 挂机局）；
     - 在 `1200+` 真人天梯先后击败冰法毒墓（`1-0`）、`2.6` 速猪（`1-0`，对手 40 次出牌）、矿工炸弹人神箭飓风（`2-1`）、矿工炸弹塔（`3-0`）、女巫速猪（`3-1`），完整 16 局战绩翻倍至 **`6W - 10L (37.50%)`**（其中 4 负为 `0-1` 一冠惜败）。
   - `v7l_polish_u112` 关机前已完成前 5 局热身（含 `3-0` 横扫经典自闭地狱塔火箭哥布林桶）。

---

## 5. 下次开机后的恢复、拉取与实机命令速查

### 5.1 检查 Colab G4 / Google Drive 上的 `v7m_sharp_u112` 进度并下载最新冠军权重
```powershell
Set-Location G:\Code\cr_rl

# 1) 查看云端 G4 实例状态与最新评估分数（若实例仍在线）
& F:\yzc\Miniconda\python.exe scripts\colab_g4_ops.py --run longrun_plan_b_bc1264_v7m_sharp_u112 status

# 2) 使用 16 并发 zlib 通道高速下载并校验最新权重（约 55 秒）
& F:\yzc\Miniconda\python.exe scripts\colab_g4_ops.py --run longrun_plan_b_bc1264_v7m_sharp_u112 download-actors --out G:\Code\cr_rl\artifacts\v7m_sharp_u112 --streams 16
```
> 若开机时 Colab 实例已超时回收，所有已完成轮次（`update_000124` ~ `update_000200`）的 `actor_export.pt` 与 `scores.json` 均已由守护进程自动归档在 Google Drive 的 `MyDrive/cr_rl_ppo/training/longrun_plan_b_bc1264_v7m_sharp_u112_exports/` 目录中。

### 5.2 启动 MuMu 并运行零启发式 16 局连续实机测试
```powershell
# 启动 MuMu 实例 1
& "E:\Program Files\Netease\MuMu\nx_main\MuMuManager.exe" control -v 1 launch

# 运行 v7l_u112（或新下载的 v7m_sharp 权重）16 局实机验证
powershell -ExecutionPolicy Bypass -File G:\Code\cr_rl\scripts\start_nulls_policy.ps1 `
  -PythonExecutable F:\yzc\Miniconda\envs\cs285\python.exe `
  -AdbExecutable G:\sdk\platform-tools\adb.exe `
  -Serial 127.0.0.1:16416 `
  -Checkpoint G:\Code\cr_rl\artifacts\v7l_polish_u100\actor_latest_u0112.pt `
  -Matches 16 -SelectionMode pure_factorized_sample -TileTemperature 0 `
  -EnableAbilities -AutoBattle -NoResultPrompt
```

### 5.3 本地单元测试回归命令（57 项全绿）
```powershell
Set-Location G:\Code\cr_rl
$env:PYTHONPATH = "G:\Code\cr_rl\src;G:\Code\cr_rl;G:\Code\cr_rl\.cache\vendor\crforge\python"
& F:\yzc\Miniconda\envs\cs285\python.exe -m pytest tests/test_precision_and_tactical_gate.py tests/test_nulls_adapter.py tests/test_fast_publication.py tests/test_v7_supervisor.py tests/test_async_checkpoint.py tests/test_selfplay_convergence_cli.py tests/test_test_time_search.py -q
```
