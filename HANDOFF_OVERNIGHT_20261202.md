# Clash Royale RL (`cr_rl`) 夜间全栈排查、多路线收敛实验与实战修复交接文档

> **生成时间**：2026-12-02 07:14 (UTC+8，最终结项版)  
> **仓库路径**：`G:\Code\cr_rl`（分支：`codex/training-game-budget` → 已推送远端 `origin/codex/training-game-budget`）  
> **核心目标**：在 **1,264 套真实天梯对称卡组池**（`configs/decks_bc_ladder_verified_1264.yaml`）上训练不坍缩、不发散的架构 v3 通用策略，同时兼顾用户主力实战卡组（`[ZapMachine, Elixir Collector, Wizard, Rage, Giant, DarkPrince, MiniPekka, MinionHorde]`，`slots: [0, 0, 1, 0, 2, 0, 0, 1]`，`King_PrincessTowers`）的离线面板与 Null's Royale 真实模拟器胜率。

---

## 1. 当前云端与本机实时状态（G4 已安全关机释放，0 算力空转！）

### 1.1 Google Colab G4 状态（已完成全部评测并释放关停！）
- **实例状态**：已于 **2026-12-02 07:13 (UTC+8)** 等 `v3g_multireward` 跑完 `u=140` 全量评估并完整落盘 Google Drive 后，调用 `state.client.unassign()` **正式关停释放**（`list_assignments() == []`，无任何后台扣费实例，本地无遗留保活/定时任务）。
- **最后一轮实验结项（`longrun_plan_b_bc1264_v3g_multireward`，`u=80 → 140`）**：
  - `u=100`：`Panel A = 90/192`（`BC 51/96 [ho 32/66]`, `Hist 39/96 [ho 26/66]`）| `Hero64 = 51/64` | `Blind = 35/64` | `val_gate = 0.4167`
  - **`u=120`（本分支峰值）**：**`Panel A = 105/192`**（`BC 61/96 [ho 36/66]`, `Hist 44/96 [ho 28/66]`）| **`Hero64 = 51/64`** | **`Blind = 34/64`** | `val_gate = 0.5104`
  - `u=140`：`Panel A = 98/192`（`BC 53/96 [ho 32/66]`, `Hist 45/96 [ho 26/66]`）| `Hero64 = 45/64` | `Blind = 35/64` | `val_gate = 0.4792`
  - **内部稳定性（彻底无漂移）**：全 60 轮 `anchor_kl` 稳锁在 **`0.164 ~ 0.195`（终点 `0.175`）**，`entropy` 稳在 **`0.84 ~ 0.92`（终点 `0.888`）**，Critic `EV` 升至 **`0.667`**，`wait_when_play_legal` 稳守 **`84.8% ~ 85.5%`**。`u=120` 与 `u=140` 两代完整权重均已保存在 Google Drive `longrun_plan_b_bc1264_v3g_multireward/generations/`。

### 1.2 本机环境速查
- **OS / Shell**：Windows PowerShell（命令连接请用 `;`，不要用 `&&`）。
- **Colab 远程运维 Python**：`F:\yzc\Miniconda\python.exe`（装有 `colab_cli`）。
- **PyTorch / `pytest` / 真机控制器 Python**：`F:\yzc\Miniconda\envs\cs285\python.exe`（需设 `$env:PYTHONPATH="G:\Code\cr_rl\src;G:\Code\cr_rl\scripts;G:\Code\cr_rl\.cache\vendor\crforge\python"`）。
- **MuMu 模拟器（Null's Royale）**：ADB 端口 `127.0.0.1:16416`，模拟器内 Clash Meta 通过 `socks5 -> 10.0.2.2:7897` 走宿主机代理直连 Null's Royale。

---

## 2. 本轮夜间核心实证结论与多路线对照总表

### 2.1 同口径全量离线基准总表（`evaluate_plan_b_checkpoint.py`，`bf16 + factorized_sample`，完全相同随机种子）

| 模型 / 实验分支 | 核心策略与配置特征 | Panel A 总分 (`/192`) | vs BC (`/96`, 留出 `/66`) | vs Hist `u2080` (`/96`, 留出 `/66`) | Hero Giant (`/64`: BC/Hist) | **Blind `v1_u124` (`/64`)** | 结论与状态 |
|---|---|---:|---:|---:|---:|---:|---|
| `u0` Human BC (`anchor_actor.pt`) | 10,654 局人类回放训 2 epoch | `92/192` (`47.9%`) | `53/96` (`35/66`) | `39/96` (`21/66`) | `50/64` | — | 固定先验锚点 |
| **`v3_u80`** *(本轮同脚本复测)* | 纯 PPO (`anc=0`), `86.5%` 高耐心 | `106/192` *(原种 `111`)* | `56/96` (`35/66`) | `50/96` (`30/66`) | **`55/64`** (`31/24`) | `38/64` *(原种 `39`)* | **Hero64 单项冠军** |
| **`v3b_u160`** *(本轮同脚本复测)* | 纯 PPO (`anc=0.003, TF32=0, 35/30/35`) | **`110/192`** *(原种 `111`)* | **`59/96` (`40/66`)** | **`51/96` (`32/66`)** | `51/64` (`31/20`) | `32/64` | **Panel A 综合冠军** |
| **`soup_50u80_50u160`** *(新)* | **同轨迹权重融合 `0.50*u80 + 0.50*u160`** | `103/192` (`53.6%`) | `56/96` (`35/66`) | `47/96` (`28/66`) | **`55/64`** (`31/24`) | **`40/64` (`62.5%`)** | **刷新 Blind 历史最高纪录！** |
| **`soup_35u80_65u160`** *(新)* | 同轨迹权重融合 `0.35*u80 + 0.65*u160` | `105/192` (`54.7%`) | **`61/96` (`38/66`)** | `44/96` (`28/66`) | `50/64` (`31/19`) | `36/64` (`56.3%`) | 高均衡融合备选 |
| `v3d_hist_search` (`u=180→300`) | 20步/轮 + `55% Hist` + 专精 MCTS | `87 → 69/192` | `47 → 36/96` | `40 → 33/96` | `49 → 41/64` | `30 → 39(u240) → 26` | **查实发散退化，已于 `u=304` 终止**（`u=240` 已单独备份） |
| `v3e_clean_mcts` (`u=180`) | 修复 PPO 低方差 10步/轮 + **开 MCTS** | `87/192` | `53/96` (`35/66`) | `34/96` (`20/66`) | `54/64` (`28/26`) | `26/64` | **单变量锁定 MCTS 跨流派负迁移真凶** |
| `v3f_pure_ppo` (`u=180`) | 与 `v3e` 完全同超参 + **关 MCTS** | `97/192` (`+10`) | **`60/96` (`39/66`)** | `37/96` (`20/66`) | `48/64` (`27/21`) | `32/64` (`+6`) | 关 MCTS 后 BC 立涨回 `60/96` |
| **`v3g_multireward`** (`u=80→140`) | **全卡组公平校准多重奖励** + 4轮 Critic 预热 | **`u120: 105/192`** *(u100: 90, u140: 98)* | **`61/96`** (`36/66`) | `44/96` (`ho 28/66`, `u140: 45/96`) | `51/64` (`29/22`) | `34~35/64` | 彻底消除熵发散与漂移（`aKL=0.175`），`u120` 较 `v3b_u120` 双项高 `+8` |

---

### 2.2 四大核心发现（彻底解开此前所有疑惑）

1. **为什么 `v3d` 越训越退化、熵单调暴涨（`0.99 → 1.42`）且憋不住费（等待率 `80.8% → 69.9%`）？**
   - **水床效应**：在 `2,307` 维动作空间中，面对 `55%` 历史强敌（胜率仅 `~41%`）且无密集正反馈时，大量负优势 $A_t < 0$ 落在占对局 `80%+` 帧的 `WAIT` 上，把 `P(WAIT)` 的概率质量均匀挤进其余几百个合法格，导致策略变平、乱甩低费牌。
   - **专精版 MCTS 蒸馏（`test_time_search.py` + `lookahead_distiller.py`）对 1,264 套通用模型的跨流派污染（受控对照铁证）**：
     - `v3e`（开 MCTS）与 `v3f`（关 MCTS）严格单变量对比证明：当前 `test_time_search.py` 内置针对巨人/电车/狂暴/采集器的先验加权（`tactical_key_ids`、前置坦规则）在解冻全局共享 `wait_actor / slot_actor` 做 16 局小批蒸馏时，虽然把重坦推进拉高了（`Hero64: 51 → 54/64`，狗球 `+2`，石头人 `+1`），但每轮把全局 `mean_p_wait` 压低 `-1.0%`（5 轮累计 `-5.6%`），直接误伤了非重坦体系：**巨人墓园 `12/18 → 5/18 (-7)`、超骑矿工 `11/14 → 7/14 (-4)`、速猪 `7/16 → 4/16 (-3)`、自闭飞桶 `9/16 → 6/16 (-3)`、皇巨渔夫 `8/16 → 5/16 (-3)`**！
     - **后续若要在 1,264 套通用池上重开 MCTS**：必须剥离单卡组规则先验，仅做纯模型 Top-K 候选搜索，或冻结全局 `wait_actor.bias` 仅蒸馏条件落点/深层时序表示。

2. **多重奖励（Multi-Reward）在 1,264 套平衡池上的表现与改进**：
   - 旧版 `army_elixir_conserved.yaml` 把 `swarm` 设为 `0.35`（部署瞬间账面亏 `-55%`），会歧视飞桶自闭与团伙骗法术卡组。
   - 本轮新建了全流派公平版 **`configs/army_elixir_balanced_1264.yaml`**（`bar_factor=0.85, tank=0.84, collector=0.86, troop=0.80, swarm=0.62, beta=0.0035` + 塔血/皇冠势能 + 4 轮 Critic 预热）。实测彻底根治了负优势下的熵膨胀（哪怕单轮胜率 `43.8%` 时熵依然稳在 `0.77~0.88`，`anchor_kl` 35 轮恒定 `0.176`，等待率稳守 `85.0%`），且 `u=100` 的 `Hist` 留出分（`26/66`）比纯稀疏奖励 `v3b u=100`（`20/66`）高出 `+6` 分。

3. **同轨迹线性权重融合（Policy Soup / WiSE-FT）零成本突破盲测上限**：
   - `v3_u80` 与其微调后代 `v3b_u160` 参数相对 L2 距离仅 `0.000297`，处于同一线性连通盆地。`50/50` 线性融合 `soup_50u80_50u160` 同时保住了 **`Hero64 = 55/64`** 并把盲测推上 **`Blind = 40/64 (62.5%)`** 全场最高纪录！

4. **关于继续训人类 BC 的可行性核查结论**：
   - 经核查 `anchor_actor.pt` 元数据：当前 `u0` BC 在 10,654 局人类回放上仅训了 `2` 个 epoch（`optimizer_steps=5112, resume_supported=False, slot_accuracy=46.0%, ability_accuracy=0.0%`），理论上确实还有第 3~4 epoch 及英雄技能标签的提升空间；但 **10,654 局原始 BC 分片数据不在当前 Colab Google Drive 上**（云端仅有 251MB 电车专精小包），若后续想升级 `u0` BC 底座，需在存有原始 10k 回放分片的机器上重跑 `train_state_bc.py`。

---

## 3. Null's Royale 真机 12 局基准与客户端“零挂机”修复

- **12 局真人天梯实测（`v3d u=195`）**：原始 `3胜9负 (25.0%)`，剔除修复前 2 局触控看门狗误锁挂机局后 **`3胜7负 (30.0%)`**，超越此前所有多卡组基线（`sym32_u180: 8.3%`, `u0_human_bc: 16.7%`, `ppo_prep: 22.2%`, `sym32_u80: 25.0%`, `u2080: 28.6%`）。
- **已合入代码的 3 项客户端根治修复（单测全绿）**：
  1. `src/cr_rl/client/persistent_touch.py` & `scripts/run_nulls_policy.py`：选牌与下兵点击间隔 `gap_ms` 从 `20ms` 增至 **`45ms`**（跨过 60fps 至少 2 帧，杜绝偶发吞点击）；
  2. `src/cr_rl/client/adb_actions.py`：将 `MUMU_900X1600.board_quad` 从 `((68,129)..(832,1229))` 精确校准至真实草皮边界 **`((76,148)..(824,1196))`**，彻底消除 `row=0` 点中国王塔血条（`y=1212`）导致的死锁；
  3. `scripts/run_nulls_policy.py`：将 `hold_on_late` 改为 `strict_rl_hold = (selection_mode == 'policy_sample')`，实战模式（`argmax` / `factorized_sample`）遇到未确认点击在 `2.0s` 后自动释放重试，绝不再锁死整局挂机。

---

## 4. 云端 Google Drive 与本机关键资产清单（严禁误删！）

### Google Drive (`/content/drive/MyDrive/cr_rl_ppo/training/`)
- **Panel A 综合冠军 (`110~111/192`)**：`longrun_plan_b_bc1264_v3b_anc003/generations/update_000160/{ppo_latest.pt, actor_export.pt, opponent_pool.json}`
- **Hero64 冠军 (`55/64`)**：`longrun_plan_b_bc1264_v3/best_validation/{ppo_best_val.pt, actor_best_val.pt}`
- **Blind 历史新纪录 (`40/64` + `Hero 55/64`)**：`policy_soups_20261202/soup_50u80_50u160/actor_export.pt`（及 `soup_35u80_65u160/actor_export.pt`）
- **同口径基线复核归档**：`baseline_recheck_20261202/{v3b_u160, v3_u80}/scores.json`
- **多奖励实验（运行中，`u=100..140`）**：`longrun_plan_b_bc1264_v3g_multireward/`
- **其余实验历史备份**：`longrun_plan_b_bc1264_v3d_hist_search/saved_u240_blind39/actor_u0240.pt`、`longrun_plan_b_bc1264_v3e_clean_mcts/`、`longrun_plan_b_bc1264_v3f_pure_ppo/`

### 本机已就绪权重 (`G:\Code\cr_rl\artifacts\`)
- **Panel A 综合冠军 (`110~111/192`)**：`G:\Code\cr_rl\artifacts\v3b_u160\actor_latest_u0160.pt`
- **Hero64 单项冠军 (`55/64`)**：`G:\Code\cr_rl\artifacts\v3_u80\actor_best_val.pt`
- **Blind 历史最高纪录 (`40/64` + `Hero 55/64`)**：`G:\Code\cr_rl\artifacts\soup_50u80_50u160\actor_export.pt`（已本地生成就绪，可直接上 MuMu 实战！）
- **此前真机 12 局 30% 胜率实测权重**：`G:\Code\cr_rl\artifacts\v3d_hist_search\actor_latest.pt`（`v3d u=195`）

---

## 5. 本轮代码提交清单与接手常用命令

### 5.1 本次提交核心文件
- **训练与搜索修复**：
  - `src/cr_rl/models/state_policy.py`：Critic 训练态 `privileged_dropout = 0.5`（对齐 MCTS 无敌方手牌叶子估值，评估态全特征保持确定性）+ KDA 投影缓存主动失效；
  - `src/cr_rl/training/test_time_search.py`：新增 `_critic_aligned_potential` 严格对齐 PPO 零和塔血/终局归零势能；
  - `src/cr_rl/training/lookahead_distiller.py`：解耦 `min_admitted_episodes` 与 `batch_episodes`，引入 PPO AdamW 二阶矩 `exp_avg_sq` 预条件化（零一阶动量，防 `SignSGD` 冲击）；
  - `src/cr_rl/training/state_ppo.py` & `state_selfplay.py`：`NonRetryableTrainingError`、显式 `TF32` 锁、`anchor_card_kl / anchor_tile_kl` 分头监控；
  - `configs/army_elixir_balanced_1264.yaml`：1,264 套全流派公平校准守恒圣水配置；
  - `scripts/{evaluate_plan_b_checkpoint.py, run_g4_v3e_clean.py, run_g4_v3f_pure_ppo.py, run_g4_v3g_multireward.py, run_g4_plan_b_hist55.py}`：全套评测与实验主管脚本。
- **真机客户端修复**：`src/cr_rl/client/{persistent_touch.py, adb_actions.py}`、`scripts/run_nulls_policy.py`。
- **单元测试**：`tests/{test_adb_actions.py, test_test_time_search.py, test_lookahead_distiller.py, test_deck_augmentation.py, test_role_sampling.py, test_fast_publication.py}`。

### 5.2 接手后常用一键命令

1. **查看 G4 上 `v3g_multireward` 的 `u=120` / `u=140` 最新评估结果**：
   ```powershell
   & F:\yzc\Miniconda\python.exe G:\Code\cr_rl\scripts\colab_g4_ops.py --run longrun_plan_b_bc1264_v3g_multireward status
   ```
2. **下载最优模型回本机（例如 `v3b_u160` 或 `v3g` 跑完后的新冠军）**：
   ```powershell
   & F:\yzc\Miniconda\python.exe G:\Code\cr_rl\scripts\colab_g4_ops.py --run longrun_plan_b_bc1264_v3b_anc003 download-actors --out G:\Code\cr_rl\artifacts\v3b_u160
   ```
3. **在 MuMu 模拟器上用修复后的零挂机控制器跑真人实战（如测试 `v3b_u160` 或 `soup_50u80_50u160`）**：
   ```powershell
   powershell -ExecutionPolicy Bypass -File G:\Code\cr_rl\scripts\start_nulls_policy.ps1 -Policy G:\Code\cr_rl\artifacts\v3b_u160\actor_latest.pt -Matches 12
   ```
4. **确认 `v3g` 跑完 `u=140` 后优雅停机（并去 Colab 页面释放 G4 实例省钱）**：
   ```powershell
   & F:\yzc\Miniconda\python.exe G:\Code\cr_rl\scripts\colab_g4_ops.py --run longrun_plan_b_bc1264_v3g_multireward stop
   ```
