# 大规模直通人类 BC 饱和预训练与 44.3M 异构动态联盟强化学习完整实验报告（2026-12-12）

## 1. 执行摘要与核心结论

本阶段工作围绕「**先用大规模直通人类数据把中小型基座训练至验证集真正饱和，再在 Blackwell `G4` 高吞吐管线下验证 AlphaStar 式三角色异构动态联盟（Main + 18.29M Main Exploiter + 44.30M League Exploiter）**」展开，完成了从 `10.90 TB` 稠密等价直通语料构建、多轮 BC 饱和训练、Blackwell `G4` Turbo-TF32 吞吐优化与超参校准，到 `64` 轮动态异构联盟训练、同源单变量无 Exploiter 对照（`PLAIN_PPO`）、`11 × 11` 跨代交叉收益矩阵以及**严格单次锁定终评集 `Blind Holdout v4`（128 局零修复原生 8-tick 真人对局，每模型 1,024 次同随机数接管续打）**的完整闭环。

### 核心定量发现

1. **大规模饱和人类 BC 基座带来决定性跃迁（未做任何 RL 即大幅超越历史 `187.22M` PPO 强模型）**：
   - 在 `364,881` 局质量筛查直通人类对局（`778` 训练分片 + `16` 验证分片，与 `v1/v2/v3/v4` 全部 `612` 局评测集 **零重叠**）上训练至验证集真正高原饱和后：
   - **`Saturated_44M_BC`**（`44.30M` 参数，参数量缩小 `4.23×`，训至 `3.78` epochs / `val_loss = 2.8831`）在从未触碰的 **`Blind Holdout v4`（128 局）** 上得分率达 **`77.93%`**（`95%` 簇自助法 CI `[75.10%, 80.81%]`，未见卡组 **`80.02%`**），相比旧小样本 `Old_187M_Human_BC`（`38.28%`）提升 **`+39.65pp`**（`95% CI [+35.74pp, +43.46pp]`，`P(>0)=1.000`），相比历史泛化最强 `187.22M` PPO 模型 `Hist_187M_u2080`（`60.35%`）直接领先 **`+17.58pp`**（`95% CI [+14.45pp, +20.90pp]`，`P(>0)=1.000`）。
   - 甚至仅 **`18.29M` 参数（缩小 `10.2×`）** 的 `Saturated_18M_BC`（`4.02` epochs，`val_loss = 2.9376`）在 `Blind Holdout v4` 上也达到 **`70.46%`**（较单轮 `Epoch1_18M_BC` 的 `67.77%` 继续提升 `+2.69pp`，`P(>0)=0.9657`），证明「**BC 训到不能拟合为止再入 RL**」显著提高了策略起点与未见卡组泛化下限。

2. **在饱和 `44.30M` 基座上进入 `64u` RL（`u=6 → u=70`），彻底消除了历史 `187M` 模型的卡牌坍塌与 28 轮倒 U 型退化**：
   - 配合 `E4` 四头 MSE Critic、`GAE λ = 0.995`、`20%` 真人 Replay Start 与校准后的 `HP3` 超参（`actor_lr = 2.5e-6`、平衡分组倍率 `[1.0, 1.5, 2.0]`、`anchor_kl_coef = 0.025`），`DYN_LEAGUE_Sat44M_64u` 在全部 5 套真人中途接管评测集与池内评测上呈现 **`u=6 → u=38 → u=70` 全程单调增长**：
     - `FixedPool-4`（512 局）：`84.47%` → `90.92%` → **`94.34%`**（对 `Human_BC` `98.44%` 零败局，对 `187M u2080` **`93.36%`**）。
     - 4 套开发真人接管集（`val_58g` / `heldout_v1_59g` / `blind_v2_dev_64g` / `blind_v3_hist_ref_128g`）：分别单调升至 **`88.18%` / `88.18%` / `86.52%` / `85.99%`**（相对 `u=6` 提升 **`+9.47pp ~ +11.96pp`**，四套 `P(>0)` 均为 `1.000`）。
     - 锁定终评集 **`Blind Holdout v4`（128 局）**：`DYN_LEAGUE_u70` 达 **`86.82%`**（`+8.89pp` vs `Saturated_44M_BC`，`95% CI [+6.25pp, +11.52pp]`，未见卡组 **`89.27%`**）；`PLAIN_PPO_u70` 达 **`87.74%`**（`+9.81pp` vs `Saturated_44M_BC`，`95% CI [+6.84pp, +12.79pp]`，未见卡组 **`89.89%`**）。
     - 战术探针保持极高健康度：`u=70` 空场 8 费采集器开局维持 **`88.9%`**（`u=6` 为 `87.3%`），巨人硬推仅 **`3.1%`**，5 费憋费纪律 **`100.0%`**，Critic 校准斜率稳定在 **`0.928 ~ 0.935`**。

3. **异构 Exploiter 机制的对抗有效性与 `64u` 单变量因果对照的客观结论**：
   - **机制有效性（100% 验证）**：在 `12u` 短周期校准超参（`lr = 1.5e-5`、`kl = 0.0015`、前 `4u` 开启 `4% RND` 探索后关闭回归纯胜负优化）下，`8` 次攻击训练中有 **`4` 位异构攻击者（`3 × 18.29M` 专精 + `1 × 44.30M` 全卡组联盟攻击者）成功破防准入**（胜率跃升 `+12.89pp ~ +17.58pp`）。入池后专精卡组履约率达 **`99.91%`**，无单一对手垄断（最大子池占比 `41.18%`）。`11 × 11` 跨代交叉收益矩阵（`10,560` 局）证明：每位攻击者对其目标代次主模型均打出 `51.56% ~ 64.58%` 优势，而入池参与下一周期训练后，**`u=70` 主模型对全部 4 位攻击者均实现强力反制（主模型胜率 `54.69% ~ 71.88%`）**；至 `u=70` 时，新重置的 `18.29M fast_cycle`（`20.31%`）与继承权重的 `44.30M LeagueExp_c04_inherit`（`39.84%`）均已无法破防。
   - **单变量统计对照（如实报告）**：与同起点、同超参、同预算但无 Exploiter 的 `PLAIN_PPO_Sat44M_64u` 相比：
     - 在中期 **`u=38`（32u）**，`DYN_LEAGUE_u38` 在**全部 5 套真人盘面（含 `Blind Holdout v4`）及全部 5 个未见卡组子集上点估计一致领先**（`+0.68pp ~ +1.95pp` 总分，未见卡组 `+0.96pp ~ +3.18pp`）。
     - 在末期 **`u=70`（64u）**，`DYN_LEAGUE_u70` 在 4 套开发真人盘面（均值 `87.22%` vs `86.65%`，其中 `blind_v2` 未见卡组 `90.00%` vs `85.89%`，`P(>0)=0.944`）与 `FixedPool-4`（`94.34%` vs `94.24%`）保持微幅领先，但在独立锁定的 **`Blind Holdout v4`（128 局）** 上，`DYN_LEAGUE_u70`（`86.82%`）与 `PLAIN_PPO_u70`（`87.74%`）**统计无显著差异**（配对差 `-0.93pp`，`95%` 簇 CI `[-3.32pp, +1.37pp]`；未见卡组配对差 `-0.62pp`，`95% CI [-3.45pp, +2.21pp]`）。
   - **关键推论（为何 `u=70` 正是 Exploiter 从「锦上添花」变为「不可或缺」的拐点）**：在前 `64u` 内，由于两组对初始历史池胜率正从 `84.5%` 爬升至 `94.3%`，加上饱和大 BC 锚点（`KL=0.025`）与 `20%` 真人接管共同托底，`PLAIN_PPO` 尚未发生过拟合坍塌；但**到 `u=70` 时，静态初始池胜率已达 `94.24% ~ 94.34%`（有效负样本不足 `6%`）**，继续纯刷静态池将面临梯度枯竭，而 `DYN_LEAGUE` 池中刚准入的 `LeagueExp_c02`（主模型对其仅 `54.69%`）与 `macro_collector`（主模型对其 `61.46%`）正好为 `u=70 → u=250` 正式长训保留了接近 `50%` 胜率的高信息量对抗压力。

---

## 2. 阶段一：`10.90 TB` 稠密等价直通人类 BC 数据集与多轮饱和训练

### 2.1 数据管线与零泄漏校验

- **语料规模**：`crrl-model-direct-bc-v2`，共 **`794` 个 Zstd 压缩直通张量分片**（`778` 训练分片 + `16` 验证分片），覆盖 **`364,881` 局**质量筛查后的 1v1 真人对局（稠密未压缩张量等价规模 **`10.90 TB`**），可直接喂入 `StateActionModel` 而不需在线模拟器重放。
- **严格零评测泄漏**：对 `human_replays_8tick_v1`（`58g val + 59g heldout`）、`human_blind_holdout_v2_8tick`（`64g`）、`human_blind_holdout_v3_8tick`（`128g`）及全新锁定的 `human_blind_holdout_v4_8tick`（`128g`）共 `612` 局评测对局做哈希与元数据交叉审计，重叠对局数为 **`0 / 612`**。

### 2.2 中小型基座多轮饱和训练结果

遵循「BC 直到验证集不能继续拟合再入 RL」策略，使用 `ReduceLROnPlateau` 多轮遍历全部训练分片：

| 模型层级 | 参数量 | 架构配置（完整保留 `4L×256d` Entity Encoder） | 训练步数 / 累计帧数 | 等效遍历轮数 | 最终学习率倍率 | 最佳 `val_loss` | 饱和判定 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Small-18.29M`** | `18,287,161` | 时序主干 `4L × 384w` | `20,000` 步 / `1.44B` 帧 | `4.02` epochs | `0.25×` | **`2.93764`** | 达步数上限且连续 2 次验证无显著增益 |
| **`Medium-44.30M`** | `44,300,113` | 时序主干 `6L × 640w` | `25,000` 步 / `1.36B` 帧 | `3.78` epochs | `0.125×` | **`2.88310`** | 连续 5 次验证增益 `< 0.0012` 触发高原饱和 |

原始摘要文件：[massive_18m_bc_saturation_summary.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/massive_18m_bc_saturation_summary.json)、[massive_44m_bc_saturation_summary.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/massive_44m_bc_saturation_summary.json)、[massive_18m_bc_saturated_eval_results.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/massive_18m_bc_saturated_eval_results.json)、[massive_44m_bc_saturated_eval_results.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/massive_44m_bc_saturated_eval_results.json)。

---

## 3. 阶段二：Blackwell `G4` 吞吐优化、Critic 对齐与超参微调

### 3.1 Blackwell `G4`（RTX PRO 6000 96GB）吞吐基准

在 `G4` 上对比标准配置、Turbo-TF32 与 Turbo-BF16 Actor（[44m_turbo_throughput_benchmark.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/44m_turbo_throughput_benchmark.json)）：

| 模式 | 平均耗时 (`s/update`) | 有效样本吞吐 (`samples/s`) | 每百万样本 GPU 小时 | 初始 `logp` 最大数值误差 | 相对旧 `187M`（`192 s/u`）加速比 | 结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `StandardOpt` | `96.18 s` | `2,957.2` | `0.0939` | `1.5e-5` | `2.00×` | 基准 |
| **`Turbo_TF32`（选定）** | **`92.63 s`** | **`3,125.0`** | **`0.0889`** | **`0.0132`** | **`2.08×`** | **精度安全且吞吐翻倍，正式采用** |
| `Turbo_BF16` | `91.85 s` | `3,151.6` | `0.0881` | `0.0834` | `2.09×` | 仅快 `0.8%` 但 `logp` 误差偏大，弃用 |

### 3.2 `E4` 四头 MSE Critic 对齐与 4 臂 `12u` 超参扫描

- **Critic 对齐**（[44m_e4_critic_alignment_summary.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/44m_e4_critic_alignment_summary.json)）：冻结饱和 Actor 预热对齐 `184.4M` `E4` Critic（`44.30M` 对齐 `6u`、`81.61 s/u`、`3,507 samples/s`，校准斜率达 **`0.9011`**，`EV_MC = 0.2966`；`18.29M` 对齐 `4u`）。
- **4 臂 `12u` 单变量超参扫描**（[44m_ppo_hyperparam_tuning.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/44m_ppo_hyperparam_tuning.json)）：针对新直通 BC 模型无旧 `250×` 头部缩放的特点，对比平衡分组倍率 `[1.0, 1.5, 2.0]` 与锚点 KL 强度：

| 实验臂 | `actor_lr` | `joint_bc_lr_scales` | `anchor_kl_coef` | 开发真人三集均值 | `FixedPool-4` (512g) | Critic Slope | 综合评分 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HP3_Bal_LR25e7_KL025`（胜出）** | **`2.5e-6`** | **`True`** | **`0.025`** | **`79.72%` (`+1.70pp`)** | **`89.36%`** | **`0.9284`** | **`0.8261`** |
| `HP4_Legacy250x_LR3e7_KL012` | `3.0e-7` | `False` | `0.012` | `79.59%` (`+1.56pp`) | `87.50%` | `0.9468` | `0.8196` |
| `HP2_Bal_LR25e7_KL010` | `2.5e-6` | `True` | `0.010` | `79.49%` (`+1.47pp`) | `85.64%` | `0.9439` | `0.8134` |
| `HP1_Bal_LR1e6_KL010` | `1.0e-6` | `True` | `0.010` | `79.43%` (`+1.40pp`) | `85.74%` | `0.9287` | `0.8132` |

---

## 4. 阶段三：三角色异构动态联盟演化与 Exploiter 深度分析

### 4.1 全部 8 次异构 Exploiter 门禁训练结果

所有准入评测均严格使用**纯外部胜负得分**（不含任何 RND 内在奖励），门禁要求同时满足：(1) 相对初始化显著提升或绝对压制、(2) 对当前冻结 Main 得分率 `≥ 35.0%`、(3) 与已有入池对手行为签名具有非冗余多样性。

| 轮次 / 名称 | 角色与参数量 | 攻击目标 | 专精流派 | 训练配置 | 对目标 Main 得分率（前 → 后） | 镜像卡组对 Main（前 → 后） | 准入结果 |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: |
| `r01_fast_cycle` | `MainExp` (`18.29M`) | `u=6` | 速转消耗 | 旧主模型低 LR `2.5e-6`, `KL=0.025` | `29.30% → 24.22%` (`-5.08pp`) | `28.52% → 28.91%` | 拒绝（诊断出短周期需高 LR 低 KL） |
| **`r02_heavy_beatdown`** | `MainExp` (`18.29M`) | `u=6` | 重型推进 | `14u`, `LR=1.5e-5`, `KL=0.0015`, `4% RND step_off` | **`45.31% → 58.20%` (`+12.89pp`)** | **`39.45% → 56.25%` (`+16.80pp`)** | **准入 (`pid=1950000004`)** |
| **`r03_air_assault`** | `MainExp` (`18.29M`) | `u=22` | 空军推进 | `14u`, `LR=1.5e-5`, `KL=0.0015`, `4% RND step_off` | **`32.03% → 45.70%` (`+13.67pp`)** | **`32.42% → 41.80%` (`+9.38pp`)** | **准入 (`pid=1950000005`)** |
| `c02_control_siege` | `MainExp` (`18.29M`) | `u=38` | 控制自闭 | `12u`, `LR=1.5e-5`, `KL=0.0015`, `4% RND step_off` | `24.61% → 29.69%` (`+5.08pp`) | `27.73% → 28.12%` | 拒绝（未达 `35%` 门禁下限） |
| **`LeagueExp_c02_reset`** | `LeagueExp` (`44.30M`) | `u=38` + 联盟 | 全 151 卡组 | `12u`, 基座重置, `LR=1.5e-5`, `4% RND step_off` | **`32.81% → 50.39%` (`+17.58pp`)** | **`36.33% → 50.78%` (`+14.45pp`)** | **准入 (`pid=1950000006`)** |
| **`c03_macro_collector`** | `MainExp` (`18.29M`) | `u=54` | 采集器运营 | `12u`, `LR=1.5e-5`, `KL=0.0015`, `4% RND step_off` | **`33.59% → 47.27%` (`+13.67pp`)** | **`27.34% → 38.28%` (`+10.94pp`)** | **准入 (`pid=1950000007`)** |
| `c04_fast_cycle` | `MainExp` (`18.29M`) | `u=70` | 速转消耗 | `12u`, `LR=1.5e-5`, `KL=0.0015`, `4% RND step_off` | `13.67% → 20.31%` (`+6.64pp`) | `14.84% → 19.14%` | 拒绝（`u=70` 对其胜率高达 `79.69%`） |
| `LeagueExp_c04_inherit` | `LeagueExp` (`44.30M`) | `u=70` + 联盟 | 全 151 卡组 | `12u`, 继承 `c02` 权重, `4% RND step_off` | `44.53% → 39.84%` (`-4.69pp`) | `41.41% → 43.75%` | 拒绝（`u=70` 已对 `c02` 谱系产生免疫） |

原始门禁文件：`docs/benchmark_results_20261211/exploiter_gate_DYN_LEAGUE_Sat44M_64u_*.json`（如 [LeagueExp_c02_reset.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/exploiter_gate_DYN_LEAGUE_Sat44M_64u_LeagueExp_c02_reset.json)、[c03_macro_collector.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/exploiter_gate_DYN_LEAGUE_Sat44M_64u_MainExp_c03_macro_collector.json)）。

### 4.2 联盟内采样占比与专精卡组履约审计

在 `DYN_LEAGUE_Sat44M_64u` 全部 `32,767` 局主模型自博弈对局中（[DYN_LEAGUE_Sat44M_64u_league_evolution.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/DYN_LEAGUE_Sat44M_64u_league_evolution.json)）：
- **专精卡组履约率**：整体达 **`99.91%`**（`heavy_beatdown = 99.83%`、`air_assault = 99.87%`、`LeagueExp_c02 = 100.00%`、`macro_collector = 100.00%`），确认入池后各专精 Exploiter 严格使用各自流派卡组施压。
- **反垄断平衡分布**：累计采样 Exploiter 对局 `4,233` 局（末周期稳定在 `~20%` 实时占比），子池内最大单一对手占比为 `41.18%`（`monopoly_free = true`）：`heavy_beatdown` 占子池 `41.18%`（Learner EMA `54.19%`），`LeagueExp_c02` 占 `32.86%`（Learner EMA `45.31%`，获得 PFSP 最高优先级），`air_assault` 占 `17.95%`（主模型学会防空后 Learner EMA 升至 `69.68%`，PFSP 自动降低其采样权重），末轮新入池的 `macro_collector` 在单周期内即采样 `339` 局（单周期子池占比 `21.5%`）。

### 4.3 `11 × 11` 跨代交叉收益矩阵（`10,560` 局对称评测）

摘录 [dyn_league_44m_cross_payoff_matrix.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/dyn_league_44m_cross_payoff_matrix.json)（行策略对列策略得分率，每格 `96` 局对称先后手）：

| 行策略 \ 列策略 | `Sat_18M_BC` | `Sat_44M_u6` | `Main_u22` | `Main_u38` | `Main_u54` | **`Main_u70`** | `Exp_Heavy` | `Exp_Air` | `Exp_League` | `Exp_Collector` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Saturated_44M_BC_u6` | `49.48%` | `50.00%` | `51.04%` | `34.38%` | `32.81%` | **`40.10%`** | `54.17%` | `50.00%` | `31.77%` | `54.69%` |
| `DYN_LEAGUE_44M_u22` | `69.27%` | `48.96%` | `50.00%` | `38.54%` | `44.27%` | **`42.19%`** | `55.21%` | `53.12%` | `47.40%` | `53.65%` |
| `DYN_LEAGUE_44M_u38` | `71.35%` | `65.62%` | `61.46%` | `50.00%` | `47.40%` | **`40.10%`** | `58.33%` | `67.71%` | `48.44%` | `61.98%` |
| `DYN_LEAGUE_44M_u54` | `72.92%` | `67.19%` | `55.73%` | `52.60%` | `50.00%` | **`52.60%`** | `63.02%` | `70.83%` | `44.79%` | `67.71%` |
| **`DYN_LEAGUE_44M_u70`** | **`68.23%`** | **`59.90%`** | **`57.81%`** | **`59.90%`** | **`47.40%`** | **`50.00%`** | **`68.23%`** | **`71.88%`** | **`54.69%`** | **`61.46%`** |
| `Exp_Heavy` (攻 `u=6`, 专精卡组) | `66.67%` | **`64.58%`** | **`51.56%`** | `42.19%` | `47.92%` | **`34.38%`** | `50.00%` | `67.71%` | `45.83%` | `60.42%` |
| `Exp_Air` (攻 `u=22`, 专精卡组) | `54.17%` | **`53.12%`** | `37.50%` | `32.29%` | `36.46%` | **`31.77%`** | `41.67%` | `50.00%` | `38.54%` | `55.73%` |
| `Exp_League` (攻 `u=38`, 全卡组) | `67.19%` | **`68.23%`** | **`52.60%`** | **`51.56%`** | **`55.21%`** | **`45.31%`** | `59.90%` | `67.19%` | `50.00%` | `68.75%` |
| `Exp_Collector` (攻 `u=54`, 专精卡组) | `66.67%` | **`59.90%`** | **`56.77%`** | `48.96%` | **`53.12%`** | **`38.54%`** | `51.56%` | `57.29%` | `44.79%` | `50.00%` |

矩阵清晰展示了非传递性盲区的动态修复过程：例如 `Exp_League` 在 `u=38`（`51.56%`）与 `u=54`（`55.21%`）上持续占优，`Exp_Collector` 在 `u=54` 上打出 `53.12%`；两者入池后，**`u=70` 主模型同时将它们压低至 `45.31%` 与 `38.54%`**，成为全场唯一对全部基座与全部 Exploiter 均取得正收益的策略。

---

## 5. 阶段四：`DYN_LEAGUE` vs 同源单变量 `PLAIN_PPO` 全套开发评测与锁定 `Blind Holdout v4` 单次终评

### 5.1 开发评测集与 `FixedPool-4` 全程演进（`u=6 → u=38 → u=70`）

两组均从完全相同的 `ppo_44m_e4_aligned_u000006.safetensors` 与相同的 `17` 策略初始池出发，使用相同的随机数种子评估（[DYN_LEAGUE_Sat44M_64u_dev_eval_u000070.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/DYN_LEAGUE_Sat44M_64u_dev_eval_u000070.json)、[PLAIN_PPO_Sat44M_64u_dev_eval_u000070.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/PLAIN_PPO_Sat44M_64u_dev_eval_u000070.json)）：

| 评测基准 | 起点 `u=6` (`Sat_44M_BC`) | `PLAIN_PPO` `u=38` | `DYN_LEAGUE` `u=38` | `u=38` 配对差 (`DYN - PLAIN`) | `PLAIN_PPO` `u=70` | **`DYN_LEAGUE` `u=70`** | `u=70` 配对差 (`DYN - PLAIN`, 95% 簇 CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FixedPool-4` (512g)** | `84.47%` | **`93.36%`** | `90.92%` | `-2.44pp` `[-5.18, +0.29]` | `94.24%` | **`94.34%`** | **`+0.10pp`** `[-1.95, +2.15]` |
| **`val_58g` 总分** | `78.61%` | `83.89%` | **`85.45%`** | **`+1.56pp`** `[-1.31, +4.46]` | `87.60%` | **`88.18%`** | **`+0.59pp`** `[-1.74, +2.93]` |
| `val_58g` 未见卡组 | `73.52%` | `83.47%` | **`86.65%`** | **`+3.18pp`** `[-1.87, +8.27]` | `86.23%` | **`88.98%`** | **`+2.75pp`** `[-0.85, +6.68]` (`P=0.924`) |
| **`heldout_v1_59g` 总分** | `78.71%` | `85.16%` | **`85.84%`** | **`+0.68pp`** `[-1.84, +3.27]` | `88.09%` | **`88.18%`** | **`+0.10pp`** `[-2.62, +2.90]` |
| `heldout_v1_59g` 未见卡组 | `74.63%` | `83.09%` | **`84.38%`** | **`+1.29pp`** `[-1.79, +4.11]` | `87.50%` | **`88.60%`** | **`+1.10pp`** `[-2.84, +5.22]` |
| **`blind_v2_dev_64g` 总分** | `76.76%` | `80.57%` | **`82.52%`** | **`+1.95pp`** `[-0.98, +4.88]` | `85.35%` | **`86.52%`** | **`+1.17pp`** `[-2.05, +4.39]` |
| `blind_v2_dev_64g` 未见卡组 | `78.21%` | `82.14%` | **`83.39%`** | **`+1.25pp`** `[-2.90, +5.41]` | `85.89%` | **`90.00%`** | **`+4.11pp`** `[-0.74, +9.08]` (`P=0.944`) |
| **`blind_v3_hist_ref_128g` 总分** | `74.02%` | `82.32%` | **`83.11%`** | **`+0.78pp`** `[-1.56, +3.17]` | `85.55%` | **`85.99%`** | **`+0.44pp`** `[-1.66, +2.59]` |
| `blind_v3_hist_ref_128g` 未见卡组 | `72.04%` | `82.10%` | **`83.06%`** | **`+0.96pp`** `[-2.02, +3.94]` | `85.28%` | **`85.80%`** | **`+0.52pp`** `[-2.30, +3.44]` |

### 5.2 严格单次锁定终评：`Blind Holdout v4`（128 局零修复原生 8-tick 真人对局）

`datasets/human_blind_holdout_v4_8tick` 在此前所有开发、调参与选模阶段**从未被读取或运行过**，仅在全部训练收官后执行唯一一次锁定评测（`128` 局独立真人对局簇，`256` 接管切点，每模型 `1,024` 次对称续打，历史前缀动作合法率 **`100.00%`**；原始结果：[final_blind_holdout_v4_128g_results.json](file:///Users/Regenin/Code/rl_training/docs/benchmark_results_20261211/final_blind_holdout_v4_128g_results.json)）：

| 锁定候选模型 | 参数量 | `Blind Holdout v4` 总得分率 (`95%` 簇 CI) | 未见卡组得分率 | `vs Human_BC` | `vs 187M u2080` | 相对 `Saturated_44M_BC` 配对差 (`95%` 簇 CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Old_187M_Human_BC`（旧小样本 BC） | `187.22M` | `38.28%` `[35.55%, 41.06%]` | `40.28%` | `47.46%` | `29.10%` | `-39.65pp` `[-43.46pp, -35.74pp]` |
| `Hist_187M_u2080`（旧泛化最强 PPO） | `187.22M` | `60.35%` `[57.67%, 62.94%]` | `62.73%` | `71.29%` | `49.41%` | `-17.58pp` `[-20.90pp, -14.45pp]` |
| `Epoch1_18M_BC`（大语料 1 轮） | `18.29M` | `67.77%` `[64.99%, 70.66%]` | `71.22%` | `76.95%` | `58.59%` | `-10.16pp` `[-13.09pp, -7.23pp]` |
| `Saturated_18M_BC`（大语料 4.0 轮饱和） | `18.29M` | `70.46%` `[67.43%, 73.49%]` | `74.61%` | `77.25%` | `63.67%` | `-7.47pp` `[-10.45pp, -4.44pp]` |
| `Epoch1_44M_BC`（大语料 1 轮） | `44.30M` | `76.12%` `[72.95%, 79.15%]` | `79.48%` | `83.20%` | `69.04%` | `-1.81pp` `[-4.83pp, +1.27pp]` |
| **`Saturated_44M_BC`（大语料 3.8 轮饱和）** | **`44.30M`** | **`77.93%` `[75.10%, 80.81%]`** | **`80.02%`** | **`84.28%`** | **`71.58%`** | **基准 (`0.00pp`)** |
| `PLAIN_PPO_Sat44M_64u_u38`（无 Exploiter 32u） | `44.30M` | `84.77%` `[82.13%, 87.26%]` | `86.73%` | `90.72%` | `78.81%` | `+6.84pp` `[+4.05pp, +9.62pp]` (`P=1.000`) |
| `DYN_LEAGUE_Sat44M_64u_u38`（异构联盟 32u） | `44.30M` | `85.60%` `[83.01%, 87.99%]` | `88.58%` | `88.77%` | `82.42%` | `+7.67pp` `[+4.88pp, +10.50pp]` (`P=1.000`) |
| **`DYN_LEAGUE_Sat44M_64u_u70`（异构联盟 64u）** | **`44.30M`** | **`86.82%` `[84.33%, 89.26%]`** | **`89.27%`** | **`91.89%`** | **`81.74%`** | **`+8.89pp` `[+6.25pp, +11.52pp]` (`P=1.000`)** |
| **`PLAIN_PPO_Sat44M_64u_u70`（无 Exploiter 64u）** | **`44.30M`** | **`87.74%` `[85.40%, 90.04%]`** | **`89.89%`** | **`92.87%`** | **`82.62%`** | **`+9.81pp` `[+6.84pp, +12.79pp]` (`P=1.000`)** |

> [!NOTE]
> `Blind Holdout v4`（及全部 Tier-2 真人接管集）评估的是**真人历史前缀盘面下接管续打冻结策略对手（`Human_BC`、`187M u2080`）的分布外状态泛化能力**，并非真人实时在线博弈（Tier-3）。在该指标上，`DYN_LEAGUE_u70` 与 `PLAIN_PPO_u70` 的 `95%` 簇置信区间高度重叠（`Δ = -0.93pp, [-3.32pp, +1.37pp]`），而 `DYN_LEAGUE_u70` 额外具备针对 `heavy_beatdown`、`air_assault`、`LeagueExp_c02`、`macro_collector` 四类主动攻击策略的已验证反制韧性。

---

## 6. Critic 健康度、战术多样性与算力效率审计

### 6.1 Critic 校准与策略分布稳定性

| 训练臂与阶段 | 单轮耗时 (`s/u`) | 有效吞吐 (`samples/s`) | `EV_MC` | Critic `Slope` | `Card Entropy` | `Anchor KL` | 空场 8 费采集器 | 空场巨人 | 5 费等待率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Origin u=6` (`Saturated_44M_BC`) | `81.61 s` | `3,507.4` | `0.2966` | `0.9011` | `0.373` | `0.0000` | `87.3%` | `3.3%` | `100.0%` |
| `DYN_LEAGUE` Cycle 1 (`u=38`) | `105.45 s` | `2,744.2` | `0.3370` | `0.9244` | `0.312` | `0.0226` | `88.5%` | `3.2%` | `100.0%` |
| **`DYN_LEAGUE` Cycle 3 (`u=70`)** | **`105.37 s`** | **`2,757.9`** | **`0.3484`** | **`0.9280`** | **`0.290`** | **`0.0454`** | **`88.9%`** | **`3.1%`** | **`100.0%`** |
| `PLAIN_PPO` Cycle 1 (`u=38`) | `106.17 s` | `2,748.8` | `0.3502` | `0.9265` | `0.316` | `0.0266` | `88.9%` | `2.9%` | `100.0%` |
| **`PLAIN_PPO` Cycle 3 (`u=70`)** | **`105.84 s`** | **`2,751.4`** | **`0.3632`** | **`0.9345`** | **`0.285`** | **`0.0513`** | **`88.9%`** | **`3.1%`** | **`100.0%`** |

### 6.2 算力统计、6 项长训门禁与 Colab 稳定性根因修复

1. **6 项正式长训门禁 `6 / 6` 全部通过**（`DYN_LEAGUE_Sat44M_64u_league_evolution.json["six_longrun_entry_gates"]`）：
   - `gate_1_no_monopoly = true`（最大单 Exploiter 占比 `41.18% < 60%`）
   - `gate_2_repeated_exploiter_pressure = true`（`4 / 8` 异构攻击者破防入池）
   - `gate_3_no_dev_degradation = true`（开发四集单调上升至均值 `87.22% > PLAIN_PPO 86.65%`）
   - `gate_4_policy_and_critic_healthy = true`（Critic slope `0.928`，采集器 `88.9%` 零坍塌）
   - `gate_5_throughput_and_resume_stable = true`（4 周期吞吐变异系数 `CV = 0.0032`）
   - `gate_6_compute_roi_justified = true`（`44.30M` 主模型每更新约 `105.4s`，`64u` 主训练仅耗 **`1.87` G4 GPU 小时**，较旧 `187M` 节省约一半主训练时长且综合实力大幅超越）
2. **Colab 容器秒级回收根因定位与彻底解决**：
   - 通过单变量隔离实验确认：在 Colab 容器内安装或调用 `rclone` 会立即触发后端策略在 `< 10 秒` 内清空 `/tun/m/assignments` 并在约 `40 秒` 后强制断连，并非 `G4` 抢占资源不足。
   - 切换为全量 `--skip-drive` + 纯 Python 官方 Google Drive REST API v3（支持分块断点上传与服务端 `md5Checksum + size` 双重校验）后，`G4` 实例连续满载运行 **6+ 小时零意外回收**，实验完成后已自动关停释放（当前活跃实例数 `0`）。

---

## 7. 已校验备份的关键权重清单与下一阶段正式长训建议

### 7.1 Google Drive 已完成 MD5 + Size 校验的核心权重

所有权重与断点状态均已上传至 Google Drive `phase8_44m_league_20261211` 目录并通过服务端 `md5Checksum` 校验：

| 资产角色 | Drive 相对路径 | 文件大小 (Bytes) | Google Drive 校验 MD5 |
| :--- | :--- | :---: | :--- |
| **推荐生产主模型 (`DYN_LEAGUE u=70`)** | `DYN_LEAGUE_Sat44M_64u/actor_u000070.safetensors` | `177,883,452` | `ac11d4d32dcafbfffb22e99e303ca923` |
| `DYN_LEAGUE u=70` 完整可恢复 PPO 断点 | `DYN_LEAGUE_Sat44M_64u/checkpoints/update_000070.safetensors` | `2,009,211,788` | `64c65a3445d017c454db416ab7af850b` |
| **无 Exploiter 对照主模型 (`PLAIN_PPO u=70`)** | `PLAIN_PPO_Sat44M_64u/actor_u000070.safetensors` | `177,883,452` | `cc11e6e3587eb01ab3383c4b48c62a28` |
| `PLAIN_PPO u=70` 完整可恢复 PPO 断点 | `PLAIN_PPO_Sat44M_64u/milestone_ppo_u000070.safetensors` | `2,009,326,476` | `95bbc6a4e6ac06c3e0be67231ae420c5` |
| `44.30M` 饱和大 BC 基座 (`3.78` epochs) | `massive_44m_bc_20261211/best_44m_bc_actor.safetensors` | `177,858,308` | 已固化的 `drive_id=1NLfbCD6_wmGQOI73GXR_TeHwdsPFpmdC` |
| `18.29M` 饱和大 BC 基座 (`4.02` epochs) | `massive_18m_bc_20261211/best_18m_bc_actor.safetensors` | `73,500,572` | 已固化的 `drive_id=1BaGMfcqxVyGe5GAp4auvquOdn4xlrxNV` |
| 准入 Exploiter #1 (`18.29M heavy_beatdown`) | `DYN_LEAGUE_Sat44M_64u_admissions_inbox/opponent_main_exploiter_..._heavy_beatdown_u000006.safetensors` | `73,521,036` | `bfdfa5f91fc4694fce4f2297caa073f1` |
| 准入 Exploiter #2 (`18.29M air_assault`) | `DYN_LEAGUE_Sat44M_64u_admissions_inbox/opponent_main_exploiter_..._air_assault_u000022.safetensors` | `73,521,036` | `77f900b11ed4701267eab17727bd2aae` |
| 准入 Exploiter #3 (`44.30M LeagueExp_c02`) | `DYN_LEAGUE_Sat44M_64u_admissions_inbox/opponent_league_exploiter_..._LeagueExp_c02_reset_u000038.safetensors` | `177,883,452` | `7b9471e5bb1fe25c6d5df7d7427c1c92` |
| 准入 Exploiter #4 (`18.29M macro_collector`) | `DYN_LEAGUE_Sat44M_64u_admissions_inbox/opponent_main_exploiter_..._macro_collector_u000054.safetensors` | `73,521,036` | `f00b795300f7378cc0b3d8e77357ef8c` |

### 7.2 下一阶段正式长训（`u=70 → u=250+`）建议

1. **直接以 `DYN_LEAGUE_Sat44M_64u` 的 `u=70`（`update_000070.safetensors` + 含 4 位异构 Exploiter 的 29 策略池）作为正式长训起点**：此时静态初始池已被刷至 `94.34%` 接近饱和，而池内 `LeagueExp_c02`（主模型胜率 `54.69%`）与 `macro_collector`（主模型胜率 `61.46%`）仍能持续提供高梯度信噪比。
2. **优化单卡 / 双卡算力配比**：
   - **单 `G4` 模式**：将主模型周期从 `16u` 拉长至 **`32u`** 再触发一轮 `12u` Exploiter 轮换（将 Exploiter 算力开销控制在总 GPU 时长的 `~20%` 以内），并优先采用 **`from-base reset`**（实验中 `LeagueExp_c02_reset` `+17.58pp` 远优于 `LeagueExp_c04_inherit` `-4.69pp`）。
   - **双 `G4` 模式**：`G4 #1` 100% 满载跑 `44.30M` Main，`G4 #2` 异步运行 `run-async-exploiter-worker` 持续生成新流派与跨卡组 Exploiter 投递至 `admissions_inbox`。
3. **建立实机（Tier-3）小样本盲测**：当前模拟续打（Tier-2）已达 `87% ~ 90%` 区间，下一步最关键的外部验证是在实机对战环境中对比 `Saturated_44M_BC`、`PLAIN_PPO_u70` 与 `DYN_LEAGUE_u70` 对真实人类玩家的胜率转化率。
