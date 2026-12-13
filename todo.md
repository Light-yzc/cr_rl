# Agent 交接 TODO

> [!IMPORTANT]
> **必读永久工程红线（2026-12-07 新增）**：任何训练配方调整、Critic/Actor 改动与自动续训前，**必须先阅读并严格遵守** [docs/TRAINING_LESSONS_AND_REDLINES_20261207.md](docs/TRAINING_LESSONS_AND_REDLINES_20261207.md)（完整复盘 `v3`、`v8`、`v9` 三次同类退化事故根因、`fast_elixir` 伪稠密奖励毒化取证，以及“零启发式 Trick、零非守恒兵力奖励、Critic 先行 `EV_mc` 门控、禁止 `anchor_kl=0` 无锚裸跑”六条硬红线）。

## 最新待验证实验（2026-12-03）：`1,264` 卡组纯对称 PPO 长训破局清单（KL 解锁 + 大逻辑 Batch + 迭代岩钉锚点）

> **前提硬约束（保持当前主方案不变）**：
> - 维持 **`1,264` 卡组纯对称自博弈大框架**（不搞单向偏科专精，避免克隆对手遗忘变沙包或对固定陪练过拟合钻空子）。
> - 维持 **100% 纯原生 `StateActorCritic` 架构**（`not hasattr(model, "tactical_gate")`，`CRRL_ALLOW_TF32=0`，FP32 卡牌 ID 与 16-bit 标志位保留，**严禁对 KDA 循环网络做 `ema_decay > 0` / Model Soup 权重空间线性平均**）。
> - 当前参考基线见 `HANDOFF_20261203_PURE_V7_CONVERGENCE.md`：`v7h_pfsp_u100`（`200/320`, `Panel A = 115/192`, `1200+` 实机 `37.50%`）、`v7l_polish_u112`（`194/320`, 三面板全超 `v6_u200`）及云端待核查的 `v7m_sharp_u112`。
> - **2026-12-03 新增两份权威技术文档**：
>   1. 前沿论文与策略改进全景报告：[docs/SELFPLAY_RL_DEEP_RESEARCH_REPORT_20261203.md](docs/SELFPLAY_RL_DEEP_RESEARCH_REPORT_20261203.md)（涵盖 R-NaD、MMD/NashPG、Ataraxos *Nature* 2026、VRPO/Q-boosting *NeurIPS* 2026、Dual-Clip PPO、DAPO Clip-Higher、HL-Gauss、Suphx 信念辅助头、Min-p 及 `v8/v9` 蓝图）。
>   2. `/swarm` 全代码库 47 项已复现逻辑漏洞总账：[docs/CODEBASE_LOGIC_AUDIT_20261203.md](docs/CODEBASE_LOGIC_AUDIT_20261203.md)（8 Critical / 21 High / 14 Medium / 4 Low，含直接解释实机掉分的客户端致命 Bug 与训练器/MCTS/KTO 硬伤）。

### 一、已定位的“PPO 长训学不到新策略、松 KL 又怕崩坏”四大代码级根因

1. **头号真凶：`factorized_anchor_kl` 混入 `50% Forward KL`（`src/cr_rl/training/ppo.py:115-118`，默认 `card_forward_weight = 0.5`）**
   - `Reverse KL` $\text{KL}(\pi \| \pi_{\text{BC}})$ 是**防崩护栏（Mode-Seeking）**：只拦截 $\pi_{\text{BC}}(a) \approx 0$ 的 OOD 脑溢血乱下牌，允许 PPO 把次优动作概率压到 `0%`、把高胜率动作锐化拉满。
   - `Forward KL` $\text{KL}(\pi_{\text{BC}} \| \pi)$ 是**铺满约束（等价于每帧强行蒸馏 `u0_BC` 交叉熵）**：一旦 PPO 想把 `u0_BC` 的臭棋（如 `~2.4%` 低费空放 `Rage`）压向 `0%`，或推翻 `u0_BC` 的平庸等待/过牌概率，$-\pi_{\text{BC}}(a)\log\pi(a)$ 会产生几十倍反向拉力强行拽回。
   - **历史原因**：当初加 `0.5 * fwd_card_kl` 是因为早期有 `TF32=1`（logp 误差放大 1000 倍）和 `BF16` 卡牌 ID 截断 Bug，策略容易塌缩成死捏牌或乱扔牌；现在这两个数值 Bug 已经彻底根治，这根拐杖就变成了逼模型永远模仿 `92/192` 水平人类的紧身衣。
2. **二号真凶：`anchor_kl_deadzone = 0.08` 在当前锚点下对梯度为 `0` 作用（`src/cr_rl/training/state_ppo.py:1024-1026`）**
   - `v3_u80 / v7l` 距 `u0_BC` 的 chunk 平均 `anchor_kl` 本来就处于 `0.28 ~ 0.32`，在几乎 100% 的 chunk 上 `clamp_min(anchor_kl - 0.08, 0) = anchor_kl - 0.08` 恒大于 0；常数项 `-0.08` 求导为 `0`，因此 KL 拉回梯度丝毫未减。且 deadzone 应作用于**逐帧（per-frame）KL** 而非 chunk 均值。
3. **三号真凶：`20 : 1` 的帧级拔河失衡（95% 的 `WAIT` 帧只有 KL 拉回、无条件落点策略梯度）**
   - `2.5 Hz` 对局中约 95% 可选帧采到 `WAIT`（`action = 0`），此时 `state_ppo.py` 中 `new_chosen_lp` 对 `576` 个条件落点格子的策略梯度严格为 `0`；但 `anchor_kl` 却在全部 100% 帧上全分布求导，持续把刚学到的好选牌与好落点拽回 `u0_BC`。
4. **四号真凶：静态锚点的数学天花板 + `BS = 2048` 过碎**
   - 只要死绑初始 `u0_BC`，目标函数 $\max_\pi \mathbb{E}[A] - \beta \text{KL}(\pi \| \pi_{\text{BC}})$ 有严格闭式上限 $\pi^* \propto \pi_{\text{BC}} \exp(A/\beta)$——走到 `v3_u80`（`KL ≈ 0.29`）就到了力学平衡点，再训 1000 轮也只是原地打转。
   - 同时 `actor_effective_batch_size = 2048` 每步只平均 **~4 局比赛**（`1,264` 套卡组的 `0.3%`），单步方向太噪，所以一撤掉 KL 就会被随机游走推崩。

### 二、后续分步实验验证清单（单变量受控对照，统一用 320 局 `evaluate_plan_b_checkpoint.py` + `1200+` 实机检验）

- [ ] **Step 0（基线回收验证）**：拉取并核验 `longrun_plan_b_bc1264_v7m_sharp_u112` 在 `u=124..200` 的 `scores.json` 与 `anchor_kl` 轨迹，验证“`deadzone=0.08 + 0.5 Forward KL + BS=2048` 仍卡在原平台震荡”的诊断预期。
- [ ] **Step 1（解锁紧身衣：纯 `Reverse KL` + 落点 KL 按真实出牌门控）**：
  - 在 `ppo.py:factorized_anchor_kl` 支持可配 `card_forward_weight = 0.0`（纯 Reverse KL 防 OOD 乱下牌，允许剪除 `u0_BC` 尾部失误），并验证等待帧不反向冲刷条件落点头的消融收益；补齐单元测试。
- [ ] **Step 2（稳梯度方向：零显存成本放大逻辑 Batch `actor_effective_batch_size: 2048 -> 16384 / 32768`）**：
  - 保持 `envs=96, full_episode_bptt=True` 与微批大小不变（显存 `+0 MB`），通过整波梯度累积使每次 AdamW 更新覆盖 `~96–120` 条轨迹（信噪比提升 `3~4x`），配合 `lr = 1.5e-6 ~ 2.0e-6` 对照单步方差与 `Panel A / Holdout` 稳定性。
- [ ] **Step 3（打开长训天花板：TR-PPO / NashPG 式“攀岩打岩钉”过关硬锚点跃迁）**：
  - 解耦实战考官与信任域中心：保留 `--bc-anchor = u0_BC` 占 `25%` 实战对局 + PFSP 历史池（靠真实对局胜负防遗忘），将 `--kl-anchor` 指向当前验证通过的纯模型冠军 $\pi_{\text{champ}}$（起点 `KL = 0.0`，配逐帧 `per_frame_deadzone = 0.02`）。
  - 每 `20` 轮跑 320 局全量门控（`Panel A` 含 `bc_holdout` + `Hero64` + `Blind64`）：仅当综合分创新高且 `bc_holdout` 不退化时执行纯权重硬晋级 $\pi_{\text{champ}} \leftarrow \pi_{\text{new}}$（严禁 EMA 混权重，契合 NashPG 2025 / ICLR 2026 迭代磁镜下降收敛定理）；未过关则回退重采，验证 `200 -> 500+` 轮持续爬坡能力与实机胜率相关性。

### 三、顶刊文献启发候选实验池（2019–2026，按 ROI 优先级排期，有空逐项消融）

- [ ] **[P1] 零和轨迹级 KL 进 GAE 奖励（源自 DeepMind *DeepNash / R-NaD*, Pérolat et al., *Science* 2022 & *MMD*, Sokota et al., *ICLR* 2023）**
  - **原理**：不只在单帧 Actor Loss 上做近视眼 KL，而是把磁铁锚点的纯 `Reverse KL` 写成每步零和修正奖励送入 Critic/GAE：$r_t^{\text{reg}} = r_t - \eta \log\frac{\pi(a_t|s_t)}{\pi_{\text{mag}}(a_t|s_t)} + \eta \log\frac{\pi_{\text{opp}}(a_t^{\text{opp}}|s_t^{\text{opp}})}{\pi_{\text{mag}}(a_t^{\text{opp}}|s_t^{\text{opp}})}$。
  - **预期收益**：(1) 让 Critic 提前感知“乱交解牌走入畸形残局后连续挨罚”的远期代价；(2) 第二项正向奖励“抓住并惩罚对手偏离常规的失误/怪招”。（改动点：`src/cr_rl/training/state_ppo.py` / `advantages.py`）
- [ ] **[P1] PFSP 双曲线采样升级：`f_hard = (1 - p)^2` + `f_var = p(1 - p)`（源自 *AlphaStar*, Vinyals et al., *Nature* 2019 & *Rectified Nash*, *ICML* 2019）**
  - **原理**：当前 `src/cr_rl/opponents/league.py:196` 采用线性 `(1 - p)^1`，对已攻克弱对手（`p > 0.75`）仍浪费采样，而对极端被克死局（`p < 0.1`）易刷出纯负样本。
  - **预期收益**：历史防遗忘分支改用平方 `(1 - p)^2` 集中啃短板；进阶涨球分支引入 `p(1 - p)` 专挑胜率 `40%~55%` 势均力敌的“最近发展区”（Advantage 方差最大、策略提升最快）。
- [ ] **[P1] UPGO 局部好棋提炼 + `WAIT` 帧事件级降权（源自 *AlphaStar* UPGO, *Nature* 2019）**
  - **原理**：`gamma=0.9995` 长局中，前期赚 3 费的神级滚木若因终局惜败会被普通 GAE 染成负优势压低；UPGO 在自举价值跳升（$r_t + \gamma V(s_{t+1}) > V(s_t)$）处向上截断提炼正向策略梯度，并对连续 `WAIT` 等待段做事件级降权。
  - **预期收益**：防止 95% 等待帧与终局胜负噪声淹没单帧关键出牌/落点信号。（改动点：`src/cr_rl/training/advantages.py`）
- [ ] **[P2] 主干/策略头分层学习率 + 阶段切换 Critic 多轮强化校准（源自 OpenAI *PPG*, *ICML* 2021 & *Loss of Plasticity*, *Nature* 2024）**
  - **原理**：BC 预训练后底层实体/时序特征已成熟，但顶层 Action Head 易饱和僵化；全网小 LR（`8e-7`）推不动策略头，全网大 LR 又冲坏 `1,264` 卡组（含 `holdout`）底层 KDA 表征。
  - **预期收益**：优化器拆 `param_groups`——底层 Encoder + KDA 时序核用稳健小 LR（如 `5e-7 ~ 8e-7` 保泛化），顶层 `slot_actor` + `placement` 头给 `3~5x` LR（如 `3e-6` 快适应）；且每次磁铁锚点硬切换前先跑 Critic 强化校准，消除过渡期伪优势抖动。
- [ ] **[P3] 双时间尺度多头价值分解 Critic（源自腾讯王者荣耀《绝悟》*JueWu*, Ye et al., *NeurIPS* 2020）**
  - **原理**：避免 `v3g` 把中间奖励直接混入单标量导致“攒兵刷分不推塔”，改为独立双 Value Head：**短视野战术头**（$\gamma_{\text{short}} \approx 0.97$，看未来 6~8 秒换血/塔伤止损）+ **长视野胜负头**（$\gamma_{\text{long}} = 0.9995$，纯看皇冠与终局 `±1`），随训练退火短视野权重。
  - **预期收益**：秒级定责每一波攻防亏赚，彻底打通 `2.5 Hz` 长时程信用分配。
- [ ] **[P3] 周期性轻量 Main Exploiter“疫苗陪练”（源自 *AlphaStar League*, *Nature* 2019 & *Anytime/A-PSRO*, *ICLR* 2024 / *ICML* 2025）**
  - **原理**：纯主模型自演化历史池存在“同源家族盲区”（内部都不打某种极限换路莽夫套路，上 `1200+` 天梯遇真人奇袭易吃亏）。定期短训一个只针对当前主模型找茬的 Exploiter，一旦胜率达标即冻结并注入主模型陪练池当“疫苗”，补齐防守盲区。

### 四、全栈代码深度审计新增修复清单（7 项实锤代码级漏洞与策略瓶颈）

- [ ] **1. 【实锤偏差】全局 Advantage 混池归一化 + Critic 盲猜对手强度（`src/cr_rl/training/state_ppo.py:616-630` & `src/cr_rl/models/state_policy.py:851-928`）**
  - **现状问题**：每轮包含 `25% u0_BC`（胜率 `75%~85%`）与 `75% current/PFSP` 强敌（胜率 `~48%`），但全知 Critic `enemy_priv` 不含对手身份/强度，只能预测混合均值 $V(s_0) \approx +0.15$；随后 `normalize_actor_advantages` 全池混算均值方差，导致虐 `u0_BC` 的平庸操作恒拿正 Advantage 被强化，打强敌的五五开好局反被压负。
  - **修复方案**：(a) 在 `prepare_state_rollout_targets` 按 `opponent_role`（`anchor` / `historical` / `current`）分桶独立零均值归一化；(b) 可选在训练期向 Critic `enemy_priv` 拼入对手池 `ema_score`（推理期 Actor 完全不碰，保持 100% 纯模型）。
- [ ] **2. 【实锤 Bug】PFSP `matchup_scores` 在 `1,264` 卡组下“1 局覆盖 500 局全局分”稀疏退化（`src/cr_rl/opponents/league.py:120-129`）**
  - **现状问题**：160 万种 `(own_deck, enemy_deck)` 组合只要打过 1 局，`key in entry.matchup_scores` 即成立，`row["score"]`（`0.525 / 0.475`）直接覆盖该对手几百局积累的真实全局 `entry.ema_score`，打乱 PFSP 强弱排序。
  - **修复方案**：改为贝叶斯平滑收缩 $s = \frac{n}{n + 10} s_{\text{pair}} + \frac{10}{n + 10} s_{\text{global}}$，小样本时退回全局 `ema_score`。
- [ ] **3. 【实锤死锁】短分段续跑“0 新对手入池” + `prune()` 按时间均匀淘汰误踢最强克星（`src/cr_rl/training/state_selfplay.py:3584-3649` & `src/cr_rl/opponents/league.py:175-186`）**
  - **现状问题**：(a) 开启 `history_validation_min_score=0.54` 后仅在 `update % validation_interval == 0`（20 的整数倍）才检查入池，导致 `100->112`、`112->124` 等非 20 倍数分段全程 **0 新对手入池**，且 48 局验证噪声高达 $\pm 7.2\%$；(b) `OpponentPool.prune()` 未配 diversity manifest 时仅按 `np.linspace` 时间下标留存，完全忽略 `ema_score`，会把最克制 Learner 的强敌快照误踢出池。
  - **修复方案**：入池检查改为按累计完成局数/样本数触发（解耦 `% 20`）；`prune()` 淘汰时强制保护对 Learner 胜率最低（`ema_score` 最低）的前 $K$ 个历史克星快照。
- [ ] **4. 【策略盲区】卡组抽取静态盲抽 + 残留硬编码 `swarm_counters` 名单（`src/cr_rl/training/state_selfplay.py:1200-1222` & `4012-4041`）**
  - **现状问题**：第 `1202-1222` 行硬编码了人工 `swarm_counters` 卡牌名单（仅对单向 `focal_decks` 敌方乘 `3.0x`），违背零人工先验原则；而后台 `_deck_vs_bc` 已实时统计单卡组真实胜率 EMA 却只打日志未参与采样。
  - **修复方案**：移除硬编码 `swarm_counters`；基于滚动单卡组胜率做**双边对称短板卡组重加权**（如 `80%` 自然天梯分布 + `20%` 低胜率短板卡组加权，双座位对称抽取，零偏置）。
- [ ] **5. 【残留偏置】`v7l / v7m` 仍开启单向绑死 `learner_seat` 的 `focal_deck_prob`（`src/cr_rl/training/state_selfplay.py:1665-1676` & `scripts/run_g4_v7m_sharp.py:230-231`）**
  - **现状问题**：`focal_deck_prob = 0.06 / 0.10` 触发时永远把焦点卡组塞给 `learner_seat`，只练打电车、不练坐对面抓电车。
  - **修复方案**：设为 `0.0` 纯对称，或改为对局级对称（触发焦点局时 `learner_seat` 严格 `50%` 坐焦点卡组、`50%` 坐天敌卡组左右互搏）。
- [ ] **6. 【过度限速】四道刹车叠满 + 微批 KL 早停精准误杀“好棋突破组” + `AdaptiveActorLearningRate` 禁止分层 LR（`src/cr_rl/training/state_ppo.py:1502-1528` & `src/cr_rl/training/adaptive_kl.py:74-76`）**
  - **现状问题**：同时叠加 `clip_coef` + 高 `reference_kl_coef`（`v7l` 达 `0.025`）+ `anchor_kl` + `lr=3.5e-7~8e-7`；`stop_for_factorized_kl` 会把发现高 Advantage 新招导致 KL 略高的一整组微批直接 `zero_grad` 丢弃；且 `adaptive_kl.py:74` 写死所有 `param_groups` 必须同 LR，否则抛 `ValueError`。
  - **修复方案**：切上 `BS=16384` 大逻辑 Batch 后降低冗余 `reference_kl_coef` 并放宽微批丢弃阈值；改造 `AdaptiveActorLearningRate` 支持 `group["lr_scale"]` 比例缩放以解锁主干/动作头分层学习率。
- [ ] **7. 【现成武器未启用】底层已实现 `critic_gae_lambda` 双时间尺度解耦但训练脚本全传 `None`（`src/cr_rl/training/advantages.py:91-95` & `state_selfplay.py:1125-1126`）**
  - **现状问题**：Actor 与 Critic 共用 `gae_lambda = 0.98`，3 分钟终局胜负噪声沿长尾冲刷前期局部好操作。
  - **修复方案（零代码改动，改配置即生效）**：启用现成参数——Actor 设 `gae_lambda = 0.94 ~ 0.95`（聚焦出牌后 `6~8s` 攻防换血定责），Critic 设 `critic_gae_lambda = 0.99`（保持完整终局胜率无偏估计）。

### 五、`/swarm` 全库审计必优先清零的 P0 代码逻辑硬伤（全量 47 项复现台账见 [docs/CODEBASE_LOGIC_AUDIT_20261203.md](docs/CODEBASE_LOGIC_AUDIT_20261203.md)）

- [ ] **[P0-Live] 修复 Null's Royale 实机四大硬伤后零重训重测 `v7h_u100` 真实天梯胜率**：
  - `C4`（`scripts/run_nulls_policy.py:48-49`）：`CannoneerTower` / `DaggerDuchessTower` 改映射至建筑本体 `Cannoneer` / `DaggerDuchess` 并屏蔽塔顶装饰物精灵（防开局误判双塔阵亡幻觉 2 冠与 74 禁放格误解锁）。
  - `H18 + M14`（`src/cr_rl/client/live_control.py:66`, `schema_adapter.py:817-845`）：技能确认改按 `deck_idx/slot` 匹配（防英雄变身或死后 15s 永久锁死整局出牌），`H_ABILITY` 填 `GiantHero(543)` 并清零 `_ability_ran_tick`。
  - `H19 + H20 + C5 + H21`（`schema_adapter.py:584-616, 653-672, 985-989, 1145-1171`, `deploy_mask.py:490`, `action_selection.py:609`）：修齐进化槽真实充能次数、迷雾 `-1` 掩码、`Mirror` 动态费用与法术否决后英雄技能保留。
- [ ] **[P0-Train] 清零长训环境与数值崩溃源**：
  - `H14`（`src/cr_rl/envs/crforge.py:335-343`）：`IndependentBattles.reset_env` 在 `towers=None` 时显式复位 `King_PrincessTowers`，杜绝跨局厨师/火炮塔泄漏。
  - `H3 + H12`（`src/cr_rl/training/ppo.py:22-122`, `src/cr_rl/models/policy.py:338-340`）：`ppo.py` 合法掩码阈值由 `-1e20` 改为 `-1e5` 并补齐 `-inf` 槽位熵 `NaN` 保护；原生 FP16 保持 FP32 解码 12 位 `flags`（防抹除蓄力电车/王子 `F_ALIVE`）。
  - `C2 + C3 + C8 + H1 + H9`：补齐 `wave_fmem` 缓存重载 `rebind_memory`、异步发布缺 rollout 兼容、`v7` 分段脚本 `latest.json` 恢复、`reference_kl_coef=0` 时参考缓存保持及 `.publication_snapshots` 并发删除保护。
- [ ] **[P0-Aux] 修复离线 KTO 与 MCTS 前瞻搜索致命失真后再做受控复测**：
  - `C6 + C7 + H17`（`rl_recording.py:325`, `train_live_offline_kto.py:135, 372, 398`）：修正在 `own_seat == 1` 时敌我塔切反重罚推塔好棋、对数空间 `logsumexp` 替代 `clamp(1e-6)` 及剔除被否决空放法术。
  - `H6 + H8 + M8 + M10`（`state_selfplay.py:2794`, `test_time_search.py:1372, 2092, 2487`）：MCTS 叶节点补传 `enemy_priv`、删除无 Critic 分支重复第二次潜势累加（`2x` Bug）并透传真实 `towers` 与 `gamma`。

---

> 新只读学习审计见[异常与修复清单](docs/PPO_LEARNING_AUDIT_20261105.md)：38–49轮9/12次KL早停、两遍名义Actor样本呈现仅47.76%提交；Critic完整同版本13局MC EV−.0925；高费请求仅5/1078。奖励/梯度/on-policy不变量通过。未改LR/KL/奖励；Actor自适应LR与回退方案已区分，监控目标lambda及拒绝batch口径需修正。已确认49号147场短测2–2后在线扩到12套，50号149/300已发布、评估20/48；此条覆盖下方较早126场/6套快照。

> 本地迁移仅做规划，见[loc_transfer](loc_transfer/README.md)：14600K、项目16GB RAM/100GB HDD、2×V10016GB。尚未迁移或改双卡/FP16，云端既定训练继续。

> 20:52 CST性能分析已完成，见[分阶段profile](docs/PPO_PROFILE_20261105.md)：当前6卡组32–38轮平均523.43秒，Critic51.92%/采样28.89%/Actor6.97%/Drive7.35%。420秒非阻塞栈与GPU采样已留证；本轮不改训练，后续优先验证强制WAIT快路径、按需推理统计与当前FP32 Critic批量。

<!-- train300-current-start -->
> **只读策略审计补充：85–92 Actor choice7966/67927=11.7%，无KL早停，联合动作熵可能耦合出牌倾向，reference_KL并非固定BC锚点。重要预算遗漏：正式短测8场之外，87/90/93入池检查另6场，实际非训练评估14场；当前正式48的controller/CPU协议尚未统一扣除此6场，不得继续只报“8/48总评估”。下一次修正须同时处理controller/验收/记账，不伪称已完成。见[策略审计](docs/PPO_STRATEGY_AUDIT_20261106.md)。**

> **最新（2026-11-06）：完整92号62/1000新增训练局、评估8/48；92对stable6短测2–2。用户授权奖励阶段v2已从完整92交接，93采样已推进1921/3072。**
> 奖励：公主塔HP .15→.05、国王塔HP .20→.05、皇冠.15保持、满费WAIT惩罚 .001→0；终局±1、gamma .9995与其它训练配置保持。
> 完整92 SHA/Actor/Critic/两Adam/CPU RNG恢复通过，8份历史对手SHA通过；GPU首reset前CUDA原检查保持。首次启动因对手池路径未映射而退出，已修正并保留失败证据，同92恢复，未重打评估。
> controller32534，kernel3538监督96945；CPU verifier12907继续。首轮新奖励rollout重算监控31934等待93发布，不额外造局。
> run122m_long1000_sample2x_20261106：2×3072采样、Actor最多2遍/Critic1遍、batch8×8、12卡组、无人工prior；LR/GAE/KL/clip/128历史保持。
> 从完整84开始新增1000/独立48评估，源counter258→1258；旧300场实验仍288/300、44/48，未冒称完成。
> 新增20/60/100/200/350/500/650/800/900场各4局短测，最终同模型12局，总48，不自动晋升；下一新增100场对BC。
> 连接守护与本机临时防休眠继续，平台仍可能回收。详见[奖励阶段](docs/PPO_REWARD_STAGE_V2_20261106.md)、[1000场计划](docs/PPO_LONG1000_20261106.md)、[连接维护](docs/COLAB_LIVENESS_20261106.md)。
<!-- train300-current-end -->

以下为历史记录；其中旧4遍配置、单一最终48场和旧PID等状态已由上方新方案取代。

> **当前15:00 CST：只扩充训练到至少300场，最终评估48局（每个对手16局），不自动追加。** 原自动优化goal已paused，
> 不自动开新架构/奖励/HP门控试验。先读[300局计划](docs/TRAINING_GAMES_300_20261105.md)。
> 原18已训练结束，10256退出；旧编排8712已安全停止，旧192/条件384取消，协议/数据保留。
> 新Drive122m_choice_train300_20261105，controller34811/release36910，原kernel8027、exec79236；
> 基线8轮CPU验证30完整局，追加目标270。真实18模型/两个Adam/RNG恢复与原CUDA阈值通过。
> trainer39195已发布19号：34/300完整局，Actor11/Critic284步、0故障；CPU首轮counter/ID/目标270核验通过。
> 20轮连续运行；CPU337263已完成，337269最终验真，进度记录器341485只读追加云盘traj。
> 261回归/Ruff+真实小模型局数恢复验证通过；两座位算一局、有效完整ID去重计数。
> 固定其余参数，18→19记录一次环境重置，之后单进程连续到累计300局，再48局报告；
> 最终CPU独立核验后释放，稳定模型仍6。不要重排旧exec2206或恢复旧评估controller。
> 连接观察20656/train300_connection.jsonl（30小时），旧26328已安全停止。通用代码本地ca56c4f。
> Drive training_game_progress.json及traj.md由只读记录器按已发布update更新，避免用旧PC文档覆盖新云盘进度。
> 若后续迁移运行时，恢复counter与目标并显式记录/核验实际模拟器重启边界；当前验真不默许未声明的不连续。

> **历史接续（2026-11-05 13:47 CST）：** 请先读工作区最新[plan.md](plan.md)、
> [traj.md](traj.md)及[决策帧PPO计划](docs/CHOICE_PPO_RECOVERY_20261105.md)。
> 本轮为`122m_choice_gen10_8updates_20261105`：L4 `ppo-choice-l4`已授权Drive；
> 从完整10续8轮到新18，choice-only Actor/独立Critic/分解KL/攒费先验，随后固定192局。
> CUDA原阈值通过，trainer10256已发布11号，Actor24/Critic192步、3072 learner、0故障；
> 首轮CPU全状态核验通过；11–15已发布，17322 learner、88/1088优化步、18终局0故障，16采样中。
> 最终CPU311263等待18号和192局；条件确认384局已事前登记/6项检查通过，CPU322165等待，
> 同一kernel入口exec2206已排队（不要重排）；须192局+CPU提名才运行，否则skip。
> 稳定版本仍6；分层先验审计/完整8局MC价值诊断已私有保存，高费与价值校准仍弱，勿按loss晋升。
> 下方LR/历史池“当前”均为旧记录。
> 用户明确先完成本轮192局再讨论HP/位置威胁门控；不要提前热改或另起训练。
> 连接观察已安全换成26328/choice_connection_r2.jsonl（480分钟），旧24624已身份核验后停止；
> trainer10256/controller8712/guard8963和kernel保持，观察连接超时不得据此重启训练。
> 不重复启动trainer，不启用subagent；先核对现有assignment、真实PID和Drive状态。
> 当前代码894857e仅本地；私有计划/轨迹/报告不得公开，旧授权1dddc65已push指定分支。

> 夜间优化接续：当前执行“Actor学习率开发对照→有明确候选才做独立多对手确认→CPU读回
> 验收→候选审查”。详细的最新优化记录保留在工作区`traj.md`及私有Drive运行目录的
> `traj.md`，未包含在本次公开代码提交。勿用仓库旧副本覆盖工作区或云盘的新轨迹。
> 关键运行目录为`122m_actor_lr_trial_20261105`和`122m_policy_confirmation_20261105`；
> 恢复前仍须核对Colab assignment及实际进程，不能依据旧PID重复开任务。

> **最新方向：** 用户休息期间按固定评估结果优化模型与策略；每次改动、依据、结果及
> 晋升/回退决定写入[traj.md](traj.md)。当前目标以此为准，先完成历史池阶段，不随意同时
> 更改网络、学习率、奖励和卡组。训练中间权重可波动，稳定发布需独立评估门槛。

当前权威更新：第22轮完整结束，CPU已读回校验51份备份文件；累计97,133有效样本，
本阶段29,432样本、177/1852 Actor/Critic步、27正常终局、0故障。64局固定评估进行中。
release guard现为41470，增加匹配最终manifest的CPU独立回执要求；下方旧PID均为历史。

夜间续接：原固定阶段已到第22轮采样；20号历史候选已自动入池（不是最强晋升）。
CPU真实122.33M Actor checkpoint恢复/前向检查通过，Actor/critic实际参数数见traj。
MC完整回报诊断显示每轮仅2–3局、解释率弱，不能用低自举loss声称价值成熟。
候选代码210项测试通过。条件LR试验`122m_actor_lr_trial_20261105`（37027/37031）等待
原64局结果，触发时从同一22各跑2轮，2e-5/1e-5，固定96局开发比较；不自动晋升。
原release guard已由13233替换为31327，保留15分钟有界交接窗口；trainer/评估未重启。
真实状态以/proc与Drive status为准，不根据此静态PID盲目启动第二个controller。

> **11月5日最新：** `ppo-history-l4`已挂载Drive、203项测试通过；历史分桶及tiny
> 两update检查通过（1536 learner / 512 frozen decisions）。首次CUDA失败证据保留。
> 帧编码FP32在同一64状态通过原门槛（BF16路径差.01549、原old logp差.04916）；
> r2已完整恢复generation14并载入真实6/10/14历史模型，第15/16轮已发布，第17轮推进。
> Drive `122m_ppo_history_20261105_r2`；控制器13220、trainer13779、评估13225、
> release13233、指标镜像13456；kernel9111。实时进程可能变化，须查/proc后使用。
> 第15轮CPU独立核验checkpoint/池SHA通过，累计72,246 learner样本，Actor21/Critic288步、
> 0故障；完整轨迹1,599 frozen decisions均排除在PPO外。固定到22，18/22共64局已登记，
> 最终强度尚未验证；当前仍3卡组训练，六卡组仅机制验收。
> W&B新run `itnqtrmf`。详见[当前交接](docs/PPO_HISTORY_20261105.md)。

恢复历史池阶段时不要重复传首次启动的`--history-seed-manifest`；完整pool已含对手。
`continuation_command`已移除此一次性参数，显式开启新历史阶段时才重新追加。

> **最新接续（历史池优先）：** generation14及64局固定评估全部结束，CPU独立复算通过；
> Drive `122m_ppo_continue_20261104/independent_cpu_readback.json` 为独立证据，
> `learning_curve_all_matches.jsonl` 为64局GUI合档。generation14对6为7–9，对BC为10–6。
> L4已释放，无新训练正在运行。历史分桶30/50/20、20k样本历史保留、保留编号区间隔离与
> seed校验已实现，Linux测试与tiny真实模拟器检查推进中。下一步先验证再开新L4，
> 从generation14完整恢复，冻结generation6/10/14为对手；不得按测试结果改选10为最优起点。
> 工程grid已完成：Actor/Critic均保留microbatch8；env2/4/8测试历史长度不同，
> 不能据此声称稳态3倍加速。122M整轮受控对照仍待完成；旧状态见下方历史记录。

> **22:45最新：** 固定8轮追加训练已结束，generation14发布、累计67,701有效样本，
> 64局固定评估正运行，控制器7294和实际kernel监督均在线。工程候选197项测试与
> tiny训练/恢复通过，增量推理约1.78×、重复epoch Actor约省13%、历史I/O微基准约4.4×；
> 均不是122M整轮提速比。后续v2默认增量推理/备份，当前固定评估不变。
> 2/4/8实际环境与Critic独立batch/整轮受控对照还待做，现维持env2、batch8×8。

> **工程提速补充（22:15）：** 参阅[工程实测](docs/RL_ENGINEERING_SPEED_20261104.md)。
> 隔离候选197项测试通过；真实L4增量推理微基准约1.74×、被测输出差0，非整轮加速。
> 增量备份、按需reference缓存、延迟标量读取与整轮分段计时已实现，默认关闭。
> 联合基准PID23360等待真实采样阶段；原trainer6392仍为原版连续训练，不重复启动。
> CPU六卡组接口144局和12局逐位重放通过；当前PPO训练仍三卡组。

> **Windows 接手推进（2026-11-04 21:05）：** 已拉取 `04b3709`，通过原 CPU
> 独立核对 generation6 和 128 局完成 SHA；只新开一台 `ppo-continue-l4`，
> 用户已完成新 Drive 授权，186 项 Linux 测试与全仓 Ruff 通过。
> 21:22 更新：完整状态恢复和64样本真实 CUDA 概率对照已通过，generation7
> 已训练并独立核验Drive checkpoint，累计32,204有效样本；generation8推进中。
> 最新188项测试与Ruff通过，W&B真实指标服务端读回。64局冻结评估等待训练完成，
> 全部备份核验后的L4释放保护已运行。整个追加训练与强度验收仍未完成。
> 21:30：generation8已发布（37,322有效样本），generation9采样中。仅升级指标镜像，
> 未重启trainer；补齐真实GAE target诊断，第8轮更新前explained variance=.13328，
> W&B服务端读回；最新189项测试通过。
> 以 [本轮记录](docs/PPO_CONTINUATION_20261104.md)
> 和新目录 `122m_ppo_continue_20261104/continuation_status.json` 为准。
> 下方“本轮结束后不再自动开GPU”是旧设备交接时约束；本轮按用户继续推进指令执行。

更新时间：2026-11-04 20:40，Asia/Shanghai（补测完成后交接）。工作目录 `/Users/Regenin/Code/rl_training`。

**接手结论：128局复测已经补齐并独立复算：76胜52负（59.375%），按卡组配对聚类95%区间53.125%–65.625%，符号检验p=.01953125，通过这次固定复测的提升判据。模型仍为六轮PPO generation6，支持相对BC起点改善，不代表全卡组/官方客户端达标。下一步是CUDA数值对照和持续学习曲线，不要重跑这128局。**

## 1. 当前真实状态

- 当前HEAD：`f2079e9`（update todos，前序基线`16f1604`）。此前大部分改动已纳入该提交；当前仍有`plan.md`、`todo.md`、恢复控制器修改和新增恢复测试未提交，以实时`git status --short`为准；务必保留，不能reset/clean。`artifacts/`、`.cache/`、权重与私有日志被Git忽略，换机器只复制Git代码会丢失本地证据。
- 实时 `colab sessions` 仅有 **`drive-reader-cpu`**，标准CPU，endpoint `m-s-euw4b6-34lot7qz7dd2s`；Drive已挂载 `/content/drive`。无活动GPU；补测GPU已完成、备份并按配置释放。
- `ppo-seed-eval-l4` 已不在线。Drive旧status仍写running，这不是活进程证明；服务器assignment消失已确认。最后一批缺失，退出原因未确定，不得写成正常完成/已自动释放。
- 本地CPU连接观察器日志最后是 `watch_failed: TransportError`。观察器已退出不等于CPU VM消失；本轮服务器确认CPU仍在线。需恢复观察器时只附着现有session/kernel，不能自动新建。
- 用户要保留便宜CPU作长期读盘入口；Colab不能保证永久在线。用户希望单台GPU，CPU读盘会话可并存。补测GPU `ppo-eval-finish-l4` 已完成且释放。用户准备换设备，本轮结束后不再自动开GPU。
- 用户多次强调先把模型弄好，官方安卓客户端实测延后；不要把客户端安装/登录当成当前前置步骤。

## 2. 已完成与结论

### BC

- 结构化状态，无视觉。修复版 **122,621,959参数**，实体self-attention→时间causal self-attention→选牌/技能/WAIT及落点cross-attention。沿用121M实体/时间主干，升级局部读出；不是300M。
- 模拟器：crforge commit `7ee59b39bf1d41d5c01645f01c47ed8c8d3355d6`，data `16.635.3`，50ms tick、5 ticks/decision（4Hz），原始seat状态7024维、联合动作2307。
- 人类BC数据是回放近似重建，不是官方内存轨迹。冻结979分片，Stage2数据SHA `e7edb3151eb064450335fd807533db8025be16f9d73f7ee8f7f82d43b82ca732`。
- 修复/原版对照均到step5096。相同step5088快验：slot33.64%→38.18%，落点L1 11.8→11.11，within2 20.00%→18.18%。只有局部收益，没有明显空间能力突破。
- 用户授权停止剩余BC扩大评估、先试PPO。**没有通过正式BC promotion gate，不得篡改门槛或补造晋级报告。**

### 六轮探索性 PPO（已完成）

- Drive：`MyDrive/cr_rl/runs/121m_ppo_pilot_20261104/`。
- 29,132有效learner样本，Actor54个优化步、Critic1756步、26场正常终局、faulted_samples=0。
- 前2轮独立Critic完整对局预热，后4轮Actor实际更新；同版本双方数据复用，历史对手只使用learner侧。
- 三卡组：`configs/decks_initial3.yaml`：巨人电车、野猪循环、墓园控制，普通形态。一个通用模型根据卡组输入使用三套牌。
- 2环境×1536步，Actor LR2e-5/2epochs，Critic1e-4/4epochs；microbatch8、累积8，有效batch64；gamma.9995、lambda.98，tower/crown shaping、overflow.001、referenceKL.01、targetKL.02。
- reference为每轮冻结behavior，**不是永久BC锚定**；当前池只有BC anchor，尚未达到250k learner样本候选门槛，不能声称长期历史池效果已验收。
- 在generation2、3后进行了明确的进程重启：模型/optimizer/RNG恢复，未完成游戏重置。不能声称模拟器精确恢复或这些边界连续。
- generation6已发布；恢复必须带完整checkpoint、pool和对手快照。`latest.json`、`checkpoints/update_000006.manifest.json`为恢复来源，Actor导出不能用于恢复optimizer。

### 原38局完整评估（已完成且核验）

- 冻结PPO6对准确BC初始化，无额外WAIT bias。
- 留出32局 **19胜13负（59.375%）**，配对bootstrap95%区间43.75%–75%，双杀/各胜一局/双败=5/9/2，sweep符号检验单侧p=.2265625；预注册提升判据未通过。
- 训练三卡组6局5胜1负，样本不足。
- 留出场均成功出牌18.50→24.06，满费等待22.50→5.20秒；仍有18.25秒连续满费等待。38局原生回放parity全部通过。
- 结论：行为改善、胜率点估计向好，**尚不能确认通用强度显著提升**。这些留出卡组曾用于历史评估，不是从未查看的最终保留测试。

### 效率与数值

- `PreparedHistoryBatches`每轮只归一化/解码固定观测一次，复用帧索引；不缓存训练embedding，主干梯度完整。
- L4同样本Critic微基准64样本：原4×16为1.507s，缓存8×8为.988s，吞吐约+52.5%；不是整轮加速比例。真实训练GPU86–95%，Actor92%，显存约7.9GB。
- 新旧初始log-prob最大差约.0155，CUDA BF16全覆盖一致性未验证。
- 使用真正Actor5与rollout6两个非WAIT完整128帧样本，CPU FP32缓存/完整概率最大差约7e-8，训练/推理模式也约8e-8；两例相同lane/seat，覆盖有限，不能代替CUDA BF16检查。
- 模拟器三卡组100完整随机合法局：0故障/截断/非法，3局逐位重放；61项上游专项机制测试通过。未证明官方客户端保真、完整Sparky电击重置/碰撞/目标切换对齐。
- 最近全量本地测试：**184 passed**；补测L4同样184项通过。原首次复测源码包对应177项。

## 3. 128局复测已完成（保留原恢复记录供审计）

### 已冻结协议

`artifacts/ppo_pilot_20261104/followup_protocol.json`；Drive原PPO目录同名文件。

- policy：固定Actor6；opponent：固定修复BC5096。
- 卡组 `configs/decks_eval.yaml`，pair16–31，共16配对；每组物理卡组/seed相同，只交换策略座位。
- 四组simulator seed base：2000000/3000000/4000000/5000000。
- 对应policy sampling seed：20261201/20261202/20261203/20261204（入口内部加pair-start）。
- pairing_seed20261103，每chunk4配对=8局，共16chunk=128局。
- 重复seed必须按deck pair聚类统计，不能把四个seed当四套独立卡组；完整固定批次结束再结论，不根据中途胜率追加到显著。

### 中断时已有120局（历史，已补齐）

本轮18:06通过CPU重新读取：120局累计71胜49负、无无效局；只是未完成批次的描述性统计，不能替代128局聚类区间和正式提升结论。

Drive：`MyDrive/cr_rl/runs/121m_ppo_seed_replication_20261104/`。

- `seed_2000000/pairs_016,020,024,028`：四块完整。
- `seed_3000000/pairs_016,020,024,028`：四块完整。
- `seed_4000000/pairs_016,020,024,028`：四块完整。
- `seed_5000000/pairs_016,020,024`：三块完整。
- **只缺 `seed_5000000/pairs_028` 的8局**。截至最近读取，无`summary.json`、无`completed.json`，每个已存chunk都有execution_audit，120局native parity通过。
- 保留原120局，补局必须使用原来评估源码和协议，不改变batch大小、seed、权重或WAIT bias。评估采样不是batch-size invariant。

### 原恢复执行步骤（已完成；不要重复启动）

- [x] 先 `colab sessions`、通过CPU挂载重新列Drive，确认缺失仍仅最后8局。不要用旧running status证明活进程。
- [x] 写恢复入口：验证每个已存chunk的权重/代码/deck SHA、seed/seat/pair与协议、evaluation SHA对execution audit、完整原生回放数；只跳过完整合格chunk，不删除/覆盖已有结果。
- [x] `scripts/colab_seed_replication.py --resume` 已实现：严格核对注册协议，已有chunk通过seed/seat/权重/代码SHA、evaluation-to-audit SHA、每个原生回放SHA校验后跳过；部分残留回放拒绝覆盖。新权重不变，评估/聚合源码SHA与原运行相同。184项本地测试通过。
- [ ] 评估原源码归档在原PPO目录 `replication_source.tar.gz`，268120bytes，SHA `7dd9a553f28cf1a308bb2b3910764c00c078b205ccbc61e6a7a390cc530562b1`；receipt同目录。先核对归档，再恢复到新GPU。
- [ ] 更省授权的方案：用已挂载CPU准备最后8局所需的权重/源码/表格小包，传到唯一新L4；GPU结束后结果传回CPU再写Drive。仅当传输已实际验证且保持权限边界时采用。否则给用户真实的新VM挂载OAuth链接。不能复用别的VM凭据服务地址或把未挂载当成已授权。
- [ ] 若新GPU需Drive授权，`colab drivemount --session NAME`务必`tty:true`，等待用户完成后才向PTY发换行。非PTY会提前提交400；确认已挂载再启动。
- [x] 补局后使用 `summarize_repeated_evaluations(protocol,names,evaluations)` 聚合全部16块，独立复算并校验SHA，再发布summary/completed。原128局若仍未齐，不能生成正式提升结论。
- [x] 汇总胜负、deck-pair聚类区间、符号检验、各卡组、成功出牌与满费等待；满足预注册规则才写“本固定复测显示提升”，不外推高手或官方客户端。
- [x] 更新本todo、plan、README和结果文档，备份完整回放/代码/报告后释放唯一GPU，CPU保留。

### 完成证据与迁移包

- 128局=76胜52负0平，最后8局5胜3负；16块均有完整原生审计及回放，CPU独立读回，本地聚合器逐字段复算一致。
- 完成summary SHA：`e5a36ce149f68a0262afbbc968bcfee584705402e17145b1575d7c455eec9109`；Drive原复测目录有`summary.json`、`completed.json`。
- 本地证据 `artifacts/ppo_seed_replication_20261104/final_readback.json`；解释见 `docs/PPO_REPLICATION_RESULTS_20261104.md`。
- 新设备包：`MyDrive/cr_rl/handoffs/20261104/cr_rl_handoff_20261104.tar.gz`，相邻`archive_receipt.json`记录SHA。先核对SHA、解压、读`RESTORE.md`，克隆包内`repository.bundle`后运行overlay脚本恢复未提交文件。包内manifest逐文件校验，已实测clone+overlay可还原。
- 包不含模型、BC原始数据、venv和凭据；模型/优化器仍在原PPO Drive目录。新设备需正常登录Colab，不能复制OAuth文件。
- 旧“只缺8局”的描述均为中断历史，不是当前待办。

## 4. 后续计划（仍未完成，按结果推进）

- [ ] 客户端接入方案已调研并记录于 [状态读取与出牌桥接](docs/CLIENT_STATE_ACTION_BRIDGE_20261104.md)：优先验证 `cr-memory-reader` 只读状态，再接 ADB 触控及内存执行确认；当前主要证据来自 Nulls，官服兼容性和观测字段完整性均待验收。此为方案记录，不替代当前 PPO 训练优先级，也不表示已实现客户端闭环。
- [ ] CUDA真实权重检查多lane/seat、不同实体密度/历史长度的FP32与BF16、缓存/完整重算、microbatch变化对old/new log-prob误差的影响。不要伪造old概率或用更新后权重重新定义behavior。
- [x] 从generation6完整恢复追加到generation14并完成固定64局学习曲线；最终轮对6为7–9，不能认定持续提升。
- [ ] 历史池新阶段从generation14固定追加到22，完成预登记64局换边与原生回放审计。
- [ ] 当前弱卡组及长满费等待分解见 `deck_diagnostics.json`。不得简单提高惩罚或对所有局面加WAIT偏置就声称修复；最长等待也出现在赢局。
- [ ] 历史池已接入6/10/14，约20k样本保留候选；仍待首个自动新快照接纳及长期遗忘评估。
- [ ] 历史池阶段后再做学习率对照：resume加载optimizer会恢复checkpoint的param_groups，
  不能只修改CLI就宣称学习率已变；需明确迁移并读取实际optimizer学习率验证。
- [ ] 扩大至4–6套通过机制验收的普通形态卡组，版本化记录覆盖；不要把广泛BC卡组说成PPO实际覆盖。
- [ ] 300M等样本/等墙钟学习对照、V100实时P95、完整保真/客户端接入、通用后电车专精及蒸馏均未完成。用户把客户端延后；无需此时催安装登录。
- [ ] `plan.md`累积了大量互相覆盖的历史状态，接手以本todo、当前Drive和最新结果为准；不能把全文所有历史方案同时视为已实现。

## 5. 文件与工具入口

| 用途 | 入口 |
|---|---|
| 主PPO | `scripts/train_selfplay.py` → `src/cr_rl/training/selfplay_v2.py` |
| 六轮监督/恢复 | `scripts/colab_start_ppo_trial.py`（硬编码6轮，用于本次pilot；不要直接当下一阶段任意轮数启动器） |
| 冻结评估 | `scripts/evaluate_policy.py`，支持独立simulator-seed-base/pairing-seed |
| 原pilot完整评估 | `scripts/evaluate_ppo_pilot.py`，历史结果保留旧代码SHA |
| 128局控制器/聚合 | `scripts/colab_seed_replication.py`、`src/cr_rl/evaluation/repeated.py` |
| 原生执行审计 | `scripts/audit_policy_replays.py`、`scripts/java/ReplayExecutionAudit.java` |
| 每卡组诊断 | `scripts/analyze_policy_games.py` |
| 数据输入缓存 | `src/cr_rl/training/prepared_history.py` |
| 连接观察 | `scripts/watch_colab_session.py`、`src/cr_rl/training/colab_connection.py` |
| 历史完整结果 | `docs/PPO_RESULTS_20261104.md`、`docs/PPO_DIAGNOSIS_20261104.md` |
| 性能/验收矩阵 | `docs/PPO_EFFICIENCY_20261104.md`、`docs/PLAN_STATUS_20261104.md` |

重要本地证据：

- `artifacts/ppo_pilot_20261104/final_drive_review.json`：38局最终报告与generation6清单。
- `artifacts/ppo_pilot_20261104/game_diagnostics.json`、`deck_diagnostics.json`：原生执行细节。
- `artifacts/ppo_pilot_20261104/cpu_policy_parity.json`：两个真实样本CPU对照。
- `artifacts/ppo_seed_replication_20261104/drive_review_incomplete.json`：120局已核验读取快照。
- `artifacts/ppo_seed_replication_20261104/connection.jsonl`：assignment消失与传输异常记录，不能从中断直接推断唯一原因。
- `artifacts/drive_reader_cpu_20261104/worker.json`及connection日志：CPU旧watcher状态；PID可能已失效，启动前查真实进程。

## 6. 关键哈希

- Actor6：`2bf44455826ec00d7d58962ce3e07c93a93e0ca02bd053951ff5585b814bce54`。
- BC修复5096：`ca7c91d1b54bb0cc326bfc04aff3652144de1bf8113deae20b78119c0326d1aa`，1494262013bytes。
- 原38局summary：`caec72d353916c5411a3a6c5b1a7d0a60cf42615f01f312e93dc633697523396`。
- 128局评估代码：`eea0f15c851128fce9cbf4bb7b57922ca70b20a06bcaf31f6a2a720ebb9d022d`。
- 128局聚合代码：`ade8ca41935fde60bcad8ee5135e9f4f42c943778dcb853873069aad7bf42e28`。

这些是定位与校验线索；真正恢复前仍以Drive不可变manifest与文件SHA逐一复核。

## 7. 已知操作陷阱

- **先查 `colab sessions` 再SSH**。`colab ssh --session NAME`在名称不存在时可能自动创建CPU，不得用它探测已消失GPU。
- 同一会话一次只开一条SSH桥，避免429。一次传输超时不是VM死亡；查服务器assignment再决定。
- 活动kernel有长任务时不要再排`colab exec`；用SSH检查或已挂载CPU读取Drive，避免命令排队误判卡死。
- 本地CLI Python：`/Users/Regenin/.local/share/uv/tools/google-colab-cli/bin/python`。jupyter-kernel-client已升级1.0.2。
- 连接观察器只续同一endpoint/kernel，不运行假计算、不创建实例；SDK `google.auth.exceptions.TransportError`现已纳入可重试异常，默认生产failure-limit20。主机需在线，不能保证平台不回收。
- 不输出OAuth/代理token、凭据文件或带token的完整错误URL；授权链接只交给用户本人。
- 原始大型BC数据继续云端保存；本机磁盘约17GiB空闲，不要整库下载。先前尝试发布引擎表格缓存因SSH超时未成功，不能声称该缓存已存在/可恢复。

## 8. 基础检查

```bash
cd /Users/Regenin/Code/rl_training
.venv/bin/python -m pytest -q
.venv/bin/python -m cr_rl.cli doctor
colab sessions
```

本次交接只写状态与TODO，不改训练算法、不丢弃权重、不宣称完成整个长期目标。第3节已完成；接手先验证迁移包和Drive完成标记，再按第4节推进。
