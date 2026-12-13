# 不完全信息实时策略博弈的自博弈强化学习收敛机制全景调研与 `cr_rl` 深度改进报告

> **生成日期**：2026-12-03  
> **针对代码基线**：分支 `codex/training-game-budget`（commit `bfda3a5`），纯原生 `StateActorCritic`（架构 v3：实体 Transformer + KDA/GQA 混合循环时序核 + 条件空间落点头，`~185.8M` Actor + `~185.8M` 独立全知 Critic）  
> **架构红线约束**：100% 端到端纯神经网络学习（`not hasattr(model, "tactical_gate")`，零人工循环分桶先验、零卡牌硬编码启发式，保持 `1,264` 套天梯卡组通用对称自博弈框架）

---

## 目录

1. [问题本质：为什么皇室战争自博弈在 `20~40` 轮后必然卡壳？](#1-问题本质为什么皇室战争自博弈在-2040-轮后必然卡壳)
2. [项目历史实验因果复盘（`v3 -> v7m` 十二组对照的统一数学解释）](#2-项目历史实验因果复盘v3---v7m-十二组对照的统一数学解释)
3. [2019–2026 前沿文献深度拆解：六大流派、核心公式与隐藏工程 Trick](#3-20192026-前沿文献深度拆解六大流派核心公式与隐藏工程-trick)
   - [3.1 博弈均衡动力学派：R-NaD、MMD、NashPG 与 Ataraxos 动态阻尼](#31-博弈均衡动力学派r-nadmmdnashpg-与-ataraxos-动态阻尼)
   - [3.2 非传递循环与联赛演化派：Spinning Tops、AlphaStar PFSP 与 ROA-Star](#32-非传递循环与联赛演化派spinning-topsalphastar-pfsp-与-roa-star)
   - [3.3 长时程信用分配与方差消除派：VRPO/Q-boosting、UPGO 与《绝悟》多头价值](#33-长时程信用分配与方差消除派vrpoq-boostingupgo-与绝悟多头价值)
   - [3.4 复合动作空间与策略梯度裁剪派：Dual-Clip PPO、DAPO 与层次化解耦裁剪](#34-复合动作空间与策略梯度裁剪派dual-clip-ppodapo-与层次化解耦裁剪)
   - [3.5 不完全信息潜变量推理与 Critic 可扩展派：无偏非对称 AC、Oracle Guiding 与 HL-Gauss](#35-不完全信息潜变量推理与-critic-可扩展派无偏非对称-acoracle-guiding-与-hl-gauss)
   - [3.6 持续强化学习可塑性与步频解码派：L2-Init、NeuRD Logit 限幅、TempoRL 与 Min-p](#36-持续强化学习可塑性与步频解码派l2-initneurd-logit-限幅temporl-与-min-p)
4. [`cr_rl` 全栈代码逐行深度审计：12 个精确到行号的底层瓶颈与数学成因](#4-cr_rl-全栈代码逐行深度审计12-个精确到行号的底层瓶颈与数学成因)
5. [面向 `500~1,000+` 轮稳定爬坡的 `v8 / v9` 分阶段技术改造蓝图](#5-面向-5001000-轮稳定爬坡的-v8--v9-分阶段技术改造蓝图)
6. [长训健康度早期预警遥测指标（Early-Warning Telemetry）与实验纪律](#6-长训健康度早期预警遥测指标early-warning-telemetry与实验纪律)
7. [核心参考文献索引](#7-核心参考文献索引)

---

## 1. 问题本质：为什么皇室战争自博弈在 `20~40` 轮后必然卡壳？

在强化学习与博弈论的分类谱系中，皇室战争（Clash Royale）同时叠加了**五个最令朴素 PPO 头疼的病态数学性质**：

1. **双边不完全信息与同时行动（Imperfect Information & Simultaneous Moves）**：敌方当前 4 张手牌、8 卡循环顺位与精确圣水槽不可直接观测。与围棋/国际象棋等完全信息交替博弈不同，不完全信息零和博弈的纳什均衡（Nash Equilibrium）**本质上是随机混合策略（Mixed Strategy）**——任何纯确定性套路都会被对手猜透反制，朴素梯度上升在数学上必然围绕均衡点做极限环震荡（Limit Cycling）而非收敛。
2. **1,264 套卡组的强非传递克制生态（Massive Non-Transitivity）**：遵循 Czarnecki 等人（*NeurIPS* 2020）提出的**“陀螺几何（Spinning Top Geometry）”**——在中高水平区间，推进（巨人电车/石头人）、快攻（2.6 速猪/皮卡槌）、自闭建筑（3.0 连弩/火箭桶）与控制（冰法毒墓）构成巨大的径向克制环。小批量梯度一步偏向克制 A，就会在克制 C 上掉分。
3. **`2.5 Hz` 半马尔可夫稀疏决策（`95% WAIT` vs `5% PLAY`）**：每 `400ms`（8 ticks）轮询一次，一局 450~750 帧中真正下牌仅 ~22 次。95% 的决策帧最终动作是 `WAIT`（`action = 0`），而一张采集器或沉底巨人的收益结算滞后 **15~35 秒（40~90 帧）**。
4. **层次化高维复合动作空间（Factorized Hybrid Action Space）**：`action_count = 2307` 由顶层 `7` 维宏决策（`WAIT` + 4 手牌槽 + 2 英雄技能）与底层 `4 × 576` 维条件空间网格（$18 \times 32$）耦合而成，选牌概率尺度（$10^{-1}$）与单格落点概率尺度（$10^{-3} \sim 10^{-1}$）相差两个数量级。
5. **从次优多峰人类模仿学习（`u0_BC`）起步的破茧困境**：`u0_BC`（`Panel A = 92/192`）提供了宝贵的人类合法支撑集，但混杂了中低分段人类的手滑与模糊多峰分布（如低费 `~2.4%` 空放 `Rage`）。

```mermaid
flowchart TD
    A["1,264 卡组不完全信息实时博弈"] --> B["静态 u0_BC 锚点 + 50% Forward KL"]
    A --> C["BS=2048 仅覆盖 ~4 局 / 0.3% 卡组"]
    A --> D["2.5Hz 下 95% WAIT 帧稀释信用与落点梯度"]
    A --> E["2307 维联合概率比 r_card * r_tile 跨头误裁剪"]
    B --> F["数学锁死在 KL≈0.29 静态不动点球面"]
    C --> G["一旦硬松开 KL 即触发随机游走与 Holdout 遗忘"]
    D --> H["PPO 推 1 步好落点，挨 19 帧等待期 KL 拉回"]
    E --> I["落点微调提前触发 1.2 裁剪，选牌头梯度归零"]
    F --> J["现象：训练 30 轮见顶，长训原地打转"]
    G --> J
    H --> J
    I --> J
```

> [!IMPORTANT]
> **核心诊断一句话总结**：当前模型在 `u=80 -> 112` 后涨不动，**既不是 `185M` 参数量不够，也不是纯原生 `StateActorCritic` 表达力见顶**，而是“静态 `u0_BC` 的 `50% Forward KL` 紧身衣 + `95% WAIT` 帧全分布反向冲刷 + `r_card × r_tile` 联合裁剪饥饿 + `BS=2048` 过碎导致的步长限死”四把锁同时焊死了策略更新空间。

---

## 2. 项目历史实验因果复盘（`v3 -> v7m` 十二组对照的统一数学解释）

在引入外部论文方案前，必须先用统一理论框架解释项目自身在 [HANDOFF_20261203_PURE_V7_CONVERGENCE.md](file:///Users/Regenin/Code/rl_training/HANDOFF_20261203_PURE_V7_CONVERGENCE.md)、[HANDOFF_OVERNIGHT_20261202.md](file:///Users/Regenin/Code/rl_training/HANDOFF_OVERNIGHT_20261202.md) 与 [HANDOFF_V3B_CONVERGENCE.md](file:///Users/Regenin/Code/rl_training/HANDOFF_V3B_CONVERGENCE.md) 中已经跑出的实证结果，避免重蹈覆辙：

| 实验代号 | 关键改动 | 320 局成绩 (`Panel A` / `Hero64` / `Blind64`) | 深层数学/物理根因解释 |
| :--- | :--- | :--- | :--- |
| **`u0_BC`** | Epoch 2 人类回放模仿基线 | `Panel A = 92/192` | 覆盖 1,264 卡组基本常识，但含多峰模糊噪声与 `~2.4%` 尾部失误；Epoch 3+ 验证集过拟合（`+28.3%` val loss） |
| **`v3_u80`** | 纯对称 PPO + `anchor_kl` | **`205/320`** (`111 / 55 / 39`) | 精准到达 $\pi^* \propto \pi_{\text{BC}}\exp(A/\beta)$ 的第一阶段平衡球面（`KL_to_BC ≈ 0.288`） |
| **`v3_u180` / `v3b`** | 继续长训（未修 `TF32` 与 `BF16 ID`） | 跌至 `94~100/192` | `TF32=1` 造成流式与整段重算 logp 误差放大 1000 倍；`BF16` 截断 `>256` 卡牌 ID 使冻结锚点产生 `KL=0.233` 伪漂移 |
| **`v3e` vs `v3f`** | 开启 vs 关闭 MCTS 前瞻蒸馏 | `87/192` vs **`97/192`** | `38` 步（`15.2s`）有限视野搜索天然偏向重推卡组（`P(WAIT)` 从 `93%` 降至 `78%`），全局回写误伤速转/控制流派 |
| **`v3g_multireward`** | 标量奖励直接混入场上兵种圣水差 | `93/192`（退化） | 单价值头混入非终局中间势能且无退火，诱发“沉底刷兵保场面分、不打塔血”的 Reward Hacking |
| **`v4 / v5 / v6`** | Model Soup / Polyak EMA (`0.92`) + 混合磁铁 | `186/320` (`104 / 47 / 35`) | **KDA 矩阵增量记忆的权重非线性耦合效应**（详见下方的数学证明）：线性平均权重产生二次交叉项破坏循环隐状态相位，直接掉 `14~16` 分 |
| **`v7f_native128`** | 修齐 FP32 Card ID + 纯权重无 EMA | **`196/320`** (`Hero96 = 84/96 = 87.5%` 纪录) | 消除数值截断与 EMA 相位污染后，主力推进卡组胜率立刻冲上历史最高 |
| **`v7g_proximal`** | 纯权重近端锚定对照 | **`196/320`** (96 局对称胜 `v3_u80` `51.04%`) | **关键正证据**：证明只要不混 EMA 且修好 BF16 ID，把锚点从 `u0_BC` 前移到纯强模型本身是完全可行的！ |
| **`v7h_pfsp_u100`** | 激活 PFSP (`ema_decay=0.95`) + 纯架构 | **`200/320`** (`Panel A = 115` 历史第 1；实机 `37.5%`) | 证实对手池动态优先级采样（PFSP）能有效压制遗忘并刷新通用面板纪录 |
| **`v7k_rtw_u120`** | 半途硬开 `reserve_to_wait = True` | `184/320`，但 **`Blind64 = 42/64 (65.6% 历史第1)`** | **极具洞察力的反差**：`rtw=True` 根治了“高费牌不可出时被 `-1e9` 掩码踢出分母导致低费牌概率虚高”的结构病，故零样本盲测破纪录；但因未先校准 `wait_actor` 偏置就直接全网更新，打乱了已见卡组的旧平衡 |

### 附证：为什么 KDA 时序核严禁做 Polyak EMA / WA / Model Soup？

查看 [state_temporal.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/models/state_temporal.py#L140-L185)，项目 v3 采用的 KDA（Key-Value Delta Attention）状态更新方程为：

$$S_t = \operatorname{diag}(e^{\alpha_t}) S_{t-1} + \beta_t k_t \left(v_t - S_{t-1}^\top k_t\right)^\top, \qquad o_t = S_t^\top q_t$$

其中 $S_t \in \mathbb{R}^{d_k \times d_v}$ 是存储在特征子空间基底 $(W_k, W_v, W_q)$ 上的**快速关联记忆矩阵（Fast-Weight Associative Memory）**。设两份检查点参数 $\theta_1, \theta_2$ 对应的键/查询投影存在微小正交旋转 $W_k^{(2)} = R W_k^{(1)}$（$R \neq I$），各自独立运行时 $q_t^\top S_t = q_t^\top R^\top R S_t = q_t^\top S_t$ 完全等价；但若在权重空间取平均 $\bar{W} = \frac{1}{2}(I + R)W^{(1)}$：
1. $\frac{1}{2}(I + R)$ **不再是正交矩阵**，导致键向量模长收缩 $\| \bar{k}_t \| < \| k_t \|$，直接改变 Delta 擦写步长 $\beta_t \bar{k}_t \bar{k}_t^\top$ 的谱半径（引发跨 500 帧指数级记忆衰减/爆炸失配）；
2. 逐层复合 6 个 KDA 层后，隐状态读出产生大量交叉污染项 $k_t^{(1)} (v_t^{(2)})^\top$。

因此，文献中针对无状态 CNN/ViT 有效的 Polyak EMA / WARP 权重融合，在 **DeltaNet / KDA / Mamba 等矩阵状态循环网络上属于数学禁区**；替代方案只能是**离散纯快照硬切换（NashPG Hard Copy）**或**函数空间输出蒸馏（Function-Space KL Distillation）**。

---

## 3. 2019–2026 前沿文献深度拆解：六大流派、核心公式与隐藏工程 Trick

### 3.1 博弈均衡动力学派：R-NaD、MMD、NashPG 与 Ataraxos 动态阻尼

#### (1) DeepNash / R-NaD（Pérolat et al., *Science* 2022）与 NeuRD（Hennes et al., *ICML* 2020）
DeepNash 在零搜索条件下攻克状态空间 $10^{535}$ 的不完全信息军棋 Stratego（人类平台历史前 3）。大多数综述只提到“加了 KL 正则”，却漏掉了它真正决定成败的 **三个核心细节**：

1. **双向零和轨迹奖励变换（Reward-Space Zero-Sum Regularization）**：
   在第 $m$ 阶段固定纯参考锚点 $\pi_{\text{reg}}^{(m)}$，R-NaD 修改的是**送入价值估计与优势回传的即时零和奖励**，而非仅在单步 Actor Loss 上惩罚：
   $$r_{i, t}^{(m)} = r_{i, t} - \eta \log \frac{\pi_i(a_{i,t} \mid h_{i,t})}{\pi_{\text{reg}, i}^{(m)}(a_{i,t} \mid h_{i,t})} + \eta \log \frac{\pi_{-i}(a_{-i,t} \mid h_{-i,t})}{\pi_{\text{reg}, -i}^{(m)}(a_{-i,t} \mid h_{-i,t})}$$
   - **Trick 洞察 A（远期正则意识）**：单帧 Actor KL 是“近视眼”——只要当前帧不偏离锚点就不罚，哪怕当前帧某个看似模仿人类的过牌会把 10 秒后的自己逼入无牌可守的绝境。把 $-\eta \log(\pi / \pi_{\text{reg}})$ 写入轨迹奖励后，Critic 的 $V(s)$ 会提前感知“进入畸形残局后被迫偏离锚点挨罚”的累积代价。
   - **Trick 洞察 B（反制怪招激励）**：第三项 $+\eta \log(\pi_{-i} / \pi_{\text{reg}})$ 保持了严格零和性——当对手打出偏离常规锚点的莽夫偷鸡或臭棋时，我方获得正奖励，从数学上鼓励智能体识别并惩罚非常规破绽。
2. **外循环不动点算子（Fixed-Point Stage Transition）**：
   固定 $\pi_{\text{reg}}^{(m)}$ 收敛到该阶段正则化均衡 $\pi^{*,(m)}$ 后，将下一阶段锚点前移 $\pi_{\text{reg}}^{(m+1)} \leftarrow \pi^{*,(m)}$。理论证明算子 $\mathcal{M}(\pi_{\text{reg}}) = \pi^{*,(\pi_{\text{reg}})}$ 的不动点**精确等于原无正则博弈的真实纳什均衡**——彻底消除了固定 $\eta$ 带来的渐近偏差（不再需要在训练后期把 $\eta \to 0$ 导致震荡发散！）。
3. **NeuRD 绕过 Softmax 梯度衰减 + Logit 阈值截断（Logit Thresholding Trick）**：
   标准策略梯度 $\nabla_z \log \pi(a) = \mathbb{I}_{a} - \pi(a)$ 在经过选牌梯度回传时，若某个动作概率跌至 $10^{-4}$，其通过期望反向恢复的速度极慢（Softmax 饱和死区）。NeuRD 直接用优势推动预激活 logit $z(s,a)$，并施加硬门限截断（如中心化后限制 $z(s,a) \in [-\beta_{\text{logit}}, +\beta_{\text{logit}}]$，超出门限且梯度同向时置零梯度）——**彻底杜绝长训几百轮后部分动作 logit 飙到 $\pm 30$ 引发数值僵化与探索死亡**。

#### (2) Magnetic Mirror Descent（Sokota et al., *ICLR* 2023）、NashPG（2025）与 ICLR 2026 大规模实测
- **Bregman 散度方向铁律**：在负熵势函数 $\psi(\pi) = \sum_a \pi(a)\log\pi(a)$ 下，诱导出的 Bregman 散度 $B_\psi(\pi; \rho) = D_{\text{KL}}(\pi \parallel \rho)$ **严格是纯 Reverse KL**。只有纯 Reverse KL 才能导出闭式镜像投影 $\pi^{(k+1)}(a|s) \propto \rho(a|s)\exp(\Delta Q(s,a)/\eta)$ 并保证每次迭代严格压缩到纳什均衡的距离：
  $$D_{\text{KL}}\!\left(\pi^* \parallel \pi^{(k+1)}\right) \le D_{\text{KL}}\!\left(\pi^* \parallel \pi^{(k)}\right) - c \cdot D_{\text{KL}}\!\left(\pi^{(k+1)} \parallel \pi^{(k)}\right)$$
  反之，若像 `cr_rl` 当前代码那样混入 `50% Forward KL` $D_{\text{KL}}(\rho \parallel \pi)$，其零点阻障 $-\rho(a)\log\pi(a) \to +\infty$（当 $\pi(a)\to 0$）会强行阻止策略裁剪掉锚点支撑集内的劣势纯策略（Dominated Actions），破坏纳什支撑集收敛。
- **Rudolph, Lichtlé, Sokota et al. (*ICLR* 2026, 7,000+ 训练运行大横评)**：证明在深度神经网络近似的大规模不完全信息博弈中，复杂的 Deep CFR / NFSP / PSRO 常因采样缓冲区陈旧或近似误差累积而退化；**配合纯 Reverse KL 磁铁锚点与合理大 Batch 的标准 PPO / PPG（即 NashPG 范式：仅需每隔固定步数硬拷贝一次磁铁权重，无需任何复杂求解器）在精确可被利用度（Exploitability）上全面胜出**。

#### (3) Ataraxos（Sokota, Vinitsky, Farina et al., *Nature*, Oct 2026）—— 小算力训出超人博弈 AI 的最新标杆
Ataraxos 仅用数千美元的小型 GPU 集群训练一周，即以 `15胜1负4平` 击败四届军棋世界冠军 Pim Niemeijer，并在斗地主与花火上刷新 SOTA。其针对**有限算力自博弈**提出了两项极具实操价值的 Trick：
1. **动态阻尼协同调度（Dynamic Damping）**：不完全信息自博弈中的震荡振幅取决于**学习步长 $\alpha_t$ 与磁铁正则强度 $\eta_t$ 的比值**。Ataraxos 在阶段初期使用较大更新步长 + 较强磁铁阻尼快速粗调大局，随着策略逼近均衡协同降低步长与阻尼，无需历史平均策略（Average Policy Network）即可实现末次迭代（Last-Iterate）直达低可利用度均衡。
2. **动作价值/优势幅值过滤（Action-Value / Advantage-Magnitude Filtering）**：在生成训练轨迹后，**跳过优势绝对值 $|\hat{A}_t|$ 极小的平庸无信息步，仅在大优势幅值的关键转折帧上执行策略网络反向传播**。论文实测该 Trick 在大幅砍掉每轮墙钟耗时的同时，**反直觉地显著提升了样本效率与渐近胜率上限**（因为剔除了平庸帧上的基线估计噪声与过度正则拉扯）。

---

### 3.2 非传递循环与联赛演化派：Spinning Tops、AlphaStar PFSP 与 ROA-Star

#### (1) Spinning Tops 陀螺几何与最小对手池容量相变（Czarnecki et al., *NeurIPS* 2020）
真实竞技游戏的策略空间由直立的**传递技能轴**（算费、拉扯、防漏水等硬实力）和水平的**非传递克制圆环**（卡组与流派相克）组成。论文证明存在一个**临界种群多样性阈值**：当对手池实质风格数小于当前水平层的克制环宽度时，自博弈会在环上原地兜圈；只有当对手池覆盖了环上各个正交生态位（Strategic Niches），梯度合力的水平分量才会相互抵消，只留下**竖直向上的纯技能提升分量**！

#### (2) AlphaStar League（Vinyals et al., *Nature* 2019）与 ROA-Star（Huang et al., *NeurIPS* 2023）的核心配比 Trick
AlphaStar 在处理三族镜像与克制时，将 PFSP 细分为**两种截然不同的数学加权函数**（设 $p_j \in [0, 1]$ 为 Learner 对阵冻结对手 $j$ 的平滑胜率）：
- **防遗忘硬骨头曲线 `pfsp_hard`**：
  $$w_j^{\text{hard}} \propto (1 - p_j)^p, \quad p \in [2.0, 2.5]$$
  专门用于抽打 Learner 胜率低于 `50%` 的历史克星，防止忘掉旧防法。
- **最大进步方差曲线 `pfsp_variance`**：
  $$w_j^{\text{var}} \propto p_j (1 - p_j)$$
  峰值精确落在 **$p_j = 0.50$（势均力敌对手）**！当面对 $p_j = 0.05$ 的天敌死局时，整局几乎全是负回报，策略只能学到缩头保塔；当面对 $p_j = 0.90$ 的菜鸡时，随便乱打也能赢；**唯有在 $p_j \in [0.40, 0.55]$ 区间内，“打好能赢、失误就输”，动作间的条件胜率差（Advantage 方差）达到理论极大值**，是涨球最快的黄金训练带。
- **ROA-Star (*NeurIPS* 2023) 的省算力疫苗陪练（Goal-Conditioned Exploiter）**：AlphaStar 原版用了大量算力从头训多个 Exploiter；ROA-Star 证明只需微调一个轻量级目标条件找茬智能体（比如专门针对主模型在快攻桥头/双路分推下的漏洞），耗费不到原版 **1%–5%** 的算力即可定位主模型盲区并作为冻结“疫苗”注入对手池。

---

### 3.3 长时程信用分配与方差消除派：VRPO/Q-boosting、UPGO 与《绝悟》多头价值

#### (1) GAE 在不完全信息自博弈中的固有缺陷与 VRPO / Q-boosting（Fan & Farina, *NeurIPS* 2026）
这是 2026 年最切中我们痛点的理论突破。Fan & Farina 严格证明：
- 在完全信息确定性最优控制中，随着策略趋近确定性最优解，未来动作采样方差自然归零。
- 但在**不完全信息自博弈**中，纳什均衡本身要求保持非零熵随机混合策略（例如在左路/右路突袭、下采集器/沉底巨人之间保持概率混合）。此时标准 GAE 沿着一条具体采样的未来动作序列 $a_{t+1}, a_{t+2}, \dots$ 累加 TD 残差：
  $$\hat{A}_t^{\text{GAE}} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \left(r_{t+l} + \gamma V(s_{t+l+1}) - V(s_{t+l})\right)$$
  **哪怕 Critic 的状态价值 $V^*(s)$ 已经做到 100% 零误差完美预测，每一次未来随机抽样是 `WAIT` 还是 `PLAY` 依然会在轨迹上注入巨大的采样方差**，形成标准 PPO 永远跨不过去的梯度噪声底！
- **Q-boosting / VRPO 解法**：训练一个中心化动作价值头 $Q(s_t, a_t)$，用策略解析期望 $V(s_t) = \sum_{a'} \pi(a'|o_t) Q(s_t, a')$ 与 Expected-SARSA($\lambda$) 残差：
  $$\delta_t^+ = r_t + \gamma \sum_{a'} \pi(a' \mid o_{t+1}) Q(s_{t+1}, a') - Q(s_t, a_t), \qquad \hat{A}_t^{\text{Q-boost}} = \big(Q(s_t, a_t) - V(s_t)\big) + \gamma \lambda \, \text{trace}(\delta_{t+1}^+)$$
  解析消掉了未来随机动作采样噪声，在斗地主与德扑上比精调 PPO 降低 **15%+** 可被利用度。
  - **在 `cr_rl` 上的巧用洞察**：虽然对全部 `2,307` 动作建稠密 Q 头开销大，但我们 `95%` 的随机采样方差来自**顶层 `7` 维宏动作（`WAIT` vs 4 槽位 vs 2 技能）**！让全知 Critic 输出 `7` 个标量 $Q^{\text{macro}}(h_t, s^{\text{priv}}_t, m)$（仅增加 **6 个输出神经元**！），即可在顶层宏决策上实现 **零额外开销的解析 Q-boosting**！

#### (2) AlphaStar 的 UPGO（Upgoing Policy Gradient）—— 防止败局终局分抹杀前期神操作
在 `gamma = 0.9995` 的 3 分钟对局中，若第 40 秒一记精准预判滚木净赚 3 费，但第 170 秒加时赛因少 50 滴塔血惜败，传统长 $\lambda$ GAE 会把负回报倒灌回前中期，错误惩罚那记好滚木。UPGO 定义向上自举回报 $G_t^U$：
$$G_t^U = r_t + \gamma \begin{cases} G_{t+1}^U, & \text{若 } Q(s_{t+1}, a_{t+1}) \ge V(s_{t+1}) \text{（后续表现超预期，继续向上串联真回报）} \\ V(s_{t+1}), & \text{若 } Q(s_{t+1}, a_{t+1}) < V(s_{t+1}) \text{（后续拉胯，立即截断并用 } V(s_{t+1}) \text{ 自举隔离！）} \end{cases}$$
把 $\beta_{\text{upgo}} (G_t^U - V(s_t))$ 作为附加正向推力，专门保护长局中的局部闪光操作不被后续失误连坐。

#### (3) 腾讯王者荣耀《绝悟》JueWu（Ye et al., *NeurIPS* 2020）多头价值分解 vs OpenAI Five Team Spirit 退火
为什么《绝悟》与 OpenAI Five 能用丰富的中间塑造奖励而不像我们的 `v3g` 那样刷假分？两大核心 Trick：
1. **多价值头正交分解（Multi-Head Value, MHV）**：绝不把中间奖励和终局胜负直接加成一个标量让单头 Critic 硬拟合，而是拆成 $K$ 个独立线性读出头 $V^{(1)}, \dots, V^{(K)}$，**每个头绑定专属折扣因子 $\gamma_k$**：
   - **短视换血头 $V_{\text{trade}}$（$\gamma_1 = 0.97$，有效视野 ~7 秒）**：只拟合塔血差势能与即时解场亏赚，方差极低、收敛极快，开训第 1 轮就能精准指出哪张牌下亏了；
   - **全局胜负头 $V_{\text{win}}$（$\gamma_2 = 0.9995$，有效视野整局）**：严格只拟合终局胜负 `±1` 与皇冠数。
2. **动态权重退火（Annealing）**：合成优势 $\hat{A}_t = (1 - \tau_u)\hat{A}_t^{\text{trade}} + \tau_u \hat{A}_t^{\text{win}}$，在长训过程中令 $\tau_u$ 从 `0.6` 平滑升至 `0.9~1.0`——前期借短视头飞速立规矩，后期由纯胜负头接管大局观（如故意卖半座公主塔换三冠一波流！）。

---

### 3.4 复合动作空间与策略梯度裁剪派：Dual-Clip PPO、DAPO 与层次化解耦裁剪

这是审计 `cr_rl` 动作更新机制时发现**最直接卡脖子**的一组技术点：

#### (1) Dual-Clip PPO（Ye et al., 腾讯绝悟 *AAAI* 2020）—— 堵住负优势比率爆炸漏洞
标准 PPO 目标 $L^{\text{CLIP}} = \min(r_t \hat{A}_t, \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t)$ 存在一个著名的**非对称失控区**：
- 当 $\hat{A}_t > 0$ 时，$r_t > 1 + \epsilon$ 被截断，梯度安全归零；
- **当 $\hat{A}_t < 0$（臭棋）且前几个微批更新导致该状态相关性动作概率比 $r_t$ 飙升（如 $r_t = 6.0 \gg 1+\epsilon$）时**，$\min(6.0 \hat{A}_t, 1.2 \hat{A}_t) = 6.0 \hat{A}_t$ **完全没有被截断**！多维复合动作空间（`card × tile`）极易出现 $r_t > 3$，一记 6 倍负梯度直接把共享特征轰塌。
- **Dual-Clip 公式**：对 $\hat{A}_t < 0$ 增加下界截断常数 $c = 3.0$：
  $$L^{\text{Dual-Clip}}(\theta) = \begin{cases} \min\!\big(r_t \hat{A}_t,\; (1+\epsilon_{\text{high}})\hat{A}_t\big), & \hat{A}_t \ge 0 \\ \max\!\Big(\min\!\big(r_t \hat{A}_t,\; (1-\epsilon_{\text{low}})\hat{A}_t\big),\; c \hat{A}_t\Big), & \hat{A}_t < 0 \end{cases}$$

#### (2) DAPO 的 `Clip-Higher`（2025）—— 拯救低频高价值动作（如 `Elixir Collector`）
标准对称裁剪 $\epsilon = 0.2$ 对低概率动作存在严重的**向上饥饿效应**：
- 假设某张关键牌（如圣水采集器或某个精妙拉扯格）初始概率只有 $p_{\text{old}} = 0.01$，打赢后拿到高正优势 $\hat{A}_t = +2.5$；在对称裁剪下，单轮最多只能涨到 $1.2 \times 0.01 = 0.012$ 就被截断置零梯度！而概率 $0.50$ 的平庸牌一步就能涨到 $0.60$。
- **DAPO 解耦非对称裁剪**：保持向下裁剪紧约束 $\epsilon_{\text{low}} = 0.20$（防崩坏），将向上裁剪放宽至 $\epsilon_{\text{high}} = 0.28 \sim 0.30$，给低频高收益战术留出破土生长的梯度空间，同时有效防止策略熵过早坍缩。

#### (3) 层次化动作空间解耦裁剪（Decoupled Factorized Clipping）—— 消除 `card × tile` 跨头连坐
在 `cr_rl` 中，出牌动作的对数概率是两级之和 $\log \pi(s, x) = \log \pi^{\text{macro}}(s) + \log \pi^{\text{tile}}(x \mid s)$，故联合重要性比率为乘积：
$$r_t^{\text{joint}}(\theta) = r_t^{\text{macro}}(\theta) \cdot r_t^{\text{tile}}(\theta)$$
**致命连坐效应**：`576` 格空间分布峰值尖锐，微调一步极易产生 $r_t^{\text{tile}} = 1.22$，哪怕此时 `slot_actor` 根本没动（$r_t^{\text{macro}} = 1.00$），联合比率 $1.22 > 1.20$ 也会立即触发 PPO 裁剪，**把 `slot_actor`（选哪张牌）的梯度连坐归零**！反过来，选牌概率涨 $1.15\times$、落点涨 $1.06\times$（各自都很温和），乘起来 $1.219 > 1.20$ 又把两头同时掐死！
- **正统解法**：在出牌帧将代理损失拆分为宏选牌头与条件落点头的**独立裁剪之和**：
  $$\mathcal{L}_{\text{actor}} = \mathcal{L}^{\text{DualClip}}\!\left(r_t^{\text{macro}}, \hat{A}_t\right) + \mathbb{I}[\text{is\_play}_t] \cdot \lambda_{\text{tile}} \mathcal{L}^{\text{DualClip}}\!\left(r_t^{\text{tile}}, \hat{A}_t\right)$$

---

### 3.5 不完全信息潜变量推理与 Critic 可扩展派：无偏非对称 AC、Oracle Guiding 与 HL-Gauss

#### (1) 无偏非对称 Actor-Critic 定理（Baisero & Amato, *AAMAS/ICLR* 2022）
在部分可观测博弈中，训练期给 Critic 喂入特权全知状态 $z_t$ 是否无偏？Baisero & Amato 严格证明：
- 若 Critic 仅输入瞬时状态 $V(s_t)$ 而丢弃观测历史 $h_t$，会产生严重的跨路径混淆偏置；必须同时输入观测历史与全部影响转移核的潜状态 $V(h_t, z_t)$ 才能保证无偏。
- **映射到 `cr_rl` 的重大遗漏**：在我们的联赛自博弈中，开局抽中的**对手策略身份 $z_{\text{opp}} \in \{\text{u0\_BC}, \text{hist}_1, \dots, \text{current}\}$** 是决定整局状态转移概率的核心潜变量（打 `u0_BC` 真实期望胜率 `~80%`，打 `current` 期望胜率 `50%`）！目前 `StateValueNetwork` 看得到敌方手牌，却**看不到对面是谁**，导致价值基线发生系统性角色偏移！

#### (2) Suphx（麻将 AI）与 Ataraxos 的训练期信念引导（Auxiliary Belief Supervision, 推理零开销！）
人类顶尖皇室战争选手的核心基本功是**记对手 8 张牌循环（此刻对面手里有没有滚木/地狱塔）与算对手圣水差**。目前 Actor 只能靠极稀疏的胜负策略梯度去间接盲猜，学习极慢。
- **无损辅助头 Trick**：在训练期往 Actor 的 KDA 输出 `context_t` 上挂一个轻量两层 MLP `belief_head(context_t)`，直接利用 `seg["enemy_priv"]` 里现成记录的敌方真实手牌（多标签 BCE）和敌方真实圣水（分桶 CE）计算辅助监督损失 $\mathcal{L}_{\text{belief}}$（权重 `0.02~0.05`）。
- **为什么完美契合纯模型架构要求？** 推理/导出 `actor_export.pt` 时**完全不加载、不调用 `belief_head`**，部署的 `StateActorCritic` 参数结构与零作弊纯洁度 **100% 不变**，但 KDA 的 $64 \times 64$ 记忆矩阵已经被训练得能够精准编码敌方手牌循环与圣水盈亏！

#### (3) Stop Regressing: HL-Gauss 分类价值损失（Farebrother et al., DeepMind, *ICML* 2024）
DeepMind 证明：大容量 Transformer/循环 Critic 在非平稳自博弈流上用标量 MSE $\frac{1}{2}(V - G)^2$ 回归时，大残差异常值会产生剧烈梯度冲击，导致内部表征秩坍缩（Rank Collapse）。将回报区间 $[-1.5, +1.5]$ 离散化为 $M=51$ 个均匀分桶 $z_1, \dots, z_M$，把连续目标 $G_t$ 转化为以 $G_t$ 为均值、$\sigma$ 为宽度的高斯软直方图分布 $p^{\text{target}}$，改用**分类交叉熵训练 Critic**，推理时取期望 $\hat{V}(s) = \sum_i p_i z_i$——在不改 GAE 接口的前提下，显著提升大容量 Critic 在长训中的可塑性与校准精度（Explained Variance）。

---

### 3.6 持续强化学习可塑性与步频解码派：L2-Init、NeuRD Logit 限幅、TempoRL 与 Min-p

1. **防可塑性丧失（Loss of Plasticity, Dohare & Sutton *Nature* 2024; Lyle et al. *ICML* 2024; Kumar et al. *L2-Init*）**：
   - **AdamW $\beta_2$ 陷阱**：PyTorch 默认 `betas=(0.9, 0.999)` 意味着二阶矩 `exp_avg_sq` 记忆过去 **1,000 步** 的梯度平方均值。在对手每 20 轮一变、锚点阶段跃迁的自博弈中，陈旧的大梯度记忆会把新阶段的自适应有效步长压死。Lyle 等人证实将 **$\beta_2$ 降至 `0.98 ~ 0.99`** 能显著恢复非平稳 RL 的适应速度。
   - **`L2-Init / L2-Anchor` 参数再生正则**：不能用向 `0` 衰减的标准 `weight_decay`（会把 `185M` 预训练知识抹零），而应施加极微弱的向锚点权重收缩 $\lambda_{\text{init}} \|\theta - \theta_{\text{anchor}}\|_2^2$（仅对未激活漂移神经元起温和复位作用，防止权重范数无界膨胀导致 LayerNorm 有效学习率按 $1/\|\theta\|$ 衰减）。
2. **`2.5 Hz` 步频失误累积定律与零先验 `Min-p` 采样（Nguyen et al., *ICLR* 2025 Oral）**：
   - 在 `400ms` 步频下，连续等待 $K=20$ 帧（8 秒）期间，即便单帧次优动作尾部概率仅有 $\epsilon = 0.024$，累积至少误触一次的概率也高达：
     $$P(\text{误触}) = 1 - (1 - \epsilon)^K = 1 - 0.976^{20} \approx 38.5\%$$
   - 传统降温（`T = 0.7`）会把所有合法出牌概率按 $p^{1/0.7}$ 指数压扁：当 `P(WAIT)=0.55, P(巨人)=0.25, P(采集器)=0.18` 时，降温会把出牌总质量从 `0.43` 腰斩至 `0.26`，导致满费漏水、采集器绝迹（实机已证实掉到 `18.75%` 胜率）。
   - **纯数学 `Min-p` 截断规则**：保留所有满足 $p_i \ge \alpha \cdot \max_j p_j$（推荐 $\alpha = 0.08$）的候选动作并重归一化：
     - **憋费期**（`P(WAIT)=0.976, P(空放狂暴)=0.024`）：阈值 $0.08 \times 0.976 = 0.078$，`0.024 < 0.078` 被**一刀清零**，20 帧累积误触率从 **`38.5%` 降至 `0.0%`**！
     - **运营分歧期**（`P(WAIT)=0.45, P(巨人)=0.30, P(采集器)=0.23, P(狂暴)=0.02`）：阈值 $0.08 \times 0.45 = 0.036$，**巨人（`0.30`）与采集器（`0.23`）100% 原比例无损保留**，仅切除 `0.02` 杂音！全程不含任何卡牌名或费用规则，100% 符合纯原生策略准则。

---

## 4. `cr_rl` 全栈代码逐行深度审计：12 个精确到行号的底层瓶颈与数学成因

结合上述文献标尺，对当前仓库核心训练与模型代码做逐行对照，共定位出 **12 处直接制约长训收敛与实战上限的具体代码点**：

| 编号 | 模块与精确行号 | 当前代码实现现状 | 造成的真实退化/卡壳机制 | 对应文献根治方案 |
| :---: | :--- | :--- | :--- | :--- |
| **#1** | [ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/ppo.py#L115-L118) | `card_kl = 0.5 * rev_card_kl + 0.5 * fwd_card_kl` | `0.5 * fwd_card_kl` 等价于每帧强行做 `u0_BC` 交叉熵蒸馏；当 PPO 想把 `u0_BC` 的 `2.4%` 臭棋压向 `0%` 时，$-\pi_{\text{BC}}\log\pi$ 产生数十倍反向梯度强行拉回 | 设 `card_forward_weight = 0.0`（纯 **Reverse KL**，契合 MMD/NashPG Bregman 散度要求） |
| **#2** | [state_ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L1024-L1026) | `eff_anchor_kl = torch.clamp_min(anchor_kl - dz, 0.0)`（对 chunk 均值减 `0.08`） | `v3_u80/v7l` 距 `u0_BC` 的 chunk 平均 KL 已在 `0.29 > 0.08`，故 100% chunk 上恒为 `KL - 0.08`，常数 `-0.08` 导数为 **0**，`deadzone` 完全未生效 | 配合纯冠军硬锚点（起点 `KL=0`），改为**逐帧（per-frame）** `clamp_min(kl_t - dz, 0).mean()` |
| **#3** | [state_ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L972-L976) | 2,307 维联合 `log_ratio = new_chosen_lp - sel_old_lp` 对称 `clip(0.8, 1.2)` 且无负优势下界 | (a) `r_joint = r_card * r_tile` 落点微调即触发 `1.2` 裁剪，连坐掐死选牌头梯度；(b) 缺 Dual-Clip，$\hat{A}<0$ 且 $r \gg 1$ 时产生无界负梯度尖峰；(c) 对称 `1.2` 上界饿死低频采集器 | **层次化解耦裁剪**（`macro` 与 `tile` 独立算 ratio）+ **Dual-Clip ($c=3.0$)** + **DAPO Clip-Higher ($\epsilon_{\text{high}}=0.28$)** |
| **#4** | [state_ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L568-L574) & [ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/ppo.py#L127-L128) | 95% 采样为 `WAIT` 的帧与 5% `PLAY` 帧等权进入 Actor Loss 与 `anchor_tile_kl` | `WAIT` 帧上 PPO 对 576 格落点梯度严格为 `0`，但 `anchor_kl` 100% 全分布求导，形成 `20:1` 的向旧锚点拉回失衡，且浪费 80% 落点头反向算力 | 引入 **Ataraxos (*Nature* 2026) 优势幅值过滤**：对低 $|\hat{A}_t|$ 的平庸 `WAIT` 帧置 `actor_mask=False`（仍保留时序推进与 Critic 训练） |
| **#5** | [run_g4_v7m_sharp.py](file:///Users/Regenin/Code/rl_training/scripts/run_g4_v7m_sharp.py#L194-L202) | `kl_anchor=None`（永久死绑 `u0_BC`）+ `actor_effective_batch_size=2048` | 死绑 `u0_BC` 存在闭式上限 $\pi^* \propto \pi_{\text{BC}}\exp(A/\beta)$；而 `BS=2048` 仅覆盖 ~4 局（`1,264` 卡组的 `0.3%`），一松绳即随机游走崩坏 | 零显存成本提至 **`BS = 16384 ~ 32768`**（整波 ~100 局合并更新）+ **NashPG 320 局门控过关硬切换磁铁锚点** |
| **#6** | [state_ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L616-L630) & [state_policy.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/models/state_policy.py#L851-L928) | 全池混合计算 Advantage 均值/方差；Critic `enemy_priv` 不含对手角色/强度潜变量 | 打弱 `u0_BC`（80% 胜率）全拿正 Advantage 强化懒惰习惯，打强敌 `current/PFSP`（48% 胜率）反被均值压成负值（违反 Baisero & Amato 无偏条件） | 按 `opponent_role` **分桶独立零均值归一化 Advantage** + 训练期向 Critic 喂入对手池 `ema_score` |
| **#7** | [league.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/opponents/league.py#L120-L129) | `if key in entry.matchup_scores: score = row["score"]` | 160 万种卡组配对只要打过 **1 局**，`0.525/0.475` 就直接覆盖该对手跑了几百局的真实全局 `ema_score`，导致 PFSP 优先级失真 | 加贝叶斯平滑收缩 $s = \frac{n}{n+10}s_{\text{pair}} + \frac{10}{n+10}s_{\text{global}}$，并引入 AlphaStar `p(1-p)` 曲线分支 |
| **#8** | [state_selfplay.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L3584-L3649) & [league.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/opponents/league.py#L175-L186) | 入池绑死 `update % 20 == 0`；`prune()` 仅按时间下标 `np.linspace` 留存 | `100->112->124` 非 20 整除分段全程 **0 新对手入池**；池满淘汰完全不看 `ema_score`，会误删最克制 Learner 的强敌快照 | 入池改为按累计样本/局数触发；`prune()` 强制保护对 Learner 胜率最低的前 $K$ 个克星快照 |
| **#9** | [state_selfplay.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L1200-L1222) & [L1665-L1676](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L1665-L1676) | 硬编码 `swarm_counters` 名单；`focal_decks` 永远绑死 `learner_seat`；常规抽卡组完全静态 | 违反零先验原则，且单向焦点局只练打电车不练抓电车；后台 `_deck_vs_bc` 算好的单卡组短板胜率完全未用于采样 | 移除硬编码名单；焦点局改为 50/50 双座位对称互搏；用单卡组滚动胜率做双边对称短板重加权 |
| **#10** | [adaptive_kl.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/adaptive_kl.py#L74-L76) & [state_selfplay.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L968-L973) | 强制所有 `param_groups` 相同 LR 否则抛异常；AdamW 默认 $\beta_2=0.999$；微批 KL 超限直接丢包 | 无法给底层 KDA 主干和顶层决策头设分层 LR；高 Advantage 好棋微批因单步 KL 略高被精准误杀丢弃 | 支持 `group["lr_scale"]`（主干 `1x` 保泛化、动作头 `3x` 快适应），设 AdamW `betas=(0.9, 0.99)` |
| **#11** | [advantages.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/advantages.py#L91-L95) & [run_g4_v7m_sharp.py](file:///Users/Regenin/Code/rl_training/scripts/run_g4_v7m_sharp.py#L204) | 已实现 `critic_gae_lambda` 但配置传 `None`（共用 `0.98`）；无 UPGO | 3 分钟终局噪声沿长尾回灌冲刷前期局部好牌 | 启用现成 `gae_lambda = 0.95`（聚焦 6~8 秒换血）+ `critic_gae_lambda = 0.99`（无偏终局价值）+ 可选 UPGO |
| **#12** | [policy.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/models/policy.py#L522-L536) & [L678-L689](file:///Users/Regenin/Code/rl_training/src/cr_rl/models/policy.py#L678-L689) | `reserve_to_wait=False` 将不可负担高费牌直接 `-1e9` 踢出分母；`wait_hand_gate` 截断 `slots.detach()` | 2.2 费手里捏着 3 张高费核心牌时，分母坍缩使唯一合法的 2 费小法术概率被动暴涨 2~4 倍（引发实机空放失误） | 训练期配纯 `Reverse KL` 压低尾部 + 推理期零先验 `Min-p`；中长期采用两阶段平滑校准迁移至 `reserve_to_wait=True` |

### 4.2 多智能体集群全库逻辑审计补充发现（47 项真实 Bug 精要，全账见 [CODEBASE_LOGIC_AUDIT_20261203.md](file:///Users/Regenin/Code/rl_training/docs/CODEBASE_LOGIC_AUDIT_20261203.md)）

除上述 12 个策略优化动力学瓶颈外，5 路对抗审计集群在训练环境、混合精度、辅助搜索及 Null's Royale 实机客户端中进一步复现确认了 **47 个底层逻辑漏洞（8 Critical / 21 High / 14 Medium / 4 Low）**，直接补齐了“为什么离线 `200/320` 实机仅 `37.50%`”与“为什么 MCTS / 离线 KTO 反常掉分”的最后拼图：

- **Sim-to-Live 实机四大硬伤（零重训即可大幅拉升实机胜率）**：
  1. **`C4` 召唤塔别名指鹿为马**（[run_nulls_policy.py](file:///Users/Regenin/Code/rl_training/scripts/run_nulls_policy.py#L48-L49)）：将 `CannoneerTower` 与 `DaggerDuchessTower` 映射到了 5 血塔顶装饰物精灵而非建筑本体，导致每遇火炮塔/飞刀塔开局第 0 帧即误判双塔全毁（幻觉已赢 2 冠），且将敌方半场 74 个禁放格标为合法触发点击卡死。
  2. **`H18 + M14` 英雄技能锁死整局出牌**（[live_control.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/live_control.py#L66)、[schema_adapter.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/schema_adapter.py#L817-L845)）：英雄变身或放技能后 400ms 内阵亡导致 `unit_eid` 改变，触发 15 秒 `watchdog_triggered` **永久清空本局剩余全部出牌掩码**；且 `H_ABILITY` 误填普通 `Giant(535)` 而非 `GiantHero(543)`，`E_ABILITY_TICKS` 永不清零。
  3. **`H19` 进化槽状态恒标已进化**（[schema_adapter.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/schema_adapter.py#L584-L616)）：`max(dc.evolution_count, need)` 使带进化槽卡牌从第 0 帧起每次普通循环都被误标成 `FORM_EVOLVED`。
  4. **`H20 + C5` 战争迷雾与镜像卡失配**：实机对满血敌方英雄/盾牌兵传正血量（训练 CrForge 传 `-1`），未亮牌投掷物传 `(0,0,0)` 左上角而非 `(-1,-1,-1)`；`Mirror` 合法掩码误按静态 `1` 费解锁全图格子。
- **训练器、环境与辅助算法硬伤**：
  1. **`H14` 训练环境跨局塔兵种泄漏**（[crforge.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/envs/crforge.py#L335-L343)）：`IndependentBattles.reset_env` 在 `towers=None` 时未调 `set_towers` 复位公主塔，上一局的厨师/火炮塔会泄漏进后续普通卡组对局。
  2. **`H12 + H3` 精度与掩码隐患**：原生 FP16 下 `flags / 65535.0` 抹除蓄力电车/王子/黑王的最低位 `F_ALIVE`（模型眼里蓄力兵已死）；`ppo.py` 用 `-1e20` 判断合法性漏过 `-1e9` 掩码，且 `factorized_entropy` 对全 `-inf` 槽位产生 `NaN` 梯度。
  3. **`H8 + M8 + M10` MCTS 前瞻搜索三重失真**：叶节点全知 Critic 漏传 `enemy_priv=None`、无 Critic 分支连续两行重复累加叶节点潜势（`2x` 权重 Bug）、前缀重放硬编码重置为普通公主塔。
  4. **`C7 + H17` 离线 KTO 反向惩罚推塔**：`own_seat == 1`（占 50% 实机局）时误切敌方塔血槽，导致我方每推掉敌方一座塔反而被当成“我方丢塔”重罚！
  5. **`C2 + C3 + C8 + H9` 基础设施崩溃源**：`full_episode_bptt` 冻结对手缓存淘汰重载漏调 `rebind_memory` 必崩、`--async-publication` 第二轮缺 rollout 必崩、`v7l/v7m` 冷启动/重连断言崩溃及异步快照清理竞态。

---

## 5. 面向 `500~1,000+` 轮稳定爬坡的 `v8 / v9` 分阶段技术改造蓝图

> [!TIP]
> **工程设计铁律**：所有阶段均严格遵守“先清底层 Bug 再做算法消融、推理期模型保持 100% 纯原生 `StateActorCritic` 零启发式、绝不对 KDA 权重做 EMA 平均”三条红线。

```mermaid
flowchart LR
    P0["Phase 0: P0 逻辑硬伤清零 (实机对齐 + 环境防漏)"] --> P1["Phase 1: 纯优化器与联赛闭环修复 (v8-Core)"]
    P1 --> P2["Phase 2: 训练期无损增幅辅助机制 (v8-Belief/VRPO)"]
    P2 --> P3["Phase 3: 开放式疫苗陪练与 RTW 平滑迁移 (v9-League)"]
```

### Phase 0：无损修齐底层逻辑漏洞（零重训直接复测实机 `v7h_u100` 真实战力！）

在启动任何新 GPU 长训前，先在本地修复 [CODEBASE_LOGIC_AUDIT_20261203.md](file:///Users/Regenin/Code/rl_training/docs/CODEBASE_LOGIC_AUDIT_20261203.md) 中的 **`C2–C8`、`H1/H3/H8/H9/H12/H14/H18–H21`、`M2/M4/M8/M14`**：
- 修复实机客户端 `C4 + H18 + H19 + H20 + M14` 后，**不花 1 分钱训练算力，直接用现有 `v7h_pfsp_u100` 重打一轮 `1200+` 实机 16 局**，剥离客户端 Bug 造成的虚假掉分，测出当前纯模型真实的实机基准线！
- 修复训练端 `H14`（`reset_env` 塔复位）、`H3`（`-1e5` 掩码阈值与熵 `NaN` 保护）、`C2/C8`（缓存 `rebind_memory` 与分段监督恢复），确保长训地基 100% 干净。

### Phase 1：`v8-Core` —— 零模型结构改动，彻底打通优化器与联赛收敛闭环（最高 ROI，立即可跑）

在不改变任何检查点张量形状（100% 兼容 `v7h_u100` / `v3_u80` 直接热启动）的前提下，一次性修齐优化动力学：

1. **解锁锚点公式（NashPG + R-NaD 范式）**：
   - [ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/ppo.py#L83)：`factorized_anchor_kl(..., card_forward_weight=0.0)` 切换为 **100% 纯 Reverse KL**。
   - **可选 R-NaD 零和轨迹奖励注入**：将 $-\eta \log(\pi / \pi_{\text{mag}}) + \eta \log(\pi_{\text{opp}} / \pi_{\text{mag}})$（$\eta = 0.003$）叠加进轨迹 shaped reward，使 Critic 获得偏离风险远见。
   - **攀岩打岩钉硬切换（Gated Hard Magnet Copy）**：`--bc-anchor = u0_BC`（保留 20%~25% 对局做基本功考官），`--kl-anchor` 指向当前验证通过的最强纯冠军（如 `v7h_u100`，起点 `KL = 0.0`，逐帧 `per_frame_deadzone = 0.02`）。每 20 轮跑 320 局门控（`Panel A` 含 `bc_holdout` + `Hero64` + `Blind64`）：总分创新高且 `bc_holdout` 不退化时执行纯权重硬拷贝 $\pi_{\text{mag}} \leftarrow \pi_{\text{new}}$。
2. **升级层次化双裁剪代理目标（Decoupled Dual-Clip + Clip-Higher）**：
   在 [state_ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L972-L977) 中将联合 `ratio` 拆分为 7 维宏决策头与 576 维条件落点头独立裁剪：
   ```python
   def dual_asymmetric_ppo_loss(log_ratio, adv, eps_low=0.20, eps_high=0.28, dual_c=3.0):
       ratio = log_ratio.exp()
       unclipped = ratio * adv
       clipped = ratio.clamp(1.0 - eps_low, 1.0 + eps_high) * adv
       surr = torch.minimum(unclipped, clipped)
       # Ye et al. (AAAI 2020) Dual-Clip lower bound for negative advantages
       surr = torch.where(adv < 0, torch.maximum(surr, dual_c * adv), surr)
       return -surr.mean()
   ```
3. **大逻辑 Batch + Ataraxos 优势幅值过滤 + 双 $\lambda$ 解耦**：
   - `actor_effective_batch_size: 2048 -> 16384`（整波 ~100 局合并为 1~2 次高质量梯度步，显存 `+0 MB`）；
   - 在 `prepare_state_rollout_targets` 中：按 `opponent_role` 分桶归一化 Advantage；对 `action == 0`（`WAIT`）且 $|\hat{A}_t|$ 处于批内后 `60%` 的平庸等待帧置 `actor_mask = False`（保留 `critic_mask = True` 与 KDA 状态前向），直接提速 Actor 反向 **~2x** 并根治 `20:1` 等待帧 KL 冲刷；
   - 启用 `gae_lambda = 0.95`、`critic_gae_lambda = 0.99`；优化器设 `betas = (0.9, 0.99)`，主干 LR `1.0e-6`、顶层动作读出头（`slot_actor`, `wait_actor`, `wait_hand_gate`, `learned_placement`）LR `3.0e-6`。
4. **修复 PFSP 与对手池死锁**：
   - [league.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/opponents/league.py#L120)：`matchup_scores` 加 $n/(n+10)$ 贝叶斯收缩；历史采样 `50%` 走 `(1 - p)^2.5` 啃克星、`50%` 走 `p(1 - p)` 练势均力敌对手；`prune()` 永久保护 `ema_score` 最低的 4 个最强历史克星；入池解耦 `% 20`。
   - 实机与采样解码支持零先验 **`Min-p`（`min_p = 0.06 ~ 0.08`）** 对照验证。

---

### Phase 2：`v8-Belief & VRPO` —— 训练期特权引导与零方差价值升级（推理期 100% 保持原纯模型！）

当 Phase 1 跑通百轮稳定爬坡后，加入两项**只存在于训练图、导出 `actor_export.pt` 时零痕迹剥离**的强力加速器：

1. **Actor 训练期记牌/算费信念辅助头（Suphx / Ataraxos Auxiliary Belief Head）**：
   - 在训练包装层接收 Actor 的时序输出 `context_t`（`[B, T, 768]`），接一个仅训练期存在的两层头预测 `seg["enemy_priv"]` 中的**敌方真实圣水（0~10 分桶交叉熵）**与**敌方当前 4 张手牌（基于已见牌集合的多标签 BCE）**：
     $$\mathcal{L}_{\text{total\_actor}} = \mathcal{L}_{\text{PPO}} + \beta_{\text{mag}} \mathcal{L}_{\text{RevKL}} + 0.03 \, \mathcal{L}_{\text{belief}}(context_t, \text{enemy\_priv}_t)$$
   - 这相当于给 `StateTemporalCore` 的 KDA 矩阵提供了**每一帧都有标准答案的密集监督信号**，逼迫循环核在内部精确维护“对面刚交了滚木，未来 4 张牌内没有滚木，且对面只剩 2 费”的完美博弈状态表示！
2. **Critic 升级 7 维宏动作 Q-boosting（VRPO, *NeurIPS* 2026）+ HL-Gauss 分类价值损失（*ICML* 2024）**：
   - 将独立 `StateValueNetwork` 末尾线性头从输出 `1` 维改为输出 `7 × 51` 维（7 个宏动作各自对应 51 个高斯平滑回报分桶），同时把 `opponent_ema_score` 拼入 `privileged_encoder`；
   - 训练期用 HL-Gauss 交叉熵拟合回报分布，计算 GAE 时用精确解析期望 $V(s_t) = \sum_{m=0}^6 \pi^{\text{macro}}(m \mid h_t) Q(s_t, m)$ 消除 95% 等待帧与随机混策带来的采样方差底。

---

### Phase 3：`v9-League` —— 解决“高费掩码分母坍缩”与“同源家族防守盲区”

1. **两阶段无痛迁移 `reserve_to_wait = True`（兼取 `v7k` 的 `Blind64 = 65.6%` 破纪录泛化力与 `Panel A` 稳定性）**：
   - 吸取 `v7k` 半途硬开导致旧卡组短暂失调的教训：第 1 小步冻结 185M 主干与 `slot_actor`，仅放开 `wait_actor` 与 `wait_hand_gate`（共几千参数）用当前冠军自身的动作分布做 2 轮温度/偏置自校准蒸馏（使切换前后 `P(WAIT)` 均值零跳变）；第 2 小步再解冻全网进入正常 NashPG 自博弈——从根源上消灭“3 张高费卡手时仅剩的 2 费牌概率被动暴涨 3 倍”的 Softmax 分母病。
2. **周期性轻量疫苗陪练（ROA-Star Goal-Conditioned Exploiter）**：
   - 每隔 100~150 轮，从 `u0_BC` 或近期强快照分叉出一个仅跑 15~20 轮的轻量攻击手（100% 针对当前主模型 $\pi_{\text{champ}}$ 训练，寻找主模型在特定快攻/建筑卡组上的防守死角）；若该攻击手对主模型胜率突破 `58%`，立即将其冻结作为“疫苗”塞入主模型历史池，驱动主模型补齐人类天梯奇袭防线。

---

## 6. 长训健康度早期预警遥测指标（Early-Warning Telemetry）与实验纪律

> [!WARNING]
> 在不完全信息非传递博弈中，**绝对不能凭“对当前自博弈对手胜率上涨”或“Value Loss 下降”判定策略变强**！长训自动化监控必须同时盯住以下 6 个正交早警指标：

1. **分角色训练胜率差（Role Win-Rate Gap）**：监控 `anchor_win_rate`（对 `u0_BC`）与 `historical_pool_mean_ema_win_rate`。若 `current/recent` 胜率高但 `anchor_win_rate` 连续两段下滑超过 `3%`，说明正在发生非传递转圈遗忘。
2. **有效选择帧归一化熵（Support-Normalized Macro & Tile Entropy）**：按每帧实际合法槽位数 $\log |\mathcal{A}_{\text{legal}}(s)|$ 归一化后的 `card_entropy` 与 `tile_entropy`。若归一化宏熵跌破 `0.18`（过早确定性坍缩）或升破 `0.85`（分布散乱退化），立即告警。
3. **预激活 Logit 动态范围（`p99(|card_logits|)` 与 `p99(|tile_logits|)`）**：监控是否出现 `> 15.0` 的饱和漂移（决定是否开启 NeuRD Logit 限幅或微弱 `L2-Anchor`）。
4. **Critic 分桶解释方差（Per-Role Explained Variance）**：分别统计 `anchor`、`historical`、`current` 三桶上的 `EV`。健康长训应维持各桶 `EV >= 0.45`；若 `EV < 0.20`，必须先执行 Critic 追赶校准再允许磁铁锚点前移。
5. **高费核心牌憋费转化率与低费空放率**：统计 `>= 5` 费卡牌出牌占比、满费（`>= 9.9` 水）漏费秒数/局，以及 `2.0~3.5` 低圣水区间非交战态小法术触发率（直接对齐 Null's Royale 实机痛点）。
6. **固定 320 局三面板 + 跨代对称圆桌矩阵（Payoff Matrix Nash Rating）**：每隔 20 轮在完全一致的种子与解码器下运行 [evaluate_plan_b_checkpoint.py](file:///Users/Regenin/Code/rl_training/scripts/evaluate_plan_b_checkpoint.py)，将历代晋级磁铁组成 $M \times M$ 胜负矩阵求解 **Nash Averaging / Elo**，确保每一颗新“岩钉”在传递技能轴上真实上升。

---

## 7. 核心参考文献索引

1. **Pérolat, J. et al. (DeepMind, 2022)**. *Mastering the game of Stratego with model-free multiagent reinforcement learning (DeepNash / R-NaD)*. **Science**, 378(6623), 990–996.
2. **Sokota, S. et al. (2023)**. *A Unified Approach to Reinforcement Learning, Quantal Response Equilibria, and Two-Player Zero-Sum Games (Magnetic Mirror Descent)*. **ICLR 2023**.
3. **Rudolph, M., Lichtlé, N., Mohammadpour, S., Kolter, J. Z., Farina, G., Vinitsky, E., & Sokota, S. (2026)**. *Reevaluating Policy Gradient Methods for Imperfect-Information Games*. **ICLR 2026**.
4. **Sokota, S., Vinitsky, E., Farina, G. et al. (2026)**. *Scalable decision-making for games of imperfect information (Ataraxos)*. **Nature**, Oct 2026.
5. **Fan, Z., & Farina, G. (2026)**. *GAE Falls Short in Imperfect-Information Self-Play Reinforcement Learning (VRPO & Q-boosting)*. **NeurIPS 2026**.
6. **Vinyals, O. et al. (DeepMind, 2019)**. *Grandmaster level in StarCraft II using multi-agent reinforcement learning (AlphaStar: League, PFSP, UPGO)*. **Nature**, 575, 350–354.
7. **Berner, C. et al. (OpenAI, 2019)**. *Dota 2 with Large Scale Deep Reinforcement Learning (OpenAI Five)*. arXiv:1912.06680.
8. **McCandlish, S. et al. (OpenAI, 2018)**. *An Empirical Model of Large-Batch Training (Gradient Noise Scale)*. arXiv:1812.06162.
9. **Ye, D. et al. (Tencent AI Lab, 2020a)**. *Mastering Complex Control in MOBA Games with Deep Reinforcement Learning (Dual-Clip PPO)*. **AAAI 2020**.
10. **Ye, D. et al. (Tencent AI Lab, 2020b)**. *Towards Playing Full MOBA Games with Deep Reinforcement Learning (JueWu Multi-Head Value)*. **NeurIPS 2020**.
11. **Czarnecki, W. M., Gidel, G., Balduzzi, D. et al. (DeepMind, 2020)**. *Real World Games Look Like Spinning Tops*. **NeurIPS 2020**.
12. **Balduzzi, D. et al. (DeepMind, 2019)**. *Open-ended Learning in Symmetric Zero-sum Games (Rectified Nash)*. **ICML 2019**.
13. **Huang, R. et al. (2023)**. *A Robust and Opponent-Aware League Training Method for StarCraft II (ROA-Star)*. **NeurIPS 2023**.
14. **Hennes, D. et al. (DeepMind, 2020)**. *Neural Replicator Dynamics: Multiagent Learning via Hedging Policy Gradients (NeuRD)*. **ICML 2020**.
15. **Cobbe, K., Hilton, J., Klimov, O., & Schulman, J. (OpenAI, 2021)**. *Phasic Policy Gradient (PPG)*. **ICML 2021**.
16. **Farebrother, J., Kumar, A., Agarwal, R. et al. (DeepMind, 2024)**. *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL (HL-Gauss)*. **ICML 2024**.
17. **Baisero, A., & Amato, C. (2022)**. *Unbiased Asymmetric Reinforcement Learning under Partial Observability*. **AAMAS 2022**.
18. **Li, J. et al. (MSRA, 2020)**. *Suphx: Mastering Mahjong with Deep Reinforcement Learning (Oracle Guiding)*. arXiv:2003.13590.
19. **Dohare, S., Hernandez-Garcia, J. F., Lan, Q., Mahmood, A. R., & Sutton, R. S. (2024)**. *Loss of plasticity in deep continual learning*. **Nature**, 632, 768–774.
20. **Lyle, C. et al. (DeepMind, 2024)**. *Disentangling the Causes of Plasticity Loss in Neural Networks*. **JMLR / ICML 2024**.
21. **Kumar, S., Marklund, H., & Van Roy, B. (2023/2024)**. *Maintaining Plasticity in Continual Learning via Regenerative Regularization (L2-Init)*. arXiv:2308.11958.
22. **Yu, Q. et al. (2025)**. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale (Clip-Higher)*. arXiv:2503.14476.
23. **Nguyen, M. N. et al. (2025)**. *Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs*. **ICLR 2025 (Oral)**.
24. **Metelli, A. M. et al. (2020) & Biedenkapp, A. et al. (2021)**. *Control Frequency Adaptation via Action Persistence / TempoRL*. **ICML 2020 / ICML 2021**.
