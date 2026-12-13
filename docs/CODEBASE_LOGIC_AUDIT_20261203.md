# `cr_rl` 全代码库逻辑漏洞深度审计与独立复现总账（2026-12-03）

> **审计范围**：`src/cr_rl/{training, opponents, evaluation, models, envs, data, client, monitoring}` 及 `scripts/` 核心训练、评估、数据构建与实机控制入口  
> **审计方法**：4 路专职模块审计智能体（`ppo-core`、`selfplay-league`、`models-envs`、`client-live`）全文件逐行排查 + 1 路独立对抗核验智能体（`verifier`）对照 CrForge `16.635.3` Java/JSON 真值表与 `.venv/bin/python` 最小复现脚本逐条验真（仓库只读零改动）  
> **核验结论**：共确认 **47 个真实可达逻辑漏洞**（**8 Critical / 21 High / 14 Medium / 4 Low**），另明确驳回/修正 3 项误报并确认 3 组核心不变量健康无误。

---

## 核心发现摘要：直接解释“实机胜率偏低”与“部分辅助阶段失效”的六颗重磅炸弹

> [!IMPORTANT]
> 除了策略优化层面的 KL 锁死与小 Batch 噪声外，本次全量代码审计首次揭开了**离线 `200/320` 强模型在 Null's Royale 实机仅 `37.50%` 胜率**以及 **MCTS / KTO 离线强化效果反常**的底层硬伤：
> 1. **实机召唤塔别名映射错误（`C4`）**：`CannoneerTower` 与 `DaggerDuchessTower` 被映射到 5 血塔顶装饰物精灵（而非建筑本体），导致对阵火炮塔/飞刀塔时开局第 0 帧即误判双公主塔阵亡（虚报已拿 2 冠），且将敌方半场 74 个非法格标为合法，触发持续无效点击卡死！
> 2. **英雄技能释放后永久锁死整局出牌（`H18` + `M14`）**：`reconcile_ability` 强行要求技能前后 `unit_eid` 不变（变身类英雄或放完技能 400ms 内阵亡即永久挂起 15s 触发 `watchdog_triggered`，直接把整局剩余时间的合法出牌掩码全部清零！），且 `H_ABILITY` 填了普通巨人卡牌 ID（`535`）而非英雄巨人实体 ID（`543`），`E_ABILITY_TICKS` 永不清零无限暴涨。
> 3. **实机进化槽状态编码写反（`H19`）**：只要卡组带进化槽，`max(dc.evolution_count, need)` 从开局第 0 帧就把**每一次未充能普通出牌全部标成 `FORM_EVOLVED`（已进化形态）**！
> 4. **实机战争迷雾（Fog-of-War）4 处特征泄漏失配（`H20`）**：训练期 CrForge 对未受伤英雄/黑王/盾牌兵传 `E_HP = -1`，实机却传正血量；未亮牌投掷物传 `(0, 0, 0)` 左上角坐标而非 `(-1, -1, -1)`；地下矿工/钻机未置 `F_HIDDEN` 与 `E_ROW = -1`。
> 5. **训练环境 `reset_env` 跨局塔兵种泄漏（`H14`） + FP16 蓄力兵种“假死”截断（`H12`）**：`IndependentBattles.reset_env` 在 `towers=None` 时未重置回公主塔，上一局的厨师/火炮塔会静默泄漏污染后续普通对局；原生 FP16 下 `flags / 65535.0` 尾数舍入抹掉蓄力电磁炮/王子/黑王的最低位 `F_ALIVE`（模型眼里蓄力电车已死亡！）。
> 6. **MCTS 漏传 `enemy_priv` 与双倍潜势加分（`H8` + `M8`）、离线 KTO 在 `seat=1` 时敌我防御塔切反（`C7` + `H17`）**：50% 的实机复盘局里，我方每推掉敌方一座塔反而被 KTO 判定为“我方丢塔”施以最高负向惩罚！

---

## 一、Critical 级严重漏洞（8 项：直接导致崩溃、死锁、实机瘫痪或反向训练）

### C1. 多卡 DDP（`WORLD_SIZE > 1`）调用 `DistributedDataParallel.forward_state` 必崩 + 条件 `all_reduce` 死锁 + 梯度缩放失真
- **位置**：[state_ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L887)、[L914](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L914)、[L1155](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L1155)、[L1494-L1500](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L1494-L1500)、[L1530](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L1530)；[state_selfplay.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L1064-L1083)
- **触发机制**：`WORLD_SIZE > 1` 时 `_actor_opt_model` 被包装为 PyTorch `DistributedDataParallel`，但 `state_ppo.py` 直接调用自定义方法 `actor.forward_state(...)`（DDP 不代理非 `forward` 方法且会跳过 autograd reducer hook 注册），立即抛出 `AttributeError`。即便改走 `forward`，各 rank 独立构建的 `groups` 数量不等，在 `if actor_enabled and grp_samples > 0:` 内调用 `_rank_allreduce_scalars` 会造成 NCCL 永久死锁，且 `_optimizer_step` 按单卡局部样本数而非全局样本数缩放梯度。
- **修复建议**：统一经 `model(...)` 转发或在每次同步优化步对 `raw_model` 显式执行一次全局梯度与样本计数 `all_reduce`，对齐各 rank 步数并按全局样本总数归一化。

### C2. `full_episode_bptt` 模式下冻结对手缓存淘汰重载在第 1 步触发 `ValueError` 崩溃
- **位置**：[state_selfplay.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L1582-L1604)、[L1700-L1706](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L1700-L1706)、[L1975-L2000](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L1975-L2000)；[state_policy.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/models/state_policy.py#L74-L76)
- **触发机制**：当单波活跃冻结对手数超过 `rollout_opponent_cache_size`（例如 `_reset_match` 第 `1705-1706` 行用 `active_historical_keys` 覆盖了缓存上限保护）时，第 0 步加载 `H3` 会把 `H1`（`mdl_1`）逐出缓存，但 `wave_fmem[key_H1]` 缓存的 `next_mem.owner` 仍指向 `id(mdl_1)`。第 1 步从磁盘重载 `H1` 生成新实例 `mdl_2` 后，`wave_fmem` 命中 `else` 分支跳过了 `rebind_memory`，触发 `mdl_2._check_memory` 抛出 `ValueError("Memory belongs to a different policy or stale weight version")`。
- **修复建议**：在 `run_frozen_groups` 中若 `mem.owner != id(mdl)` 且 `mem.generation == mdl.memory_generation`，调用 `rebind_memory(mem, mdl)`；并在 `_reset_match` 中对 `active_historical_keys` 与 `other_active` 求交集。

### C3. `BoundedAsyncPublisher`（`--async-publication` 默认 `checksum=True`）在未每轮保存 Rollout 时第 2 次发布必崩
- **位置**：[async_publication.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/async_publication.py#L38-L46)、[L108-L114](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/async_publication.py#L108-L114)；[incremental_backup.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/incremental_backup.py#L62-L71)
- **触发机制**：默认 `--rollout-save-interval 0` 下，第 1 次发布生成 `.publication_receipts.json` 写回本地目录；第 2 次发布因 `receipt.exists() == True`，第 `41-46` 行无条件硬链接不存在的 `rollouts/rollout_{update:06d}.npz`，直接抛 `FileNotFoundError`。
- **修复建议**：仅当 `.npz` 或 `.npz.json` 实际存在时才纳入快照与增量校验（若只存在其一仍严格报错）；创建快照目录前先清理上次异常中断残留的同名临时目录。

### C4. 实机 `NULLS_OOD_ALIASES` 将火炮塔/飞刀塔映射为 5 血塔顶装饰物精灵而非建筑本体
- **位置**：[run_nulls_policy.py](file:///Users/Regenin/Code/rl_training/scripts/run_nulls_policy.py#L48-L49)；[schema_adapter.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/schema_adapter.py#L41-L56)、[L440-L445](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/schema_adapter.py#L440-L445)、[L674-L690](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/schema_adapter.py#L674-L690)；[outcome.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/outcome.py#L53-L68)
- **触发机制**：在 CrForge `16.635.3` 数据表中，真正的召唤公主塔建筑是 `Cannoneer (260)` 与 `DaggerDuchess (287)`（含 `11×21` 禁放区），而 `TowerCannoneer (1327)` 与 `TowerKnifeThrower (1328)` 是 5 滴血、无建筑属性、无禁放区的视觉挂件！当前别名映射导致每逢火炮塔或飞刀塔对局：(1) 开局第 0 帧双公主塔被当成普通小兵，`H_TOWERS` 血量归零、`H_CROWNS` 幻觉已拿 2 冠；(2) 敌方半场 74 个非法禁放格从开局就被标为可下牌，点击即被服务端静默丢弃并卡死 `PendingPlay`；(3) 无 OCR 时终局胜负器把 `0-1` 败局反判为 `2-1` 胜局！
- **修复建议**：将 `'CannoneerTower': 'Cannoneer'`、`'DaggerDuchessTower': 'DaggerDuchess'` 写入别名表，并将 `TowerPrincess`、`TowerCannoneer`、`TowerKnifeThrower`、`Chef` 加入 `_IGNORED_VISUAL_ENTITIES`。

### C5. 实机 `build_legal_mask` 对镜像卡（`Mirror`）误用静态 `1` 费成本，且轮转时覆盖 `_last_played_card`
- **位置**：[deploy_mask.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/deploy_mask.py#L490-L495)；[schema_adapter.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/schema_adapter.py#L539-L549)
- **触发机制**：`Mirror` 在内存表中的静态 `hand_costs[slot]` 恒为 `1`。虽然 `resolve_play_card("Mirror", last_card_name="Giant")` 正确返回 `6` 费，但 `deploy_mask.py:493` 优先取 `hand_costs[slot] > 0` 得到 `1` 费，导致在 2~5 费时把不可负担的镜像巨人全图 218 个格标为合法，触发服务端拒收与 15 秒锁死；同时 `_track_hand_and_mirror` 把 `"Mirror"` 自身写进 `_last_played_card` 破坏后续解析。
- **修复建议**：当 `card.mirror == True` 时强制使用动态解析出的 `default_cost`（并同步写入 `H_HAND_COST`），更新 `_last_played_card` 时跳过镜像牌本身。

### C6. 实机录制加载器拒绝所有 `'confirmed_late'` 对局，且 `as_ppo_segment` 将被否决的空放法术当作已执行动作训练
- **位置**：[rl_recording.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/rl_recording.py#L325-L328)、[L335-L360](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/rl_recording.py#L335-L360)；[run_nulls_policy.py](file:///Users/Regenin/Code/rl_training/scripts/run_nulls_policy.py#L404-L411)
- **触发机制**：(1) 实机开启 `hold_on_late=True` 时，偶发 `>2s` 网络抖动确认会产生 `status='confirmed_late'`，但 `load_episode` 只接受 `'confirmed'` 导致整局数据报废；(2) 当 `spell_has_target` 将空草地法术否决改为执行 `WAIT(0)` 时，`policy_loss_mask` 未剔除该帧，`as_ppo_segment` 仍把未执行的 `proposed_action`（空放法术）送进 PPO，一旦 `WAIT` 赢下后续团战就会反向强化空放法术！
- **修复建议**：接受 `('confirmed', 'confirmed_late')`，并在 `load_episode` 中令 `policy_loss_mask &= ~spell_vetoed_arr`。

### C7. 离线 KTO 训练脚本在 `own_seat == 1`（50% 实机对局）时切反敌我防御塔，重罚我方推塔好棋
- **位置**：[train_live_offline_kto.py](file:///Users/Regenin/Code/rl_training/scripts/train_live_offline_kto.py#L133-L139)、[L247-L269](file:///Users/Regenin/Code/rl_training/scripts/train_live_offline_kto.py#L247-L269)
- **触发机制**：`SchemaV4` 中的 `H_TOWERS` **始终是自视角优先排列**（`thp[0:6]` 永远是我方塔，`thp[6:12]` 永远是敌方塔，且偶奇位交错存 `[cur_hp, max_hp]`）。但 `_extract_tower_drop_ticks` 写了 `own_slice = thp[0:6] if own_seat == 0 else thp[6:12]`：导致每当 `own_seat == 1` 时，我方每打爆敌方一座公主塔，脚本就误判为“我方丢塔”，给前 20 秒我方推塔功臣动作打满负向 KTO 权重！
- **修复建议**：无视 `own_seat` 固定读取 `thp[0:6:2]`（仅取当前血量偶数槽），跨局 tick 回退时重置 `prev_own_alive`。

### C8. `run_g4_v7m_sharp.py` 与 `run_g4_v7l_polish.py` 冷启动与 Colab 重连必抛 `ValueError` 崩溃
- **位置**：[run_g4_v7m_sharp.py](file:///Users/Regenin/Code/rl_training/scripts/run_g4_v7m_sharp.py#L68-L74)、[L185-L186](file:///Users/Regenin/Code/rl_training/scripts/run_g4_v7m_sharp.py#L185-L186)、[L300-L309](file:///Users/Regenin/Code/rl_training/scripts/run_g4_v7m_sharp.py#L300-L309)；[run_g4_v7l_polish.py](file:///Users/Regenin/Code/rl_training/scripts/run_g4_v7l_polish.py#L185-L186)、[L300-L309](file:///Users/Regenin/Code/rl_training/scripts/run_g4_v7l_polish.py#L300-L309)
- **触发机制**：`bootstrap_v7d_from_v3_u80()` 初始化生成 `updates = 80` 的权重，随后首个 `target` 为 `124`（`v7m`）或 `112`（`v7l`），立即被 `run_block` 的 `if not target - 20 <= current < target:` 拦截抛 `ValueError`；且 `_safe_publish` 从未在 `DRIVE` 根目录写 `latest.json`，导致重连恢复永远退回 `u=80` 再次崩溃。
- **修复建议**：补齐从 `100` 起步的 ≤20 轮分段目标（或首段放宽跨度检查），在 `v7l` 中启用 `<= max_target` 过滤，并在每段完成后调用 `publish_snapshot(RUN, DRIVE, target)` 落盘 `latest.json`。

---

## 二、High 级高危逻辑漏洞（21 项：静默腐蚀梯度、数值 NaN、状态泄漏与机制失效）

1. **H1. `reference_kl_coef == 0.0` 时分解式 KL 早停与自适应学习率完全失效**（[state_ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L784-L786)、[L1238](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L1238)、[L1502-L1520](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L1502-L1520)）：只要设 `reference_kl_coef=0`，`ref_cache_per_seg` 与 `need_inline_behavior` 全为 `False`，`card_kl` 与 `tile_kl` 恒等于 `0.0`——不仅早停形同虚设，`AdaptiveActorLearningRate` 还会误判 KL 极小而每两轮把学习率乘 `1.25x` 一路顶到上限。
2. **H2. 双卡分片 FP16 更新在主卡微批 0 有效行时因 `GradScaler._scale is None` 触发 `AssertionError`**（[state_ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L1305)、[L1367](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L1367)、[L1739](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L1739)）：主卡未调用 `scaler.scale()` 时 `_scale` 为 `None`，副卡回传梯度后 `_optimizer_step` 调用 `scaler.unscale_` 直接断言崩溃。应在优化入口用零张量预初始化 `scaler.scale(torch.zeros((), device=device))`。
3. **H3. `ppo.py` 中 `-1e20` 合法性阈值漏判 `-1e9` 掩码（引发 $10^8$ KL 尖峰）及 `-inf` 槽位 `NaN` 梯度**（[ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/ppo.py#L22-L44)、[L60](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/ppo.py#L60)、[L99-L122](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/ppo.py#L99-L122)、[L215](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/ppo.py#L215)）：`_joint_log_probs` 用 `-1e9` 掩码非法动作，而 `-1e9 > -1e20` 恒为真，导致 `ppo.py` 将非法动作误判为合法；`factorized_entropy` 缺少全 `-inf` 槽位 `safe_tiles` 保护产生 `NaN` 梯度；`ppo_loss_with_reference` 产生 `0.0 * (-inf) = NaN`。统一改为 `-1e5` 阈值并补齐 `torch.where` 掩护。
4. **H4. `FP32MasterAdamW` 检查点丢失主权重且在 `amp_scaler` 下注入 `128x` 未反缩放梯度**（[fp16.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/fp16.py#L49-L78)、[separate.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/separate.py#L78-L93)）：`state_dict()` 未保存 `master_parameters`，且 `_optimizer_step` 对 `FP32MasterAdamW` 跳过了 `scaler.unscale_`，把放大 128 倍的梯度直接喂给 AdamW。
5. **H5. `AdaptiveActorLearningRate` 在溢出/少样本时吞掉 `kl_rejected` 降速信号，且恢复时静默篡改 `--resume-actor-learning-rate`**（[adaptive_kl.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/adaptive_kl.py#L125-L134)、[L227-L260](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/adaptive_kl.py#L227-L260)）：`finish_update` 把 `amp_overflow` 与 `not enough` 排在 `rejected_groups` 之前判断；自动恢复时未检查 `allow_bound_override` 导致显式指定的小学习率被强行抬回旧下界 `2.5e-6`。
6. **H6. 连续自博弈 `keep_aux_prefix` 漏判 `_lookahead_distill_due(next_update)` 提前删光 `prefix_raw`**（[state_selfplay.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L2794-L2801)）：导致中后盘跨轮片段被 `select_awbc_probes` 全部丢弃，前瞻蒸馏跳过或信任域探针严重偏向开局前几秒。
7. **H7. 无种子历史池从头开训时 `--history-validation-min-score` 永久死锁**（[state_selfplay.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L3584-L3585)、[L4206-L4210](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L4206-L4210)）：池中无 `historical` 对手时 `_run_validation` 不生成 `"history"` 面板，`_history_validation_score` 永远返回 `None`，导致整场训练 0 历史快照能入池。
8. **H8. MCTS 前瞻搜索叶节点评估 `_eval_critic_sequence_leaf` 漏传 `enemy_priv=None`**（[test_time_search.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/test_time_search.py#L1372)）：全知 Critic 在 `privileged_dropout=0.0` 下 100% 依赖 `priv_delta` 偏置与敌方手牌/圣水特征，叶节点传 `None` 造成严重分布偏移且看不见不同搜索分支消耗敌方圣水的价值差异。
9. **H9. 异步发布器 `shutil.rmtree` 与主线程 `prune_local_opponents` 并发竞态崩溃 + 误删 `best_val` 依赖对手文件**（[persistence.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/persistence.py#L220-L251)、[async_publication.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/async_publication.py#L106)）：遍历 `.publication_snapshots` 未捕获并发删除 `FileNotFoundError`，且未扫描保护 `opponent_pool_best_val.json` 与 `validation/` 目录引用的对手权重。
10. **H10. 残局回放启动（`replay_starts`）在 `cut_step` 接管前提前结束的对局污染 PFSP 胜率与局数统计**（[state_selfplay.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L2658-L2706)、[replay_starts.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/replay_starts.py#L326)）：因硬编码公主塔与等级抖动，人类回放前缀偶发在接管前提前三冠结束，Learner 零出牌却被记入 `pool.record` 与 `deck_vs_bc`。
11. **H11. `CrForgeObservationAdapter` 将未归一化原始卡牌 ID（最高 `1465.0`）、实体 ID 与错误码直接注入连续 `header` 线性层，且 `unit > 0` 漏掉 `E_ID == 0` 实体**（[observations.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/data/observations.py#L141)、[L158-L171](file:///Users/Regenin/Code/rl_training/src/cr_rl/data/observations.py#L158-L171)）：`unit >= 0` 可立即原地修复；其余 `queue`、`enemy_play_cast` 嵌入化建议挂在 `representation_version >= 3` 下以兼容现有 v3 权重。
12. **H12. 原生 FP16 权重下 `encode_frames` 提前转 `float16` 截断 12 位 `flags`，把所有蓄力兵种标成死亡（`F_ALIVE: 1 -> 0`）**（[policy.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/models/policy.py#L338-L340)）：当 `F_CHARGED = 2048` 置位（蓄力电车/王子/黑王/攻城槌）时，`flags / 65535.0` 在 FP16 下最小精度间隔为 `2/65536`，所有奇数掩码被舍入为偶数抹掉第 0 位 `F_ALIVE`！应对 `float16` 与 `bfloat16` 同样保持 FP32 进入 `_encode_frames`。
13. **H13. `ElixirHoldingPrior` 用 `hp > 0` 而非 `F_ALIVE` 检测敌军威胁，把未受伤英雄/黑王/地下矿工（`E_HP == -1`）当死人**（[holding_prior.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/models/holding_prior.py#L36)、[L102](file:///Users/Regenin/Code/rl_training/src/cr_rl/models/holding_prior.py#L102)）。
14. **H14. `IndependentBattles.reset_env` 在 `towers=None` 时未重置回公主塔导致跨局兵种塔泄漏 + `CrForgeVector(independent=True).reset()` 维度崩溃**（[crforge.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/envs/crforge.py#L188-L203)、[L335-L343](file:///Users/Regenin/Code/rl_training/src/cr_rl/envs/crforge.py#L335-L343)）：在 `1,264` 卡组混训中，上一局厨师/火炮/飞刀塔会泄漏给后续未显式传 `towers` 的对局！
15. **H15. `train_state_bc.py` 在 `--episode-batch-size > 1` 轮末检查点 `--resume` 必抛 `ValueError`，且非 768 维模型 `--init-from-bc` 静默丢弃全部动作读出头**（[train_state_bc.py](file:///Users/Regenin/Code/rl_training/scripts/train_state_bc.py#L682-L710)、[L1287-L1288](file:///Users/Regenin/Code/rl_training/scripts/train_state_bc.py#L1287-L1288)）。
16. **H16. `build_live_replay_starts.py` 将断线 `"unknown"` / 平局标为 `"live_win"` 正样本、未过滤国王塔质心假法术落点，且在 `reset` 之后才调 `set_hand_order` 导致起手牌序失效**（[build_live_replay_starts.py](file:///Users/Regenin/Code/rl_training/scripts/build_live_replay_starts.py#L295-L307)、[L489](file:///Users/Regenin/Code/rl_training/scripts/build_live_replay_starts.py#L489)、[L692-L694](file:///Users/Regenin/Code/rl_training/scripts/build_live_replay_starts.py#L692-L694)）。
17. **H17. `train_live_offline_kto.py` 对概率先 `clamp(1e-6)` 再取 `log` 导致高等待帧梯度归零并反向推高 `P(WAIT)`，且 FP16 无 `GradScaler` 易溢出成 `NaN`**（[train_live_offline_kto.py](file:///Users/Regenin/Code/rl_training/scripts/train_live_offline_kto.py#L372)、[L398](file:///Users/Regenin/Code/rl_training/scripts/train_live_offline_kto.py#L398)、[L462](file:///Users/Regenin/Code/rl_training/scripts/train_live_offline_kto.py#L462)）。
18. **H18. 实机 `reconcile_ability` 要求 `unit_eid` 不变，英雄变身或放技能后阵亡即触发 15 秒 `watchdog_unresolved` 锁死整局后续全部出牌**（[live_control.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/live_control.py#L62-L75)、[run_nulls_policy.py](file:///Users/Regenin/Code/rl_training/scripts/run_nulls_policy.py#L420-L427)、[L476-L479](file:///Users/Regenin/Code/rl_training/scripts/run_nulls_policy.py#L476-L479)）。
19. **H19. 实机 `_fill_deck_and_form_headers` 中 `max(dc.evolution_count, need)` 将所有带进化槽卡牌从第 0 帧起每次未充能出牌全部标为 `FORM_EVOLVED`**（[schema_adapter.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/schema_adapter.py#L584-L616)）。
20. **H20. 实机战争迷雾与 CrForge 四处不一致：泄漏未受伤英雄/盾牌兵正血量、泄漏 `STATE_WAITING_TO_DEPLOY(11)` 兵群、泄漏地下兵种 ID/速度且漏置 `F_HIDDEN`、未亮牌投掷物坐标写 `(0, 0, 0)` 而非 `(-1, -1, -1)`**（[schema_adapter.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/schema_adapter.py#L653-L672)、[L985-L989](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/schema_adapter.py#L985-L989)、[L1145-L1171](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/schema_adapter.py#L1145-L1171)）。
21. **H21. 实机 `DeployCatalog` 无法处理可变费卡 `MergeMaiden`，且 `action_selection.py` 在法术否决后丢弃高概率英雄技能、将滚筒 `BarbLog` 误当圆形斩杀法术、对 `E_HP == -1` 满血英雄拒放法术**（[deploy_mask.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/deploy_mask.py#L259-L297)、[action_selection.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/action_selection.py#L12-L41)、[L609-L665](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/action_selection.py#L609-L665)）。

---

## 三、Medium 级中等漏洞（14 项）与 Low 级边界隐患（4 项）

| 编号 | 级别 | 文件与行号 | 漏洞简述与修复要点 |
| :---: | :---: | :--- | :--- |
| **M1** | Med | [state_ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L538-L603) | `critic_warmup` 第 `600` 行覆盖 `critic_loss_mask` 误训人类前缀；`t_len == 0` 崩 `compute_gae`；`complete_episode_returns` 忽略可变 `step_ticks`。 |
| **M2** | Med | [rewards.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/rewards.py#L131-L160) | `overflow` 漏水惩罚未扣减 `elixir_reserved`（下牌后 ~1s 部署延迟强制等待期白挨两次负惩罚！）；`paired` 维度启发式在长度 2 片段上误判。 |
| **M3** | Med | [army_elixir.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/army_elixir.py#L261-L283) | `NativeArmyElixir.poll` 在 `allow_variants` 之前无条件跳过 `Mirror` 出牌，给 1,264 池中的 5 套镜像卡组强扣 `-4.8 ~ -7.3` 费虚假负奖励。 |
| **M4** | Med | [state_ppo.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L449-L492)、[L1404](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_ppo.py#L1404) | 多线程并发前向缺少 `try...finally: thread.join()`；`evaluate_critic_segments` 用 `.data.copy_` 未调 `mark_weights_updated()` 导致 `peer_critic` 复用陈旧 KDA 融合投影缓存。 |
| **M5** | Med | [train_live_offline_kto.py](file:///Users/Regenin/Code/rl_training/scripts/train_live_offline_kto.py#L313)、[L386](file:///Users/Regenin/Code/rl_training/scripts/train_live_offline_kto.py#L386) | 正样本 `WAIT` 帧乘 `0.45` 降权后仍除以未折算的 `total_pos_w`，使正样本有效权重缩水一半并偏向快攻局。 |
| **M6** | Med | [diversity.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/opponents/diversity.py#L274-L288) | 按 `(generation, policy_id)` 而非本轮 `order_key` 排序，混入 `gen=2080` 外部种子时突破池容量上限抛 `RuntimeError`。 |
| **M7** | Med | [evaluate_state_policy.py](file:///Users/Regenin/Code/rl_training/scripts/evaluate_state_policy.py#L124-L138)、[L236](file:///Users/Regenin/Code/rl_training/scripts/evaluate_state_policy.py#L236) | 未开 `--batch-eval` 时 `PolicyStream` 静默丢弃 `tile_temperature` 且使用与 `BatchedPolicyStream` 不一致的随机数流。 |
| **M8** | Med | [test_time_search.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/test_time_search.py#L48)、[L2092-L2093](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/test_time_search.py#L2092-L2093)、[L2486-L2487](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/test_time_search.py#L2486-L2487) | 无 Critic 前瞻搜索叶节点**重复累加两次** `leaf_potential - root_pots`（`2x` 权重 Bug），且硬编码 `gamma=0.9995` 未跟随训练器 `self.gamma`。 |
| **M9** | Med | [test_time_search.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/test_time_search.py#L254)、[L998](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/test_time_search.py#L998)；[action_selection.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/action_selection.py#L687) | `near_full >= 9.5` 判定未减去已预留的 `elixir_reserved`，刚点下一张高费牌后的 1 秒延迟内误触发防漏水强行连下第二张牌。 |
| **M10** | Med | [test_time_search.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/test_time_search.py#L1450)、[macro_card_search.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/macro_card_search.py#L276) | 前缀重放回退路径与 `MacroCardSearch` 忽略卡组专属塔类型 `towers`（恒重置为普通公主塔）。 |
| **M11** | Med | [rollout_frame_graph.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/models/rollout_frame_graph.py#L30-L46) | 在 `inference_mode` 捕获静态张量后切 `no_grad` 触发 `RuntimeError`，且 `graph.replay()` 缺少设备上下文在副卡报错。 |
| **M12** | Med | [state_policy.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/models/state_policy.py#L920-L926) | `privileged_dropout > 0` 时对整块残差乘 `1/(1-p)` 导致训练与 `eval()` 全知目标幅度失配，且跨 TBPTT 分块随机跳变。 |
| **M13** | Med | [incremental_frames.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/models/incremental_frames.py#L110-L150) | `preview=True` 编码请求直接覆写环形缓存槽位，污染后续真实帧特征。 |
| **M14** | Med | [nulls_reader.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/nulls_reader.py#L1169)、[schema_adapter.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/schema_adapter.py#L817-L845)、[tensorboard_bridge.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/monitoring/tensorboard_bridge.py#L132-L138) | `/proc/pid/mem` 撕裂读极端值溢出 FP16、预取偏移错写 `dp` 污染 `_card_costs=0`、`H_ABILITY` 填普通巨人 ID 而非 `GiantHero` 且 `_ability_ran_tick` 永不清零、`tensorboard_bridge` 急切求值 `row["update"]` 抛 `KeyError`。 |
| **L1** | Low | [state_selfplay.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L1705)、[role_sampling.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/opponents/role_sampling.py#L71) | `historical_cohort_size == 1` 轮换排空期空集合 `set()` 被 `bool()` 判假导致约束失效。 |
| **L2** | Low | [state_selfplay.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L1394-L1413)、[L2955](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/state_selfplay.py#L2955) | `--resume` 仅恢复 `SnapshotAdmission.last_admitted_samples` 丢失累计局数，`--no-role-league` 写入永不采样的 `"main"` 快照。 |
| **L3** | Low | [advantages.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/training/advantages.py#L32)、[state_policy.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/models/state_policy.py#L1020) | `compute_gae` 缺 `values.shape` 校验、`rebind_memory` 在 `inference_mode` 下克隆张量及 `clone_memory(trim_gqa=True)` 上界未收缩。 |
| **L4** | Low | [schema_adapter.py](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/schema_adapter.py#L201)、[L1268](file:///Users/Regenin/Code/rl_training/src/cr_rl/client/schema_adapter.py#L1268) | `crforge_header_parity` 默认值仍为 `False`（脚本未显式传参时产生 `H_FULL_BAR_MS` 失配），`_adjust_level` 上限钳在 `15` 未含镜像/厨师 `16` 级。 |

---

## 四、经独立复现明确驳回的误报与已验证健康的底层不变量

1. **已驳回误报**：
   - `evaluate_state_policy.py:237` 中 `logp.float().exp()` 在真实 v2/v3 模型上采样非法动作的指控**不成立**：因为 `_joint_log_probs` 已在 FP32 末尾执行 `.masked_fill(~legal, -1e9)`，IEEE-754 FP32 下 `exp(-1e9) == 0.0` 精确下溢归零。
   - `observations.py` 头部未缩放字段不可直接在现有 v3 检查点上原地改除数（否则会破坏已训 `Linear(224, entity_dim)` 权重校准），仅 `unit >= 0` 可原地无损修复，其余头部重编码须通过 `representation_version >= 3` 版本化演进。
2. **已验证 100% 健康的底层核心模块**：
   - **时间截断（Truncation）与真实终局（Termination）的潜势伸缩与 GAE 自举**：`state_selfplay.py`、`rewards.py` 与 `advantages.py` 对超时截断保留末帧潜势自举、对真实终局清零下一潜势，严格满足 Ng et al. (1999) 势函数策略不变性定理。
   - **Triton KDA / GQA 自定义算子数值精度**：`kda_triton.py` 与 `gqa_triton.py` 同 PyTorch FP32 参考实现的因果掩码、步幅与输出完全一致。
   - **Sim-to-Live 棋盘镜像坐标与塔血缩放**：`to_seat_x/y`、奇偶占地建筑中心对齐、`adb_actions.py` 双线性触控投影与 `256/409` 锦标赛 11 级塔血缩放均与 CrForge `16.635.3` Java 源码逐位吻合。
