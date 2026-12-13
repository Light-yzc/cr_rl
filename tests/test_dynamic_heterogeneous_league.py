from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import torch

from cr_rl.checkpoint_io import load_checkpoint, save_safetensors_checkpoint
from cr_rl.client.schema_v4 import SchemaV4 as S
from cr_rl.models.actor_downsizing import (
    MID_125M_TEMPORAL,
    build_downsized_actor,
    export_actor_checkpoint,
    graft_downsized_actor_into_ppo_checkpoint,
)
from cr_rl.models.learned_placement import PlacementAdapter, definition_for
from cr_rl.models.policy import ModelConfig, spatial_features
from cr_rl.models.state_policy import (
    StateActorCritic,
    StateValueNetwork,
    state_model_from_checkpoint,
)
from cr_rl.models.state_temporal import StateTemporalConfig
from cr_rl.opponents.league import OpponentEntry, OpponentPool
from cr_rl.opponents.role_sampling import RoleMixture
from cr_rl.training.tactical_rnd import (
    TACTICAL_RND_DIM,
    TacticalRNDModule,
    compute_scheduled_rnd_ratio,
    extract_tactical_rnd_features,
    summarize_tactical_state_coverage,
)


def _make_teacher_ckpt() -> dict:
    cfg = ModelConfig(
        entity_layers=4,
        entity_dim=256,
        entity_heads=8,
        temporal_layers=8,
        temporal_dim=1280,
        temporal_heads=20,
        context_len=128,
        max_entities=64,
        header_dim=224,
        entity_feature_dim=34,
        action_count=2307,
        vocab_size=1466,
        tile_query_residual=True,
        tile_head_fp32=True,
        spatial_fourier=True,
        representation_version=2,
        entity_pooling="dynamic4",
        entity_fields=(
            "id", "kind", "side", "row", "x", "y", "hp", "max_hp", "shield", "state", "flags", "level",
            "dx", "dy", "target", "target_x", "target_y", "deploy_ms", "attack_ms", "load_ms",
            "speed_percent", "hit_speed_percent", "buff_count", "buff_0", "buff_ms_0", "buff_1",
            "buff_ms_1", "buff_2", "buff_ms_2", "aim_x", "aim_y", "time_left_ms", "radius", "ability_ticks",
        ),
        header_fields=("tick", "result", "elixir") + tuple(f"h_{i}" for i in range(221)),
    )
    t_cfg = StateTemporalConfig(
        width=1280,
        heads=20,
        kv_heads=5,
        head_dim=64,
        pattern=("kda", "kda", "kda", "gqa") * 2,
    )
    teacher = StateActorCritic(cfg, t_cfg, decision_ticks=8)
    grid = torch.arange(576)
    xy = torch.stack(((grid % 18 + 0.5) / 18.0, (grid // 18 + 0.5) / 32.0), -1)
    teacher.tile_grid_features = spatial_features(xy, cfg.entity_dim)
    pdef = definition_for(teacher, "card_prior_cnn_001", cnn_channels=64, alpha=0.01, temperature=1.0)
    teacher.add_module("learned_placement", PlacementAdapter(teacher, pdef))
    teacher.learned_placement_definition = pdef
    return export_actor_checkpoint(teacher, updates=2084)


def test_mid_125m_architecture_transplant_and_ppo_grafting():
    t_ckpt = _make_teacher_ckpt()
    t_mod = state_model_from_checkpoint(t_ckpt, device="cpu").eval()

    mid_mod, mid_stats = build_downsized_actor(t_ckpt, tier="mid_125m", device="cpu")
    assert 120_000_000 <= mid_stats["total_params"] <= 132_000_000
    assert mid_mod.temporal_cfg == MID_125M_TEMPORAL
    assert mid_mod.cfg.temporal_layers == 8
    assert mid_mod.cfg.temporal_dim == 1024

    for k, v in mid_mod.state_dict().items():
        if k.startswith("frame."):
            assert torch.equal(v, t_mod.state_dict()[k]), f"Entity tensor not transplanted: {k}"

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mid125.safetensors"
        save_safetensors_checkpoint(export_actor_checkpoint(mid_mod, updates=2084), p)
        reloaded = state_model_from_checkpoint(load_checkpoint(p, map_location="cpu"), device="cpu").eval()
        assert sum(x.numel() for x in reloaded.parameters()) == mid_stats["total_params"]

        fake_ppo = dict(t_ckpt, critic={"dummy": torch.ones(4)}, optimizer={"stale": 1})
        grafted = graft_downsized_actor_into_ppo_checkpoint(fake_ppo, reloaded)
        assert grafted["temporal_config"]["width"] == 1024
        assert grafted["optimizer"] is None
        assert torch.equal(grafted["critic"]["dummy"], torch.ones(4))


def test_sparse_placement_parity_and_critic_gc_flag():
    t_ckpt = _make_teacher_ckpt()
    mod = state_model_from_checkpoint(t_ckpt, device="cpu").eval()
    lp: PlacementAdapter = mod.learned_placement  # type: ignore[assignment]

    bsz = 16
    g = torch.randn(bsz, mod.cfg.temporal_dim)
    ent = torch.randn(bsz, 64, mod.cfg.entity_dim)
    emask = torch.ones(bsz, 64, dtype=torch.bool)
    emask[:, 12:] = False
    xy = torch.rand(bsz, 64, 2)
    h = torch.zeros(bsz, 224, dtype=torch.long)
    h[:, 116:120] = torch.tensor([10, 25, 42, 77])

    # Only 2 out of 16 frames are PLAY frames (87.5% WAIT sparsity, matching production ~84% WAIT)
    mask = torch.zeros(bsz, 2307, dtype=torch.bool)
    mask[:, 0] = True
    mask[3, 1 + 0 * 576 : 1 + 0 * 576 + 40] = True
    mask[11, 1 + 2 * 576 : 1 + 2 * 576 + 60] = True
    mask[11, 1 + 3 * 576 : 1 + 3 * 576 + 20] = True

    # Compare sparse unique-row SpatialResidual against dense all-row projection (with non-zero output conv)
    sr = lp.decoder.spatial
    with torch.no_grad():
        sr.output.weight.normal_(0.0, 0.25)
        sr.output.bias.fill_(0.1)
    card_feat = torch.randn(bsz, 4, mod.cfg.entity_dim)
    legal_slots = mask[:, 1:2305].reshape(bsz, 4, 576).any(dim=-1)
    sparse_out = sr.legal_residual_logits(g, ent, emask, card_feat, xy, legal_slots)
    dense_out = torch.stack(
        [sr.residual_logits(g, ent, emask, card_feat, torch.full((bsz,), s, dtype=torch.long), xy) for s in range(4)],
        dim=1,
    ) * legal_slots.unsqueeze(-1).float()
    assert torch.allclose(sparse_out, dense_out, atol=5e-5, rtol=1e-4)

    # Verify StateValueNetwork.set_unfreeze_top_backbone_for_multi_head honors gradient_checkpointing=False
    critic = StateValueNetwork(
        mod.cfg,
        mod.temporal_cfg,
        decision_ticks=8,
    )
    critic.gradient_checkpointing = False
    critic.set_unfreeze_top_backbone_for_multi_head(top_temporal_layers=4, gradient_checkpointing=False)
    assert critic.gradient_checkpointing is False
    critic.set_unfreeze_top_backbone_for_multi_head(top_temporal_layers=4, gradient_checkpointing=True)
    assert critic.gradient_checkpointing is True

    # Also test `forward_state` vs `forward_state_compact` forward + backward gradient parity!
    import copy
    import torch.nn.functional as F
    sml_mod, _ = build_downsized_actor(t_ckpt, tier="small_17m", device="cpu")
    mod_a = sml_mod.train()
    mod_b = copy.deepcopy(mod_a).train()
    B, T = 2, 8
    h_in = torch.zeros((B, T, mod_a.cfg.header_dim), dtype=torch.float32)
    e_in = torch.randn((B, T, 12, mod_a.cfg.entity_feature_dim)) * 0.2
    em_in = torch.ones((B, T, 12), dtype=torch.bool)
    leg_in = torch.zeros((B, T, mod_a.cfg.action_count), dtype=torch.bool)
    leg_in[:, :, 0] = True
    leg_in[:, ::4, 1:41] = True
    hand_in = torch.tensor([12, 27, 45, 88], dtype=torch.long).view(1, 1, 4).expand(B, T, 4).contiguous()
    tm_in = torch.ones((B, T), dtype=torch.bool)
    sampled_act = torch.zeros((B, T), dtype=torch.long)
    sampled_act[:, ::4] = 15

    lp_full, _, mem_full = mod_a.forward_state(
        h_in, e_in, em_in, leg_in, state=mod_a.initial_state(B, device="cpu"),
        hand_card_ids=hand_in, time_mask=tm_in, compute_value=False,
    )
    chosen_full = lp_full.gather(-1, sampled_act.unsqueeze(-1)).squeeze(-1)
    (-chosen_full.mean()).backward()

    play_mask = (sampled_act >= 1) & (sampled_act < 2305) & tm_in
    play_slots = torch.div((sampled_act - 1).clamp_min(0), 576, rounding_mode="floor").clamp(0, 3)
    card_idx = torch.where(sampled_act == 0, torch.zeros_like(sampled_act), play_slots + 1)
    card_lp, _, play_tile_lp, _, _, mem_comp = mod_b.forward_state_compact(
        h_in, e_in, em_in, leg_in, state=mod_b.initial_state(B, device="cpu"),
        hand_card_ids=hand_in, time_mask=tm_in, compute_value=False,
        play_mask=play_mask, play_slots=play_slots,
    )
    chosen_comp = card_lp.gather(-1, card_idx.unsqueeze(-1)).squeeze(-1)
    play_tiles = ((sampled_act - 1) % 576)[play_mask]
    chosen_comp = chosen_comp.clone()
    chosen_comp[play_mask] = chosen_comp[play_mask] + play_tile_lp.gather(-1, play_tiles.unsqueeze(-1)).squeeze(-1)
    (-chosen_comp.mean()).backward()

    assert float((chosen_full - chosen_comp).abs().max().item()) < 1e-4
    ga = torch.cat([p.grad.detach().flatten() for p in mod_a.parameters() if p.grad is not None])
    gb = torch.cat([p.grad.detach().flatten() for p in mod_b.parameters() if p.grad is not None])
    assert float(F.cosine_similarity(ga.unsqueeze(0), gb.unsqueeze(0)).item()) > 0.99999
    valid_len = int(mem_full.temporal.positions.max().item())
    for la, lb in zip(mem_full.temporal.layers, mem_comp.temporal.layers):
        if hasattr(la, "matrix"):
            assert float((la.matrix - lb.matrix).abs().max().item()) < 1e-5
        elif hasattr(la, "key") and valid_len > 0:
            assert float((la.key[:, :, :valid_len] - lb.key[:, :, :valid_len]).abs().max().item()) < 1e-5


def test_rnd_cross_gen_memory_schedule_and_tactical_coverage():
    # 1. Schedule modes
    # 12u total, 2u warmup, 5u active -> u_off in {0,1} warmup (0.08), {2,3,4,5,6} active (0.08), {7..11} off (0.0)
    sched = [
        compute_scheduled_rnd_ratio(
            0.08, update_offset=u, total_updates=12, warmup_updates=2,
            active_actor_updates=5, decay_mode="step_off", end_ratio=0.0,
        )
        for u in range(12)
    ]
    assert sched[:7] == [0.08] * 7
    assert sched[7:] == [0.0] * 5

    cos_0 = compute_scheduled_rnd_ratio(
        0.08, update_offset=2, total_updates=12, warmup_updates=2,
        active_actor_updates=6, decay_mode="cosine", end_ratio=0.0,
    )
    cos_mid = compute_scheduled_rnd_ratio(
        0.08, update_offset=5, total_updates=12, warmup_updates=2,
        active_actor_updates=6, decay_mode="cosine", end_ratio=0.0,
    )
    cos_end = compute_scheduled_rnd_ratio(
        0.08, update_offset=8, total_updates=12, warmup_updates=2,
        active_actor_updates=6, decay_mode="cosine", end_ratio=0.0,
    )
    assert abs(cos_0 - 0.08) < 1e-6
    assert abs(cos_mid - 0.04) < 1e-6
    assert cos_end == 0.0

    # 2. Cross-generation persistent RND predictor suppresses Gen-1 visited features while keeping Gen-2 unseen high
    gen1 = TacticalRNDModule(seed=20261211, predictor_lr=1e-3, opt_epochs=8, minibatch_size=128)
    rng = torch.Generator().manual_seed(99)
    z_visited = torch.randn(256, TACTICAL_RND_DIM, generator=rng) * 0.6 + 1.2
    z_novel = torch.randn(256, TACTICAL_RND_DIM, generator=rng) * 0.6 - 2.4

    gen1.obs_rms.update(z_visited)
    norm_vis_init = gen1.obs_rms.normalize(z_visited)
    err_before = float(gen1.intrinsic_error(norm_vis_init).mean().item())
    for _ in range(30):
        pred = gen1.predictor_net(norm_vis_init)
        tgt = gen1.target_net(norm_vis_init).detach()
        loss = (pred - tgt).square().mean()
        gen1.predictor_opt.zero_grad()
        loss.backward()
        gen1.predictor_opt.step()
    # Mutate value_net so we can verify reset_intrinsic_value=True resets it
    with torch.no_grad():
        for p in gen1.value_net.parameters():
            p.fill_(3.14)

    with tempfile.TemporaryDirectory() as td:
        rnd_p = Path(td) / "gen1_rnd.pt"
        gen1.save(rnd_p)
        gen2 = TacticalRNDModule(seed=12345)  # Even with different init seed, target_net & predictor_net sync from Gen-1!
        info = gen2.load_cross_generation_memory(rnd_p, reset_intrinsic_value=True)
        assert info["reset_intrinsic_value"] is True

        err_vis_gen2 = float(gen2.intrinsic_error(gen2.obs_rms.normalize(z_visited)).mean().item())
        err_nov_gen2 = float(gen2.intrinsic_error(gen2.obs_rms.normalize(z_novel)).mean().item())
        assert err_vis_gen2 < 0.25 * err_before
        assert err_nov_gen2 > 3.0 * err_vis_gen2
        # Verify value_net was freshly reset (not filled with 3.14)
        v_params = torch.cat([p.detach().flatten() for p in gen2.value_net.parameters()])
        assert not torch.allclose(v_params, torch.full_like(v_params, 3.14))

    # 3. Tactical state coverage telemetry
    raw = torch.zeros((8, S.HEADER_INTS + S.MAX_ENTITIES * S.ENTITY_INTS), dtype=torch.int32)
    raw[:, S.H_ELIXIR] = 75000
    raw[:, S.H_ENTITY_COUNT] = 2
    e0 = S.HEADER_INTS
    e1 = S.HEADER_INTS + S.ENTITY_INTS
    # Entity 0: Own building (e.g. Collector)
    raw[:, e0 + S.E_KIND] = S.KIND_CHARACTER
    raw[:, e0 + S.E_SIDE] = 0
    raw[:, e0 + S.E_FLAGS] = S.F_BUILDING
    raw[:, e0 + S.E_HP] = 1000
    raw[:, e0 + S.E_MAX_HP] = 1000
    raw[:, e0 + S.E_X] = 3000
    raw[:, e0 + S.E_Y] = 4000
    # Entity 1: Own buffed heavy troop (e.g. Raged Giant)
    raw[:, e1 + S.E_KIND] = S.KIND_CHARACTER
    raw[:, e1 + S.E_SIDE] = 0
    raw[:, e1 + S.E_HP] = 3500
    raw[:, e1 + S.E_MAX_HP] = 4000
    raw[:, e1 + S.E_BUFF_COUNT] = 1
    raw[:, e1 + S.E_SPEED_PERCENT] = 135
    raw[:, e1 + S.E_X] = 14000
    raw[:, e1 + S.E_Y] = 14000
    ep = torch.full((8, 4), 40000, dtype=torch.int32)
    z = extract_tactical_rnd_features(raw, ep)
    cov = summarize_tactical_state_coverage(z)
    assert cov["n_frames"] == 8
    assert cov["unique_zone_formations"] >= 1
    assert cov["building_present_rate"] == 1.0
    assert cov["building_econ_synergy_rate"] == 1.0
    assert cov["buffed_push_synergy_rate"] == 1.0


def test_atomic_pool_external_sync_archetype_cap_and_anti_forgetting():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for nm in ("anc.pt", "h1.pt", "h2.pt", "h3.pt", "e_fc1.pt", "e_fc2.pt", "e_air1.pt", "e_ext.pt"):
            (td_p / nm).write_bytes(b"ok")

        pool_p = td_p / "opponent_pool.json"
        main_pool = OpponentPool(max_entries=5, ema_decay=0.95, uniform_mix=0.05)
        main_pool.add(OpponentEntry(0, str(td_p / "anc.pt"), 0, role="anchor", ema_score=0.7))
        main_pool.add(OpponentEntry(101, str(td_p / "h1.pt"), 101, role="historical", ema_score=0.8))
        main_pool.add(OpponentEntry(102, str(td_p / "h2.pt"), 102, role="historical", ema_score=0.75))
        main_pool.add(OpponentEntry(103, str(td_p / "h3.pt"), 103, role="historical", ema_score=0.55))
        main_pool.save(pool_p)

        # Simulate external Exploiter process admitting `policy_id=9001` into `opponent_pool.json` while Main is running
        ext_pool = OpponentPool.load(pool_p)
        ext_pool.add(OpponentEntry(
            9001, str(td_p / "e_ext.pt"), 2100, role="historical", ema_score=0.38,
            origin="seed", is_exploiter=True, league_role="main_exploiter", archetype="fast_cycle",
            specialist_decks=["hog_26"],
        ))
        ext_pool.save(pool_p)

        # Simulate Main pruning locally and then saving BEFORE calling explicit sync:
        # `main_pool.save` must NOT overwrite external 9001 AND must NOT resurrect locally evicted entries!
        main_pool.max_entries = 3
        evicted = main_pool.prune(learner_version=2101)
        assert len(evicted) == 1
        evicted_pid = evicted[0].policy_id
        main_pool.save(pool_p)

        reloaded = OpponentPool.load(pool_p)
        pids = {e.policy_id for e in reloaded.entries}
        assert 9001 in pids, "External Exploiter 9001 must be preserved by atomic Main save!"
        assert evicted_pid not in pids, f"Locally pruned {evicted_pid} must NOT be resurrected!"
        exp_ent = next(e for e in reloaded.entries if e.policy_id == 9001)
        assert exp_ent.league_role == "main_exploiter"
        assert exp_ent.archetype == "fast_cycle"

        # Test Archetype-level Exploiter cap: two unsolved `fast_cycle` exploiters (ema=0.10) vs one `air_assault` (ema=0.55)
        cap_pool = OpponentPool(max_entries=10, ema_decay=0.95, uniform_mix=0.02)
        cap_pool.add(OpponentEntry(0, str(td_p / "anc.pt"), 0, role="anchor", ema_score=0.7))
        cap_pool.add(OpponentEntry(
            301, str(td_p / "e_fc1.pt"), 2100, role="historical", ema_score=0.10, games=50,
            last_learner_version=2100, is_exploiter=True, archetype="fast_cycle",
        ))
        cap_pool.add(OpponentEntry(
            302, str(td_p / "e_fc2.pt"), 2116, role="historical", ema_score=0.10, games=50,
            last_learner_version=2116, is_exploiter=True, archetype="fast_cycle",
        ))
        cap_pool.add(OpponentEntry(
            303, str(td_p / "e_air1.pt"), 2116, role="historical", ema_score=0.55, games=50,
            last_learner_version=2116, is_exploiter=True, archetype="air_assault",
        ))
        # Without archetype cap, 301 + 302 combined take >80% of exploiter draws even with single cap 0.50!
        mix_no_arch_cap = RoleMixture(
            current=0.0, historical=1.0, anchor=0.0, exploiter_mix=1.0,
            max_single_exploiter_share=0.50, max_archetype_exploiter_share=1.0,
            pfsp_exponent=2.5,
        )
        rng = np.random.default_rng(2026)
        fc_no_cap = sum(
            1 for _ in range(2000)
            if mix_no_arch_cap.sample(cap_pool, rng, "d1", "d2", 2116)[0].archetype == "fast_cycle"
        ) / 2000.0
        assert fc_no_cap >= 0.78

        # With `max_archetype_exploiter_share=0.50`, combined `fast_cycle` share is capped near 50%!
        mix_arch_cap = RoleMixture(
            current=0.0, historical=1.0, anchor=0.0, exploiter_mix=1.0,
            max_single_exploiter_share=0.50, max_archetype_exploiter_share=0.50,
            pfsp_exponent=1.5, anti_forgetting_mix=0.15,
        )
        fc_capped = sum(
            1 for _ in range(3000)
            if mix_arch_cap.sample(cap_pool, rng, "d1", "d2", 2116)[0].archetype == "fast_cycle"
        ) / 3000.0
        assert 0.44 <= fc_capped <= 0.56

        # Test `anti_forgetting_mix`: solved historical opponent (ema=0.95) still gets >= ~12% draws when anti_forgetting_mix=0.20
        af_pool = OpponentPool(max_entries=10, ema_decay=0.95, uniform_mix=0.0)
        af_pool.add(OpponentEntry(0, str(td_p / "anc.pt"), 0, role="anchor", ema_score=0.7))
        af_pool.add(OpponentEntry(401, str(td_p / "h1.pt"), 2080, role="historical", ema_score=0.95, games=50, last_learner_version=2100))
        af_pool.add(OpponentEntry(402, str(td_p / "h2.pt"), 2100, role="historical", ema_score=0.20, games=50, last_learner_version=2100))
        mix_af = RoleMixture(current=0.0, historical=1.0, anchor=0.0, pfsp_exponent=2.0, anti_forgetting_mix=0.20)
        solved_share = sum(
            1 for _ in range(2000)
            if mix_af.sample(af_pool, rng, "d1", "d2", 2100)[0].policy_id == 401
        ) / 2000.0
        assert 0.16 <= solved_share <= 0.25


def test_orchestrator_archetypes_jsd_and_monopoly_audit():
    import json
    import sys
    import yaml

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import run_dynamic_heterogeneous_league as dhl

    meta_yaml = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/decks_expansion_full_meta.yaml").read_text())
    focal_yaml = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/decks_eval_focal.yaml").read_text())
    merged_decks = dict(meta_yaml["decks"])
    merged_decks.update(focal_yaml["decks"])
    league_cfg = {"decks": merged_decks}

    for arch in dhl.SPECIALIST_ARCHETYPE_ORDER:
        dks = dhl.resolve_archetype_decks(league_cfg, arch)
        assert dks is not None and len(dks) >= 4
        assert all(k in merged_decks for k in dks)
    assert dhl.resolve_archetype_decks(league_cfg, "all_meta") is None

    # JSD properties: identical == 0, disjoint == 1
    p_a = {
        "probs_card5": torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]]),
        "probs_joint": torch.cat([torch.ones(1, 1), torch.zeros(1, 2306)], dim=-1),
        "top1_actions": torch.tensor([0]),
    }
    p_b = {
        "probs_card5": torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0]]),
        "probs_joint": torch.cat([torch.zeros(1, 3), torch.ones(1, 1), torch.zeros(1, 2303)], dim=-1),
        "top1_actions": torch.tensor([3]),
    }
    same_jsd = dhl.compute_js_divergence(p_a, p_a)
    diff_jsd = dhl.compute_js_divergence(p_a, p_b)
    assert same_jsd["card5_jsd_norm"] == 0.0
    assert same_jsd["joint_top1_disagree_rate"] == 0.0
    assert abs(diff_jsd["card5_jsd_norm"] - 1.0) < 1e-4
    assert diff_jsd["joint_top1_disagree_rate"] == 1.0

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        (td_p / "opponent_pool.json").write_text(json.dumps({
            "entries": [
                {"policy_id": 10, "checkpoint": "opponents/e1.safetensors", "is_exploiter": True, "league_role": "main_exploiter", "archetype": "fast_cycle", "specialist_decks": ["d_fc"]},
                {"policy_id": 11, "checkpoint": "opponents/e2.safetensors", "is_exploiter": True, "league_role": "main_exploiter", "archetype": "air_assault", "specialist_decks": ["d_air"]},
                {"policy_id": 12, "checkpoint": "opponents/le1.safetensors", "is_exploiter": True, "league_role": "league_exploiter", "archetype": "all_meta", "specialist_decks": None},
            ]
        }))
        rows = (
            [{"phase": "episode", "opponent_policy_id": 10, "opponent_deck": "d_fc"}] * 40
            + [{"phase": "episode", "opponent_policy_id": 11, "opponent_deck": "d_air"}] * 35
            + [{"phase": "episode", "opponent_policy_id": 12, "opponent_deck": "d_any"}] * 25
            + [{"phase": "episode", "opponent_policy_id": 999, "opponent_deck": "d_hist"}] * 400
        )
        (td_p / "progress.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        aud = dhl.audit_league_diversity_and_monopoly(td_p)
        assert aud["overall_exploiter_share"] == 0.20
        assert aud["overall_specialist_compliance_rate"] == 1.0
        assert aud["monopoly_free"] is True

    # Verify milestone guardrail & 6-Gate Long-Run Entry Audit
    cyc_rec = {
        "main_throughput_and_health": {
            "mean_sec_per_update": 115.0,
            "critic_health": {"mean_slope": 0.98, "last_card_entropy": 0.31, "last_play_frac": 0.16},
        },
        "sampling_audit": {"monopoly_free": True},
        "probe": {"summary": {"giant_open_prob": 0.44}},
        "dev_eval_summary": {
            "val_58g": {"overall_score": 0.635},
            "heldout_v1_59g": {"overall_score": 0.602},
            "blind_v2_dev_64g": {"overall_score": 0.618},
        },
        "exploiters_trained": [
            {
                "pure_external_attack_metrics": {
                    "specialist_vs_151meta": {"exploiter_score_vs_main": 0.44},
                    "focal_mirror": {"exploiter_score_vs_main": 0.53},
                },
                "three_criteria_gate": {"admitted": True},
            }
        ],
    }
    guard = dhl.evaluate_milestone_guardrail(cyc_rec, {"val_58g": 0.620, "heldout_v1_59g": 0.590, "blind_v2_dev_64g": 0.605})
    assert guard["all_healthy"] is True
    cyc_rec["guardrail"] = guard

    gates = dhl.evaluate_six_longrun_entry_gates({"cycles": [cyc_rec, cyc_rec, cyc_rec, cyc_rec]}, plain_ppo_dev_score=0.610)
    assert gates["ready_for_production_long_run"] is True


def test_44m_turbo_flags_graft_normalization_and_hp_selection():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_dynamic_heterogeneous_league as dhl

    t_ckpt = _make_teacher_ckpt()
    med_mod, med_stats = build_downsized_actor(t_ckpt, tier="medium_41m", device="cpu")
    assert 40_000_000 <= med_stats["total_params"] <= 48_000_000

    fake_ppo = dict(
        t_ckpt,
        updates=2396,
        critic={"dummy": torch.ones(4)},
        training_args={
            "actor_head_lr_scale": 2.0,
            "actor_bridge_lr_scale": 80.0,
            "actor_tactical_direct_lr_scale": 250.0,
        },
    )
    grafted = graft_downsized_actor_into_ppo_checkpoint(
        fake_ppo,
        med_mod,
        bc_anchor_path="/tmp/best_44m_bc.safetensors",
        kl_anchor_path="/tmp/best_44m_bc.safetensors",
        reset_updates=0,
        normalize_joint_bc_lr_scales=True,
    )
    assert grafted["updates"] == 0
    assert grafted["training_args"]["actor_head_lr_scale"] == 1.5
    assert grafted["training_args"]["actor_bridge_lr_scale"] == 1.5
    assert grafted["training_args"]["actor_tactical_direct_lr_scale"] == 2.0
    assert grafted["training_args"]["bc_anchor"] == "/tmp/best_44m_bc.safetensors"

    # Also verify ensure_clean_u0_grafted_ppo normalizes legacy u=2396 checkpoints cleanly
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        legacy_p = td_p / "legacy_u2396.safetensors"
        legacy_grafted = graft_downsized_actor_into_ppo_checkpoint(fake_ppo, med_mod)
        assert legacy_grafted["updates"] == 2396
        save_safetensors_checkpoint(legacy_grafted, legacy_p)
        clean_p = td_p / "clean_u0.safetensors"
        dhl.ensure_clean_u0_grafted_ppo(legacy_p, Path("/tmp/anc.safetensors"), clean_p)
        reloaded = load_checkpoint(clean_p, map_location="cpu")
        assert reloaded["updates"] == 0
        assert reloaded["training_args"]["actor_tactical_direct_lr_scale"] == 2.0
        assert reloaded["bc_anchor"] == "/tmp/anc.safetensors"

    # Verify Blackwell Turbo flags on >=70 GiB (or CPU fallback 0.0 GiB)
    flags_bf16 = dhl.adaptive_hardware_ppo_flags(turbo_44m=True, use_bf16_actor=True, joint_bc_scales=True)
    assert "--actor-batch-size" in flags_bf16 and flags_bf16[flags_bf16.index("--actor-batch-size") + 1] == "32"
    assert "--opponent-cache-size" in flags_bf16 and flags_bf16[flags_bf16.index("--opponent-cache-size") + 1] == "24"
    assert "--gradient-checkpointing" in flags_bf16 and flags_bf16[flags_bf16.index("--gradient-checkpointing") + 1] == "0"
    assert "--ppo-actor-fp32" in flags_bf16 and flags_bf16[flags_bf16.index("--ppo-actor-fp32") + 1] == "0"
    assert "--actor-tactical-direct-lr-scale" in flags_bf16 and flags_bf16[flags_bf16.index("--actor-tactical-direct-lr-scale") + 1] == "2.0"

    # Verify hyperparameter selection rejects unhealthy overfitted arm even if FixedPool-4 is high
    arm_recs = {
        "HP1_Bal_LR1e6_KL010": {
            "throughput_and_health": {"mean_sec_per_update": 55.0, "critic_health": {"mean_slope": 0.98, "last_card_entropy": 0.30, "max_initial_logp_error": 0.012}},
            "dev_splits": {"val_58g": {"overall_score": 0.625}, "heldout_v1_59g": {"overall_score": 0.605}, "blind_v2_dev_64g": {"overall_score": 0.610}},
            "fixed_pool_512g_score": 0.650,
        },
        "HP2_Bal_LR25e7_KL010": {
            "throughput_and_health": {"mean_sec_per_update": 54.5, "critic_health": {"mean_slope": 1.01, "last_card_entropy": 0.29, "max_initial_logp_error": 0.014}},
            "dev_splits": {"val_58g": {"overall_score": 0.640}, "heldout_v1_59g": {"overall_score": 0.620}, "blind_v2_dev_64g": {"overall_score": 0.630}},
            "fixed_pool_512g_score": 0.675,
        },
        "HP4_Legacy250x_LR3e7_KL012": {
            # Collapsed card entropy (0.16 < 0.22) despite high FixedPool-4 score (0.730) -> must be marked unhealthy!
            "throughput_and_health": {"mean_sec_per_update": 56.0, "critic_health": {"mean_slope": 0.95, "last_card_entropy": 0.16, "max_initial_logp_error": 0.010}},
            "dev_splits": {"val_58g": {"overall_score": 0.635}, "heldout_v1_59g": {"overall_score": 0.615}, "blind_v2_dev_64g": {"overall_score": 0.625}},
            "fixed_pool_512g_score": 0.730,
        },
    }
    sel = dhl.select_best_44m_hyperparams(
        arm_recs,
        baseline_dev_scores={"val_58g": 0.610, "heldout_v1_59g": 0.590, "blind_v2_dev_64g": 0.600},
    )
    assert sel["winner"]["arm_name"] == "HP2_Bal_LR25e7_KL010"
    assert sel["winner"]["actor_lr"] == 2.5e-6
    assert sel["winner"]["joint_bc_lr_scales"] is True


def test_dynamic_pressure_trigger_and_rnd_step_off_summary():
    import json
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_dynamic_heterogeneous_league as dhl

    with tempfile.TemporaryDirectory() as td:
        pool_p = Path(td) / "opponent_pool.json"
        pool = OpponentPool(max_entries=16)
        # 3 competitive Exploiters (<0.70), 2 near 50/50 (<0.63), including 1 active League Exploiter (0.453)
        pool.add(OpponentEntry(policy_id=1, checkpoint="op1.safetensors", generation=6, ema_score=0.54, is_exploiter=True, league_role="main_exploiter", archetype="heavy_beatdown"))
        pool.add(OpponentEntry(policy_id=2, checkpoint="op2.safetensors", generation=22, ema_score=0.74, is_exploiter=True, league_role="main_exploiter", archetype="air_assault"))
        pool.add(OpponentEntry(policy_id=3, checkpoint="op3.safetensors", generation=38, ema_score=0.453, is_exploiter=True, league_role="league_exploiter", archetype="all_meta"))
        pool.add(OpponentEntry(policy_id=4, checkpoint="op4.safetensors", generation=54, ema_score=0.565, is_exploiter=True, league_role="main_exploiter", archetype="macro_collector"))
        pool.save(pool_p)

        # Case 1: Strong existing near-50/50 pressure -> skip spawning new Exploiter!
        t1 = dhl.evaluate_dynamic_exploiter_pressure_trigger(pool_p, cyc=1, consecutive_skipped_cycles=0, max_skip_cycles=2)
        assert t1["train_main_exploiter"] is False
        assert t1["train_league_exploiter"] is False
        assert t1["reason"] == "existing_exploiters_still_near_50_50_pressure"

        # Case 2: Reached max_skip_cycles -> triggers and picks an uncovered/conquered archetype (NOT heavy_beatdown or macro_collector!)
        t2 = dhl.evaluate_dynamic_exploiter_pressure_trigger(pool_p, cyc=1, consecutive_skipped_cycles=2, max_skip_cycles=2)
        assert t2["train_main_exploiter"] is True
        assert t2["selected_archetype"] in ("fast_cycle", "air_assault", "control_siege")

        # Case 3: Main pushes existing Exploiters >= 0.72 -> triggers BOTH Main Exploiter and League Exploiter!
        for e in pool.entries:
            e.ema_score = 0.76
        pool.save(pool_p)
        t3 = dhl.evaluate_dynamic_exploiter_pressure_trigger(pool_p, cyc=1, consecutive_skipped_cycles=0, max_skip_cycles=2)
        assert t3["train_main_exploiter"] is True
        assert t3["train_league_exploiter"] is True

        # Verify RND step_off summary records 0.0 for rnd_adv_ratio_achieved_last when final updates turn RND off
        prog_p = Path(td) / "progress.jsonl"
        rows = [
            {"phase": "state_ppo", "update": 1, "sec": 10.0, "valid_learner_samples": 1000, "tactical_rnd": {"rnd_adv_ratio_achieved": 0.04}},
            {"phase": "state_ppo", "update": 2, "sec": 10.0, "valid_learner_samples": 1000, "tactical_rnd": {"rnd_adv_ratio_achieved": 0.04}},
            {"phase": "state_ppo", "update": 3, "sec": 10.0, "valid_learner_samples": 1000, "tactical_rnd": {}},
        ]
        prog_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        summ = dhl.summarize_progress_throughput_and_coverage(prog_p)
        assert summ["tactical_coverage"]["rnd_adv_ratio_achieved_last"] == 0.0
        assert abs(summ["tactical_coverage"]["rnd_adv_ratio_achieved_all_updates_mean"] - (0.08 / 3.0)) < 1e-4


def test_staged_late_exploiter_reset_and_22u_rnd_schedule():
    import json
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_dynamic_heterogeneous_league as dhl

    t_ckpt = _make_teacher_ckpt()
    med_mod, _ = build_downsized_actor(t_ckpt, tier="medium_41m", device="cpu")
    sml_mod, _ = build_downsized_actor(t_ckpt, tier="small_17m", device="cpu")

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        fake_critic = {"dummy_critic": torch.ones(4)}
        default_18m_ppo = work / "base_18m.safetensors"
        save_safetensors_checkpoint(
            dict(export_actor_checkpoint(sml_mod, updates=4), critic=fake_critic, optimizer={"stale": 1}),
            default_18m_ppo,
        )
        mid_u70_44m_ppo = work / "dyn_u70_base_ppo.safetensors"
        save_safetensors_checkpoint(
            dict(export_actor_checkpoint(med_mod, updates=70), critic=fake_critic, optimizer={"stale": 2}),
            mid_u70_44m_ppo,
        )

        # 1. Early stage (u=102 < 160) -> keeps bare BC reset
        p_early, info_early = dhl.resolve_staged_exploiter_reset_ppo(
            work_dir=work,
            exploiter_name="EXP_c02_fast_cycle",
            archetype="fast_cycle",
            target_main_u=102,
            default_init_ppo=default_18m_ppo,
            ppo_template_44m=mid_u70_44m_ppo,
            mid_stage_main_ppo=mid_u70_44m_ppo,
            late_stage_main_u_threshold=160,
        )
        assert p_early == default_18m_ppo
        assert info_early["staged_reset"] is False

        # 2. Late stage (u=262 >= 160) without prior same-archetype 44M specialist -> warm-starts from u=70 mid-stage 44M Main base!
        p_mid, info_mid = dhl.resolve_staged_exploiter_reset_ppo(
            work_dir=work,
            exploiter_name="EXP_c06_heavy_beatdown",
            archetype="heavy_beatdown",
            target_main_u=262,
            default_init_ppo=default_18m_ppo,
            ppo_template_44m=mid_u70_44m_ppo,
            mid_stage_main_ppo=mid_u70_44m_ppo,
            late_stage_main_u_threshold=160,
        )
        assert info_mid["staged_reset"] is True
        assert info_mid["source"] == "mid_stage_main_44m_base"
        ck_mid = load_checkpoint(p_mid, map_location="cpu")
        assert ck_mid["updates"] == 6
        assert ck_mid["optimizer"] is None
        assert ck_mid["temporal_config"]["width"] == 640
        assert torch.equal(ck_mid["critic"]["dummy_critic"], torch.ones(4))

        # 3. Late stage (u=262 >= 160) WITH prior same-archetype 44M specialist (>= 28%) -> prefers best prior specialist!
        spec_mod, _ = build_downsized_actor(t_ckpt, tier="medium_41m", device="cpu")
        with torch.no_grad():
            for p in spec_mod.parameters():
                p.add_(0.0123)
        prev_dir = work / "EXP_c04_fast_cycle"
        prev_dir.mkdir(parents=True, exist_ok=True)
        prev_act_p = prev_dir / "actor_export.safetensors"
        save_safetensors_checkpoint(export_actor_checkpoint(spec_mod, updates=18), prev_act_p)
        (work / "exploiter_gate_EXP_c04_fast_cycle.json").write_text(
            json.dumps(
                {
                    "exploiter_name": "EXP_c04_fast_cycle",
                    "league_role": "main_exploiter",
                    "archetype": "fast_cycle",
                    "exploiter_param_count": 44300113,
                    "pure_external_attack_metrics": {
                        "specialist_vs_151meta": {"exploiter_score_vs_main": 0.2852}
                    },
                }
            ),
            encoding="utf-8",
        )
        p_spec, info_spec = dhl.resolve_staged_exploiter_reset_ppo(
            work_dir=work,
            exploiter_name="EXP_c06_fast_cycle",
            archetype="fast_cycle",
            target_main_u=262,
            default_init_ppo=default_18m_ppo,
            ppo_template_44m=mid_u70_44m_ppo,
            mid_stage_main_ppo=mid_u70_44m_ppo,
            late_stage_main_u_threshold=160,
        )
        assert info_spec["staged_reset"] is True
        assert info_spec["source"] == "best_prior_same_archetype_44m"
        assert info_spec["source_name"] == "EXP_c04_fast_cycle"
        ck_spec = load_checkpoint(p_spec, map_location="cpu")
        first_k = next(iter(spec_mod.state_dict().keys()))
        assert torch.allclose(ck_spec["actor"][first_k], spec_mod.state_dict()[first_k])

        # 4. Verify 22u late-stage RND step_off schedule: 2u warmup + 4u active (0.06) + 16u pure win/loss (0.0)
        sched_22 = [
            compute_scheduled_rnd_ratio(
                0.06,
                update_offset=u,
                total_updates=22,
                warmup_updates=2,
                active_actor_updates=4,
                decay_mode="step_off",
                end_ratio=0.0,
            )
            for u in range(22)
        ]
        assert sched_22[:6] == [0.06] * 6
        assert sched_22[6:] == [0.0] * 16





