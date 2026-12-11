from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import tempfile

import numpy as np
import torch

from cr_rl.checkpoint_io import load_checkpoint, save_safetensors_checkpoint
from cr_rl.models.actor_downsizing import (
    MEDIUM_41M_TEMPORAL,
    SMALL_17M_TEMPORAL,
    build_downsized_actor,
    exact_joint_action_kl,
    export_actor_checkpoint,
    graft_downsized_actor_into_ppo_checkpoint,
)
from cr_rl.models.learned_placement import PlacementAdapter, definition_for
from cr_rl.models.policy import ModelConfig, spatial_features
from cr_rl.models.state_policy import StateActorCritic, state_model_from_checkpoint
from cr_rl.models.state_temporal import StateTemporalConfig
from cr_rl.opponents.league import OpponentEntry, OpponentPool
from cr_rl.opponents.role_sampling import RoleMixture


def _make_production_like_teacher_ckpt() -> dict:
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


def test_exploiter_specialist_deck_binding_and_pfsp_share():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for nm in ("anc.pt", "hist1.pt", "e1.pt", "e2.pt", "e3.pt"):
            (td_p / nm).write_bytes(b"ok")

        pool = OpponentPool(max_entries=6, ema_decay=0.95, uniform_mix=0.1)
        pool.add(OpponentEntry(0, str(td_p / "anc.pt"), 0, role="anchor", ema_score=0.7))
        pool.add(OpponentEntry(101, str(td_p / "hist1.pt"), 100, role="historical", ema_score=0.6))
        pool.add(OpponentEntry(
            201, str(td_p / "e1.pt"), 2084, role="historical", ema_score=0.35,
            origin="seed", is_exploiter=True, specialist_decks=["hog_26", "miner_wb"],
        ))
        pool.add(OpponentEntry(
            202, str(td_p / "e2.pt"), 2084, role="historical", ema_score=0.40,
            origin="seed", is_exploiter=True, specialist_decks=["golem_nw", "lava_loon"],
        ))
        pool.add(OpponentEntry(
            203, str(td_p / "e3.pt"), 2084, role="historical", ema_score=0.45,
            origin="seed", is_exploiter=True, specialist_decks=None,
        ))
        saved_p = pool.save(td_p / "opponent_pool.json")
        reloaded = OpponentPool.load(saved_p)
        assert [e.is_exploiter for e in reloaded.entries] == [False, False, True, True, True]
        assert reloaded.entries[2].specialist_decks == ["hog_26", "miner_wb"]

        mix = RoleMixture(current=0.38, historical=0.57, anchor=0.05, pfsp_variance_mix=0.35, exploiter_mix=0.35)
        rng = np.random.default_rng(42)
        exp_draws = 0
        for _ in range(2000):
            ent, _, act_role = mix.sample(reloaded, rng, "any", "any", 2085)
            if act_role == "exploiter":
                assert ent is not None and ent.is_exploiter
                exp_draws += 1
        # Expected ~0.57 * 0.35 = 19.95% exploiter draws
        assert 0.16 <= (exp_draws / 2000.0) <= 0.24

        # On fixed-deck human replay starts with an unseen deck, specialist-only E1/E2 must NEVER be sampled!
        for _ in range(300):
            ent, _, _ = mix.sample(reloaded, rng, "any", "any", 2085, replay_fixed_opp_deck="__unseen_replay_deck__")
            if ent is not None and ent.specialist_decks:
                assert "__unseen_replay_deck__" in ent.specialist_decks

        # Anti-monopoly check: even if E1 & E3 are solved (ema=0.95) while E2 is unsolved (ema=0.10),
        # max_single_exploiter_share=0.50 prevents E2 from monopolizing >~55% of exploiter draws!
        for idx, sc in ((2, 0.95), (3, 0.10), (4, 0.95)):
            reloaded.entries[idx].games = 100
            reloaded.entries[idx].score_sum = 100.0 * sc
            reloaded.entries[idx].ema_score = sc
            reloaded.entries[idx].last_learner_version = 2085
        mix_uncapped = RoleMixture(
            current=0.38, historical=0.57, anchor=0.05, pfsp_variance_mix=0.0, exploiter_mix=0.35,
            max_single_exploiter_share=1.0,
        )
        u_e2, u_tot = 0, 0
        for _ in range(2000):
            ent, _, act_role = mix_uncapped.sample(reloaded, rng, "any", "any", 2085)
            if act_role == "exploiter":
                u_tot += 1
                if ent.policy_id == 202:
                    u_e2 += 1
        assert (u_e2 / max(1, u_tot)) >= 0.85

        e2_cnt, tot_exp = 0, 0
        for _ in range(3000):
            ent, _, act_role = mix.sample(reloaded, rng, "any", "any", 2085)
            if act_role == "exploiter":
                tot_exp += 1
                if ent.policy_id == 202:
                    e2_cnt += 1
        assert 0.44 <= (e2_cnt / max(1, tot_exp)) <= 0.56


def test_medium_41m_and_small_17m_construction_transplant_and_kl():
    t_ckpt = _make_production_like_teacher_ckpt()
    t_mod = state_model_from_checkpoint(t_ckpt, device="cpu").eval()
    t_params = sum(p.numel() for p in t_mod.parameters())
    assert 170_000_000 <= t_params <= 195_000_000

    med_mod, med_stats = build_downsized_actor(t_ckpt, tier="medium_41m", device="cpu")
    assert 38_000_000 <= med_stats["total_params"] <= 46_000_000
    assert med_mod.temporal_cfg == MEDIUM_41M_TEMPORAL
    # Verify 100% exact transplantation of 4L x 256d Entity Encoder weights!
    for k, v in med_mod.state_dict().items():
        if k.startswith("frame."):
            assert torch.equal(v, t_mod.state_dict()[k]), f"Entity tensor not transplanted: {k}"

    sml_mod, sml_stats = build_downsized_actor(t_ckpt, tier="small_17m", device="cpu")
    assert 14_000_000 <= sml_stats["total_params"] <= 21_000_000
    assert sml_mod.temporal_cfg == SMALL_17M_TEMPORAL

    # Verify .safetensors disk roundtrip + state_model_from_checkpoint reload
    with tempfile.TemporaryDirectory() as td:
        act_sf = Path(td) / "med_actor.safetensors"
        save_safetensors_checkpoint(export_actor_checkpoint(med_mod, updates=2084), act_sf)
        med_reloaded = state_model_from_checkpoint(load_checkpoint(act_sf, map_location="cpu"), device="cpu").eval()
    B, T = 2, 3
    h = torch.zeros((B, T, med_reloaded.cfg.header_dim))
    e = torch.zeros((B, T, 8, med_reloaded.cfg.entity_feature_dim))
    em = torch.ones((B, T, 8), dtype=torch.bool)
    leg = torch.zeros((B, T, 2307), dtype=torch.bool)
    leg[:, :, 0] = True
    leg[:, :, 1:20] = True
    hands = torch.tensor([[[10, 20, 30, 40]] * T] * B, dtype=torch.long)
    tm = torch.tensor([[True, True, False], [True, True, True]])

    with torch.no_grad():
        tlp, _, _ = t_mod.forward_state(h, e, em, leg, hand_card_ids=hands, time_mask=tm, compute_value=False)
    med_mod.train()
    slp, _, _ = med_mod.forward_state(h, e, em, leg, hand_card_ids=hands, time_mask=tm, compute_value=False)
    loss, info = exact_joint_action_kl(tlp, slp, leg, tm)
    assert torch.isfinite(loss) and info["joint_kl"] >= 0.0
    loss.backward()

    # Verify heterogeneous PPO graft keeps Large critic_config untouched!
    fake_ppo = dict(t_ckpt)
    fake_ppo["critic"] = {"dummy": torch.zeros(1)}
    grafted = graft_downsized_actor_into_ppo_checkpoint(fake_ppo, med_mod)
    assert grafted["config"]["temporal_dim"] == 640
    assert grafted["critic_config"]["temporal_dim"] == 1280
