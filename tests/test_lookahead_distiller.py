"""Unit and native CrForge integration tests for LookaheadDistiller."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

if sys.platform == "win32" and not os.environ.get("JAVA_HOME") and Path(r"F:\JDK\bin\java.exe").exists():
    os.environ["JAVA_HOME"] = r"F:\JDK"

import numpy as np
import torch

from crforge_env import _jvm
from cr_rl.config import SimulatorPaths
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models import ModelConfig
from cr_rl.models.state_policy import StateActorCritic, StateValueNetwork
from cr_rl.models.state_temporal import StateTemporalConfig
from cr_rl.models.learned_placement import PlacementAdapter, definition_for
from cr_rl.opponents.league import OpponentEntry, OpponentPool
from cr_rl.training.colab_pipeline import ppo_command, progress
from cr_rl.training.lookahead_distiller import (
    MAX_DISTILL_MEAN_P_WAIT,
    MAX_DISTILL_WAIT_UPWARD,
    MIN_DISTILL_MEAN_P_WAIT,
    LookaheadDistiller,
    lookahead_frame_weights,
    unfreeze_distill_heads,
)

def test_accepted_lookahead_preserves_ppo_adam_history(tmp_path):
    from cr_rl.training.state_selfplay import PersistentStateSelfplay

    actor = torch.nn.Linear(2, 1)
    actor.cfg = SimpleNamespace(reserve_to_wait=False)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=2.5e-6)
    for _ in range(3):
        optimizer.zero_grad()
        actor(torch.ones(1, 2)).sum().backward()
        optimizer.step()
    previous = {p: {k: v.clone() for k, v in state.items()}
                for p, state in optimizer.state.items()}

    def accepted_step(model, *args, **kwargs):
        with torch.no_grad():
            model.weight.add_(1e-6)
        return dict(ran=True, accepted=True, memory_invalidated=True, changed_parameters=["weight"])

    trainer = PersistentStateSelfplay.__new__(PersistentStateSelfplay)
    trainer.actor, trainer.actor_optimizer = actor, optimizer
    trainer.lookahead_distiller = SimpleNamespace(run_phase=accepted_step)
    trainer.update, trainer.out, trainer.args = 166, tmp_path, SimpleNamespace()
    trainer.device, trainer.precision = torch.device("cpu"), "fp32"
    trainer.critic, trainer.adapter, trainer.env = None, None, SimpleNamespace(paths=None)
    trainer.decks, trainer.forms, trainer.deck_names, trainer.deck_probabilities = [], [], [], None
    trainer.peer_actor = object()
    trainer.emit, trainer._sync_behavior_model, trainer._sync_peer_actor = Mock(), Mock(), Mock()
    (tmp_path / "summary.json").write_text(json.dumps(
        {"update": 165, "metrics": {"entropy": 1., "anchor_kl": .2}}
    ))

    assert trainer._maybe_lookahead_distill_phase([])["accepted"]
    assert trainer.actor_weights_dirty
    trainer._sync_behavior_model.assert_called_once()
    trainer._sync_peer_actor.assert_called_once()
    for p in actor.parameters():
        for k, value in previous[p].items():
            assert torch.equal(optimizer.state[p][k], value)
    optimizer.zero_grad()
    actor(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    assert optimizer.state[actor.weight]["step"].item() == 4


def test_lookahead_frame_weights_and_pipeline_flags(tmp_path: Path):
    assert MIN_DISTILL_MEAN_P_WAIT == 0.45
    assert MAX_DISTILL_MEAN_P_WAIT == 0.78
    assert MAX_DISTILL_WAIT_UPWARD == 0.020

    actions = np.array([0, 120, 0, 650, 0, 12], dtype=np.int64)
    keep = np.array([False, True, True, True, True, True], dtype=bool)
    searched = np.array([False, False, True, True, True, True], dtype=bool)
    overridden = np.array([False, False, False, False, True, True], dtype=bool)

    w = lookahead_frame_weights(actions, keep, searched, overridden)
    np.testing.assert_allclose(w, np.array([0.0, 0.45, 0.32, 0.50, 2.10, 1.85], dtype=np.float32))

    bank_mask = np.array([False, False, True, False, True, False], dtype=bool)
    w_bank = lookahead_frame_weights(actions, keep, searched, overridden, override_boost=1.5, bank_wait_mask=bank_mask)
    np.testing.assert_allclose(w_bank, np.array([0.0, 0.45, 3.15, 0.50, 3.15, 2.775], dtype=np.float32))

    adv_mask = np.array([False, False, False, False, True, True], dtype=bool)
    w_adv_only = lookahead_frame_weights(
        actions, keep, searched, overridden, override_boost=1.5, adverse_mask=adv_mask, override_only=True
    )
    np.testing.assert_allclose(w_adv_only, np.array([0.0, 0.0, 0.0, 0.0, 3.15 * 1.6, 2.775 * 1.6], dtype=np.float32))

    gains = np.array([0.0, 0.0, 0.0, 0.0, 0.05, 0.10], dtype=np.float32)
    w_pure = lookahead_frame_weights(
        actions, keep, searched, overridden, override_boost=1.5, pure_override=True, score_gains=gains
    )
    assert w_pure[1] == 0.0  # Unsearched non-override play gets strictly ZERO weight!
    np.testing.assert_allclose(w_pure[2:4], np.array([0.30, 0.45], dtype=np.float32))
    assert w_pure[4] > 3.15 * 1.35
    assert w_pure[5] > 2.775 * 1.7

    # Verify colab_pipeline ppo_command & conserved elixir reward migration integration
    (tmp_path / "prepared/input").mkdir(parents=True)
    (tmp_path / "prepared/input/ppo_latest.pt").touch()
    (tmp_path / "prepared/anchor_actor.pt").touch()
    (tmp_path / "prepared/source_league.yaml").touch()
    (tmp_path / "prepared/source_metadata.json").write_text(
        json.dumps({"training_args": {"gamma": 0.9995, "army_reward": 0.02}})
    )
    (tmp_path / "prepared/full_dataset.json").write_text(json.dumps({"local_path": str(tmp_path / "ds")}))

    cmd = ppo_command(
        tmp_path,
        {
            "run_name": "r1",
            "army_reward_mode": "elixir_potential",
            "army_elixir_config": "configs/army_elixir_conserved.yaml",
            "army_elixir_beta": 0.010,
            "army_elixir_bar_factor": 0.75,
            "overflow_penalty": 0.005,
            "allow_reward_migration": True,
            "lookahead_distill": True,
            "lookahead_distill_historical": True,
            "lookahead_distill_interval": 3,
            "lookahead_distill_offset": 1,
            "lookahead_distill_games": 3,
            "lookahead_distill_horizon": 10,
            "lookahead_distill_margin": 0.008,
            "lookahead_distill_placement": False,
            "lookahead_distill_temporal_blocks": 0,
            "publication_interval": 5,
        },
    )
    assert "--lookahead-distill" in cmd
    assert "--lookahead-distill-historical" in cmd
    assert "--lookahead-distill-interval" in cmd
    assert "--no-lookahead-distill-placement" in cmd
    assert "--allow-reward-migration" in cmd
    assert cmd[cmd.index("--army-reward-mode") + 1] == "elixir_potential"
    assert cmd[cmd.index("--army-reward") + 1] == "0.0"
    assert cmd[cmd.index("--army-elixir-beta") + 1] == "0.01"
    assert cmd[cmd.index("--army-elixir-bar-factor") + 1] == "0.75"
    assert cmd[cmd.index("--overflow-penalty") + 1] == "0.005"
    assert cmd[cmd.index("--lookahead-distill-temporal-blocks") + 1] == "0"
    assert cmd[cmd.index("--publication-interval") + 1] == "5"

    # Verify _merge_expansion_decks idempotently expands family_balanced leagues to all 120 ladder cards!
    import yaml
    from cr_rl.training.deck_augmentation import deck_probabilities
    from cr_rl.training.state_selfplay import _league_to_tuples, _merge_expansion_decks

    repo_root = Path(__file__).resolve().parents[1]
    sim_tables = SimulatorPaths.discover().tables
    aug_base = yaml.safe_load((repo_root / "configs/decks_augmented.yaml").read_text(encoding="utf-8"))
    prev_names = list(aug_base["decks"])
    merged = _merge_expansion_decks(
        aug_base, repo_root / "configs/decks_expansion_full_meta.yaml", sim_tables
    )
    _, m_names, m_cards, _ = _league_to_tuples(merged)
    assert m_names[: len(prev_names)] == prev_names
    assert len(m_names) > len(prev_names) + 40
    assert len({c for d in m_cards for c in d}) >= 120
    probs = deck_probabilities(merged, m_names)
    assert probs is not None and np.isclose(sum(probs), 1.0)
    merged_twice = _merge_expansion_decks(
        merged, repo_root / "configs/decks_expansion_full_meta.yaml", sim_tables
    )
    assert list(merged_twice["decks"]) == m_names

    run_dir = tmp_path / "runs/r1"
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text(
        json.dumps({"update": 1522, "lookahead_distill": {"ran": True, "accepted": True}})
    )
    prog = progress(tmp_path, "r1")
    assert prog["lookahead_distill"] == {"ran": True, "accepted": True}


def test_lookahead_distiller_end_to_end_native_and_distillation(tmp_path: Path, monkeypatch):
    sim_paths = SimulatorPaths.discover()
    _jvm.start(
        sim_paths.install,
        jvm_args=("-Xmx512m", "-Xms128m", "-XX:+UseG1GC"),
    )
    with CrForgeVector(2, 2, paths=sim_paths, independent=True, arena="Arena_L", decision_ticks=8) as env:
        schema = env.vector.schema
        vocab_size = env.vector.vocabulary_size
        raw_sample = env.observations[:, 0].copy()
        mask_sample = env.masks[:, 0].copy()

    torch.manual_seed(11)
    cfg = ModelConfig(
        entity_dim=16,
        entity_heads=2,
        temporal_dim=16,
        temporal_heads=2,
        temporal_layers=2,
        vocab_size=vocab_size,
        header_fields=tuple(schema.header_fields),
        entity_fields=tuple(schema.entity_fields),
        representation_version=2,
        readout_version=2,
    )
    temporal = StateTemporalConfig(
        width=16,
        heads=2,
        kv_heads=2,
        head_dim=8,
        pattern=("kda", "gqa"),
        ffn_multiplier=2,
        chunk_size=4,
        cache_initial_capacity=4,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = StateActorCritic(cfg, temporal, frame_microbatch=16).to(device).eval()
    actor.ppo_actor_fp32 = True  # Regression guard for cr-l4 mixed fp32-actor + fp16-critic!
    critic = StateValueNetwork(cfg, temporal, decision_ticks=8, frame_microbatch=16).to(device).eval()
    adapter = CrForgeObservationAdapter(schema, vocab_size, entity_bucket=16)

    probe_obs = np.repeat(raw_sample[:1], 12, axis=0)
    probe_mask = np.repeat(mask_sample[:1], 12, axis=0)
    probe_mask[:, :10] = True
    probe_ep = dict(
        raw_obs=probe_obs,
        legal_masks=probe_mask,
        actions=np.array([0, 1, 0, 2, 0, 0, 3, 0, 0, 1, 0, 0], dtype=np.int64),
        actor_keep=np.ones(12, dtype=bool),
    )
    probes = [probe_ep, probe_ep]

    decks = [
        ["ZapMachine", "Elixir Collector", "Wizard", "Rage", "Giant", "DarkPrince", "MiniPekka", "MinionHorde"],
        ["Cannon", "MightyMiner", "Firecracker", "Log", "HogRider", "ElectroSpirit", "Earthquake", "Skeletons"],
    ]
    forms = [[0] * 8, [1, 0, 1, 0, 0, 0, 0, 0]]
    deck_names = ["user_giant_sparky_pump_horde_plain", "human_popular_02"]

    distiller = LookaheadDistiller(tmp_path / "ld_buf", max_buffer_episodes=8, seed=123)
    synth_weights = lookahead_frame_weights(
        probe_ep["actions"],
        probe_ep["actor_keep"],
        np.ones(12, dtype=bool),
        np.ones(12, dtype=bool),
    )
    distiller._save_episode(
        dict(**probe_ep, weights=synth_weights),
        dict(update=0, deck=deck_names[0], opp_deck=deck_names[1], crown_diff=2, overrides=3, override_cards=["ZapMachine"]),
    )
    distiller._save_episode(
        dict(**probe_ep, weights=synth_weights),
        dict(update=0, deck=deck_names[0], opp_deck=deck_names[1], crown_diff=1, overrides=2, override_cards=["Giant"]),
    )

    res = distiller.run_phase(
        actor,
        critic,
        adapter,
        probes,
        env_paths=sim_paths,
        decks=decks,
        forms=forms,
        deck_names=deck_names,
        update=1,
        device=device,
        precision="fp16" if device.type == "cuda" else "fp32",
        games=4,
        parallel_games=3,
        max_parallel_searches=2,
        candidates=6,
        rollouts=2,
        horizon_steps=3,
        trigger_elixir=5.0,
        override_margin=0.0,
        max_searches_per_game=2,
        max_game_steps=36,
        batch_episodes=2,
        optimizer_steps=2,
        lr=2.5e-6,
        max_kl=0.005,
        focal_deck_indices=[0],
    )
    assert res["ran"] is True
    assert res["actor_attempted"] is True
    assert res["optimizer_steps"] >= 1
    assert res["ppo_forward_kl"] is not None and res["ppo_forward_kl"] <= 0.005
    assert len(res["game_reports"]) == 4
    assert res["parallel_games"] == 3
    assert res["search_lanes"] == 24

    restored = LookaheadDistiller(tmp_path / "ld_buf", max_buffer_episodes=32, state=distiller.state_dict())
    assert restored.last_update == 1
    assert len(restored.entries) == len(distiller.entries)
    assert any(k.startswith("tile_actor.") for k in res["changed_parameters"]) or not res["accepted"]

    # Even on a mirror-buffer resume, unfinished frozen matches must not admit
    # an episode or trigger a step. Search continues to use the learner on both seats.
    import cr_rl.training.lookahead_distiller as ld
    from copy import deepcopy
    from cr_rl.training.state_selfplay import _prepare_frozen_opponent
    precision = "fp16" if device.type == "cuda" else "fp32"
    opponent = _prepare_frozen_opponent(deepcopy(actor), device=device, precision=precision)
    real_action = Mock(wraps=opponent.step_factorized_sample_fast)
    monkeypatch.setattr(opponent, "step_factorized_sample_fast", real_action)
    search = Mock(wraps=ld.run_batched_lookahead)
    monkeypatch.setattr(ld, "run_batched_lookahead", search)
    opp_entry = OpponentEntry(9, "example.pt", 2080, role="historical")
    historical = restored.run_phase(
        actor, critic, adapter, probes, env_paths=sim_paths, decks=decks, forms=forms,
        deck_names=deck_names, update=2, device=device, precision=precision,
        games=3, parallel_games=3, max_parallel_searches=2, candidates=4, rollouts=1,
        horizon_steps=3, trigger_elixir=5., max_searches_per_game=2, max_game_steps=36,
        batch_episodes=16, opponent_pool=OpponentPool([opp_entry]), load_opponent=lambda entry: opponent,
    )
    assert real_action.called and search.called
    assert all(call.kwargs["actor"] is actor for call in search.call_args_list)
    assert all("a_opp" not in task and "opponent_entry" not in task
               for call in search.call_args_list for task in call.args[0])
    assert historical["eligible_episodes"] == 0 and not historical["actor_attempted"]
    assert [g["opponent_generation"] for g in historical["game_reports"]] == [2080] * 3
    assert all(g["status"] == "rejected_outcome_or_no_override" for g in historical["game_reports"])

    # Sixteen fresh victories span phases. Persist the consumed IDs, including
    # a gated batch, so a restart cannot train on the same wins a second time.
    sample = dict(**probe_ep, weights=synth_weights)
    metadata = dict(deck=deck_names[0], opp_deck=deck_names[1], crown_diff=1,
                    overrides=1, override_cards=["Giant"], won=True,
                    opponent_policy_id=opp_entry.policy_id, opponent_generation=opp_entry.generation)
    for _ in range(15):
        restored._save_episode(sample, dict(update=1, **metadata))
    monkeypatch.setattr(ld.LookaheadDistiller, "_play_distill_batch",
                        lambda *args, **kwargs: [(sample, dict(status="admitted", **metadata))])
    opts = dict(env_paths=sim_paths, decks=decks, forms=forms, deck_names=deck_names,
                device=device, precision=precision, games=1, rollouts=1, candidates=2,
                batch_episodes=16, opponent_pool=OpponentPool([opp_entry]), load_opponent=lambda entry: opponent)
    batch = restored.run_phase(actor, critic, adapter, probes, update=3, **opts)
    assert batch["actor_attempted"] and batch["trained_distill_episodes"] == 16
    resumed = LookaheadDistiller(tmp_path / "ld_buf", max_buffer_episodes=32, state=restored.state_dict())
    next_batch = resumed.run_phase(actor, critic, adapter, probes, update=4, **opts)
    assert not next_batch["actor_attempted"] and next_batch["eligible_episodes"] == 1

    # Also verify PlacementAdapter (`card_prior_cnn_001` with frozen `.anchor`, matching L4 production actor!)
    lp_def = definition_for(actor, "card_prior_cnn_001", cnn_channels=32)
    actor.add_module("learned_placement", PlacementAdapter(actor, lp_def))
    actor.learned_placement_definition = dict(lp_def)
    unfrozen_heads_only = unfreeze_distill_heads(actor, include_placement=True, include_last_temporal=False)
    assert any(n.startswith("slot_actor.") for n in unfrozen_heads_only)
    assert any(n.startswith("learned_placement.") for n in unfrozen_heads_only)
    assert not any(n.endswith(".anchor") for n in unfrozen_heads_only)
    assert not any(n.startswith("temporal.") for n in unfrozen_heads_only)

    unfrozen_full = unfreeze_distill_heads(actor, include_placement=True, include_last_temporal=True)
    assert any(n.startswith("temporal.blocks.1.") for n in unfrozen_full)
    assert any(n.startswith("temporal.final_norm.") for n in unfrozen_full)
    assert not any(n.startswith("temporal.blocks.0.") for n in unfrozen_full)

    unfrozen_locked = unfreeze_distill_heads(actor, include_placement=False, temporal_blocks=0)
    assert any(n.startswith("slot_actor.") for n in unfrozen_locked)
    assert any(n.startswith("wait_actor.") for n in unfrozen_locked)
    assert not any(n.startswith("learned_placement.") for n in unfrozen_locked)
    assert not any(n.startswith("temporal.") for n in unfrozen_locked)


def test_min_admitted_episodes_and_ppo_variance_preconditioning(tmp_path: Path, monkeypatch):
    import cr_rl.training.lookahead_distiller as ld

    # 1) Verify colab_pipeline forwards --lookahead-distill-min-episodes
    (tmp_path / "prepared/input").mkdir(parents=True)
    (tmp_path / "prepared/input/ppo_latest.pt").touch()
    (tmp_path / "prepared/anchor_actor.pt").touch()
    (tmp_path / "prepared/source_league.yaml").touch()
    (tmp_path / "prepared/source_metadata.json").write_text(json.dumps({"training_args": {}}))
    (tmp_path / "prepared/full_dataset.json").write_text(json.dumps({"local_path": str(tmp_path / "ds")}))
    cmd = ppo_command(
        tmp_path,
        {
            "run_name": "r_min",
            "lookahead_distill": True,
            "lookahead_distill_historical": True,
            "lookahead_distill_min_episodes": 8,
            "lookahead_distill_batch_episodes": 16,
        },
    )
    assert cmd[cmd.index("--lookahead-distill-min-episodes") + 1] == "8"
    assert cmd[cmd.index("--lookahead-distill-batch-episodes") + 1] == "16"

    # 2) Verify min_admitted_episodes=8 unlocks distillation at >=8 wins while capping at batch_episodes=16,
    #    and ppo_optimizer variance preconditioning preserves ppo_optimizer.state bit-identically (including fused=True)
    deck_a = ["ZapMachine", "Elixir Collector", "Wizard", "Rage", "Giant", "DarkPrince", "MiniPekka", "MinionHorde"]
    deck_b = ["Knight", "Archer", "Fireball", "Zap", "Giant", "MiniPekka", "Musketeer", "Minions"]
    sim_paths = SimulatorPaths.discover()
    with CrForgeVector(1, 1, paths=sim_paths, independent=True, arena="Arena_L", decision_ticks=8) as vec:
        schema = vec.vector.schema
        vocab_size = vec.vector.vocabulary_size
        adapter = CrForgeObservationAdapter(schema, vocab_size, entity_bucket=16)
        vec.vector.reset_env(0, 99, deck_a, deck_b, [0] * 8, [0] * 8)
        raw0 = vec.observations[0, 0].copy()
        mask0 = vec.masks[0, 0].copy()
        mask0[0] = True
        mask0[10] = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(
        entity_dim=16,
        entity_heads=2,
        temporal_dim=16,
        temporal_heads=2,
        temporal_layers=2,
        vocab_size=vocab_size,
        header_fields=tuple(schema.header_fields),
        entity_fields=tuple(schema.entity_fields),
        representation_version=2,
        readout_version=2,
        reserve_to_wait=False,
    )
    t_cfg = StateTemporalConfig(
        width=16, heads=2, kv_heads=2, head_dim=8, pattern=("kda", "gqa"),
        ffn_multiplier=2, chunk_size=4, cache_initial_capacity=8,
    )
    actor = StateActorCritic(cfg, t_cfg, frame_microbatch=16).to(device)
    with torch.no_grad():
        actor.wait_actor.bias.fill_(0.4)  # Keep mean_p_wait comfortably inside [0.45, 0.78]
    ppo_opt = torch.optim.AdamW(actor.parameters(), lr=2.5e-6, fused=(device.type == "cuda"))

    h, e, m = adapter(np.repeat(raw0[None], 4, axis=0))
    ht = torch.as_tensor(h, device=device)[None]
    et = torch.as_tensor(e, device=device)[None]
    mt = torch.as_tensor(m, device=device)[None]
    lt = torch.as_tensor(np.repeat(mask0[None], 4, axis=0), device=device)[None]
    hand_idx = list(schema.header["hand_card"])
    hand_t = torch.as_tensor(np.repeat(raw0[hand_idx][None], 4, axis=0), device=device)[None]
    for _ in range(5):
        ppo_opt.zero_grad()
        lp, _, _ = actor.forward_state(ht, et, mt, lt, hand_card_ids=hand_t)
        (-lp[:, :, 10].mean()).backward()
        ppo_opt.step()

    # Give wait_actor.weight a 10,000x larger second moment so its preconditioned step must be ~100x damped
    ppo_opt.state[actor.wait_actor.weight]["exp_avg_sq"].fill_(100.0)
    saved_ppo_state = {
        p: {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in st.items()}
        for p, st in ppo_opt.state.items()
    }

    ep_obs = np.repeat(raw0[None], 6, axis=0)
    ep_masks = np.repeat(mask0[None], 6, axis=0)
    ep_acts = np.array([10, 0, 10, 0, 10, 0], dtype=np.int64)
    ep_keep = np.ones(6, dtype=bool)
    probes = [dict(raw_obs=ep_obs, legal_masks=ep_masks, actions=ep_acts, actor_keep=ep_keep)]
    synth_w = lookahead_frame_weights(ep_acts, ep_keep, np.ones(6, dtype=bool), np.ones(6, dtype=bool))
    sample = dict(raw_obs=ep_obs, legal_masks=ep_masks, actions=ep_acts, actor_keep=ep_keep, weights=synth_w)

    opp_entry = OpponentEntry(11, "hist.pt", 2080, role="historical")
    meta = dict(
        deck="d0", opp_deck="d1", crown_diff=1, overrides=2, override_cards=["Giant"],
        won=True, opponent_policy_id=opp_entry.policy_id, opponent_generation=2080,
    )
    distiller = LookaheadDistiller(tmp_path / "ld_min8", max_buffer_episodes=32, seed=7)
    for _ in range(6):
        distiller._save_episode(sample, dict(update=165, **meta))
    monkeypatch.setattr(
        ld.LookaheadDistiller,
        "_play_distill_batch",
        lambda *a, **kw: [(sample, dict(status="admitted", **meta))],
    )

    common = dict(
        env_paths=sim_paths, decks=[deck_a, deck_b], forms=[[0] * 8, [0] * 8],
        deck_names=["d0", "d1"], device=device, precision="fp32", games=1, rollouts=1, candidates=2,
        min_admitted_episodes=8, batch_episodes=16, optimizer_steps=1, lr=2e-6, max_kl=0.01,
        opponent_pool=OpponentPool([opp_entry]), load_opponent=lambda _e: actor, ppo_optimizer=ppo_opt,
    )
    # 6 + 1 = 7 < 8 -> waits for more episodes without dropping any!
    r7 = distiller.run_phase(actor, None, adapter, probes, update=168, **common)
    assert not r7["actor_attempted"] and r7["eligible_episodes"] == 7 and r7["min_admitted_episodes"] == 8

    # Add 1 more prior + 1 played = 9 >= 8 -> distills 9 episodes immediately!
    distiller._save_episode(sample, dict(update=168, **meta))
    w_before = actor.wait_actor.weight.detach().clone()
    r9 = distiller.run_phase(actor, None, adapter, probes, update=173, **common)
    assert r9["actor_attempted"] and r9["trained_distill_episodes"] == 9
    if r9["accepted"]:
        # High exp_avg_sq=100 must damp step well below cold SignSGD's 2e-6!
        max_delta = float((actor.wait_actor.weight.detach() - w_before).abs().max().item())
        assert max_delta < 5e-7
    for p, st_orig in saved_ppo_state.items():
        for k, v_orig in st_orig.items():
            assert torch.equal(ppo_opt.state[p][k], v_orig)

    # Verify generalist freeze_wait_head keeps wait_actor and wait_hand_gate strictly frozen!
    names_gen = ld.unfreeze_distill_heads(actor, include_placement=True, include_last_temporal=True, freeze_wait_head=True)
    assert not any(n.startswith(("wait_actor.", "wait_hand_gate.")) for n in names_gen)
    assert any(n.startswith("slot_actor.") for n in names_gen)
    for n, p in actor.named_parameters():
        if n.startswith(("wait_actor.", "wait_hand_gate.")):
            assert not p.requires_grad


