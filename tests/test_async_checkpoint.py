import json
import threading

import pytest
import torch

from cr_rl.checkpoint_io import is_legacy_torch_archive, load_checkpoint
from cr_rl.training import async_checkpoint as module


def payload(weight):
    state = {'weight': weight}
    return dict(model=state, actor=state, actor_optimizer={'state': {0: {'step': torch.tensor(2.)}}},
        config={}, temporal_config={}, learned_placement_definition=None,
        model_architecture_version=3, decision_ticks=8, updates=7,
        backend_commit='test', data_version='test', content_sha='test', level_profile='test')


def test_async_save_cannot_observe_subsequent_optimizer_mutation(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = module.write_checkpoint_files

    def delayed(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    monkeypatch.setattr(module, 'write_checkpoint_files', delayed)
    live = payload(torch.tensor([1., 2.]))
    frozen = module.freeze_cpu_state(live)
    assert frozen['model'] is frozen['actor']
    writer = module.AsyncCheckpointWriter()
    try:
        writer.submit(tmp_path, frozen, {'entries': []}, 7)
        assert entered.wait(5)
        assert not writer.ready()
        live['model']['weight'].add_(10)
        live['actor_optimizer']['state'][0]['step'].add_(1)
        with pytest.raises(RuntimeError, match='Drain'):
            writer.submit(tmp_path, frozen, {'entries': []}, 8)
        release.set()
        result = writer.wait()
        assert result['update'] == 7
        assert (tmp_path / 'ppo_latest.safetensors').is_file()
        assert not is_legacy_torch_archive(tmp_path / 'ppo_latest.safetensors')
        saved = load_checkpoint(tmp_path / 'ppo_latest.safetensors')
        assert saved['model']['weight'].tolist() == [1., 2.]
        assert saved['actor_optimizer']['state'][0]['step'].item() == 2
        # Transparent .pt -> .safetensors resolution also works
        actor = load_checkpoint(tmp_path / 'actor_export.pt')
        assert actor['model']['weight'].tolist() == [1., 2.]
        assert json.loads((tmp_path / 'checkpoints/update_000007.pool.json').read_text()) == {'entries': []}
    finally:
        release.set()
        writer.close()


def test_ema_actor_export_written_when_ema_model_present(tmp_path):
    p = payload(torch.tensor([3., 4.]))
    p['ema_model'] = {'weight': torch.tensor([1.5, 2.5])}
    module.write_checkpoint_files(tmp_path, p, {'entries': []}, 12)
    actor = load_checkpoint(tmp_path / 'actor_export.safetensors')
    ema = load_checkpoint(tmp_path / 'ema_actor_export.safetensors')
    assert actor['model']['weight'].tolist() == [3., 4.]
    assert ema['model']['weight'].tolist() == [1.5, 2.5]
    assert ema['updates'] == 7


def test_async_disk_error_preserves_old_latest_and_propagates(tmp_path, monkeypatch):
    (tmp_path / 'ppo_latest.safetensors').write_bytes(b'previous-checkpoint')

    def fail(*args, **kwargs):
        raise OSError('disk full')

    monkeypatch.setattr(module, 'streaming_torch_save', fail)
    writer = module.AsyncCheckpointWriter()
    writer.submit(tmp_path, payload(torch.tensor([1.])), {'entries': []}, 7)
    try:
        with pytest.raises(OSError, match='disk full'):
            writer.wait()
        assert (tmp_path / 'ppo_latest.safetensors').read_bytes() == b'previous-checkpoint'
    finally:
        with pytest.raises(OSError, match='disk full'):
            writer.close()
