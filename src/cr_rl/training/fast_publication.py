"""Reuse immutable PPO snapshots; publish once without checksum readback scans."""
import json
import os
from pathlib import Path
import shutil

from cr_rl.checkpoint_io import resolve_checkpoint_path
from cr_rl.training.persistence import atomic_json


def copy_once(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + '.partial')
    shutil.copyfile(source, temp)
    try:
        with temp.open('rb+') as fh:
            fh.flush()
            os.fsync(fh.fileno())
    except OSError:
        pass
    if temp.stat().st_size != source.stat().st_size:
        raise IOError('Incomplete copy: ' + target.name)
    temp.replace(target)
    sidecar = Path(source).with_suffix('.meta.json')
    if Path(source).suffix == '.safetensors' and sidecar.is_file():
        target_sc = Path(target).with_suffix('.meta.json')
        if not target_sc.is_file() or target_sc.stat().st_size != sidecar.stat().st_size:
            sc_tmp = target_sc.with_name(target_sc.name + '.partial')
            shutil.copyfile(sidecar, sc_tmp)
            sc_tmp.replace(target_sc)


def _find_ckpt_file(directory: Path, stem: str) -> Path | None:
    for ext in ('.safetensors', '.pt'):
        cand = directory / f'{stem}{ext}'
        if cand.is_file():
            return cand
    return None


def _has_valid_ppo_ckpt(gen_dir: Path) -> bool:
    ckpt = _find_ckpt_file(gen_dir, 'ppo_latest')
    return ckpt is not None and ckpt.stat().st_size > 0


def publish_snapshot(snapshot, destination, update, *, keep_generations=2):
    """Commit pointer last; keep two complete generations and their pool files."""
    snapshot, destination = Path(snapshot), Path(destination)
    generation = destination / 'generations' / f'update_{update:06d}'
    generation.mkdir(parents=True, exist_ok=True)
    pool = json.loads((snapshot / 'opponent_pool.json').read_text())
    for row in pool['entries']:
        source = Path(row['checkpoint'])
        if not source.is_absolute():
            source = snapshot / source
        source = resolve_checkpoint_path(source)
        relative = Path('opponents') / source.name
        target = destination / relative
        if not target.exists():
            copy_once(source, target)
        row['checkpoint'] = str(relative)
    ppo_src = _find_ckpt_file(snapshot, 'ppo_latest')
    if ppo_src is None:
        raise FileNotFoundError(f'Missing ppo_latest checkpoint in {snapshot}')
    copy_once(ppo_src, generation / ppo_src.name)
    actor = _find_ckpt_file(snapshot, 'actor_export')
    actor_receipt = {}
    if actor is not None:
        copy_once(actor, generation / actor.name)
        actor_receipt = dict(
            actor=str((generation / actor.name).relative_to(destination)),
            actor_bytes=actor.stat().st_size,
        )
    ema_actor = _find_ckpt_file(snapshot, 'ema_actor_export')
    if ema_actor is not None:
        copy_once(ema_actor, generation / ema_actor.name)
    atomic_json(generation / 'opponent_pool.json', pool)
    for name in ('summary.json', 'progress.jsonl', 'wandb_run.json', 'run_config.json'):
        if (snapshot / name).exists():
            copy_once(snapshot / name, generation / name)
    for source in (snapshot / 'macro_search_buffer').glob('combo_*.npz'):
        copy_once(source, generation / 'macro_search_buffer' / source.name)
    for source in (snapshot / 'lookahead_distill_buffer').glob('lookahead_*.npz'):
        copy_once(source, generation / 'lookahead_distill_buffer' / source.name)
    atomic_json(
        destination / 'latest.json',
        dict(
            update=update,
            generation=str(generation.relative_to(destination)),
            checkpoint_name=ppo_src.name,
            checksum_scans=False,
            **actor_receipt,
        ),
    )
    generations = sorted(
        p for p in (destination / 'generations').glob('update_*')
        if (p / 'opponent_pool.json').is_file() and _has_valid_ppo_ckpt(p)
    )
    if keep_generations < 1:
        raise ValueError('At least one restore generation is required')
    retained = generations[-keep_generations:]
    if generation not in retained:
        return dict(update=update, checksum_scans=False, generation=str(generation))
    active = set()
    for path in retained:
        for row in json.loads((path / 'opponent_pool.json').read_text())['entries']:
            cname = Path(row['checkpoint']).name
            active.add(cname)
            if cname.endswith('.safetensors'):
                active.add(cname[:-12] + '.meta.json')
    for path in generations[:-keep_generations]:
        if path.is_dir() and path.resolve().is_relative_to((destination / 'generations').resolve()):
            shutil.rmtree(path)
    opp_dir = destination / 'opponents'
    if opp_dir.is_dir():
        for path in opp_dir.iterdir():
            if path.is_file() and (
                path.suffix in ('.safetensors', '.pt') or path.name.endswith('.meta.json')
            ) and path.name not in active:
                path.unlink()
    return dict(update=update, checksum_scans=False, generation=str(generation))


def restore_latest(destination, local, *, checkpoint_source=None):
    destination, local = Path(destination), Path(local)
    receipt = destination / 'latest.json'
    if not receipt.exists():
        return None
    report = json.loads(receipt.read_text())
    generation = (destination / report['generation']).resolve()
    if not generation.is_relative_to(destination.resolve()):
        raise ValueError('Unsafe generation path')
    local.mkdir(parents=True, exist_ok=True)
    existing_local = _find_ckpt_file(local, 'ppo_latest')
    if existing_local is not None:
        return existing_local
    gen_ppo = _find_ckpt_file(generation, 'ppo_latest')
    if gen_ppo is None and checkpoint_source is None:
        raise FileNotFoundError(f'Missing ppo_latest checkpoint in {generation}')
    ext = Path(checkpoint_source).suffix if checkpoint_source else gen_ppo.suffix
    checkpoint = local / f'ppo_latest{ext}'
    pool = json.loads((generation / 'opponent_pool.json').read_text())
    for row in pool['entries']:
        relative = Path(row['checkpoint'])
        source = resolve_checkpoint_path((destination / relative).resolve())
        if not source.is_relative_to(destination.resolve()):
            raise ValueError('Unsafe opponent path')
        local_rel = relative.with_name(source.name)
        copy_once(source, local / local_rel)
        row['checkpoint'] = str((local / local_rel).resolve())
    for name in (
        'summary.json', 'progress.jsonl', 'wandb_run.json', 'run_config.json',
        'ema_actor_export.safetensors', 'ema_actor_export.pt',
        'actor_export.safetensors', 'actor_export.pt',
    ):
        if (generation / name).exists():
            copy_once(generation / name, local / name)
    for source in (generation / 'macro_search_buffer').glob('combo_*.npz'):
        copy_once(source, local / 'macro_search_buffer' / source.name)
    for source in (generation / 'lookahead_distill_buffer').glob('lookahead_*.npz'):
        copy_once(source, local / 'lookahead_distill_buffer' / source.name)
    atomic_json(local / 'opponent_pool.json', pool)
    if checkpoint_source:
        os.link(checkpoint_source, checkpoint)
    else:
        copy_once(gen_ppo, checkpoint)
    upd = report.get('update')
    if isinstance(upd, int) and upd >= 0:
        ckpt_dir = local / 'checkpoints'
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        seed_ckpt = ckpt_dir / f'update_{upd:06d}{ext}'
        seed_pool = ckpt_dir / f'update_{upd:06d}.pool.json'
        if not seed_ckpt.exists():
            os.link(checkpoint, seed_ckpt)
        if not seed_pool.exists():
            atomic_json(seed_pool, pool)
    return checkpoint
