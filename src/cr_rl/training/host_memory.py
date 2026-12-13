"""Release resume mappings and unused host allocations without changing training state."""

import ctypes
import gc
import hashlib
import os
import shutil
import sys
from pathlib import Path

import torch

from cr_rl.checkpoint_io import (
    load_checkpoint,
    resolve_checkpoint_path,
    save_safetensors_checkpoint,
)


def cache_frozen_checkpoint(source: Path, directory: Path, *, max_bytes: int) -> Path:
    """Bounded local read cache for immutable opponents; originals stay intact."""
    source = resolve_checkpoint_path(source).resolve()
    stat = source.stat()
    sidecar = source.with_suffix(".meta.json")
    has_sidecar = sidecar.is_file()
    extra_bytes = sidecar.stat().st_size if has_sidecar else 0
    needed = stat.st_size + extra_bytes
    if needed > max_bytes:
        return source
    directory.mkdir(parents=True, exist_ok=True)
    identity = f"{source}:{stat.st_size}:{stat.st_mtime_ns}"
    ext = source.suffix or ".safetensors"
    stem_hash = hashlib.sha256(identity.encode()).hexdigest()
    target = directory / (stem_hash + ext)
    target_sidecar = directory / (stem_hash + ".meta.json")
    if target.exists() and target.stat().st_size == stat.st_size and (not has_sidecar or target_sidecar.is_file()):
        os.utime(target, None)
        return target
    files = sorted(
        [p for p in directory.iterdir() if p.is_file() and p.suffix in (".safetensors", ".pt")],
        key=lambda p: p.stat().st_mtime_ns,
    )
    total = sum(p.stat().st_size + (p.with_suffix(".meta.json").stat().st_size if p.with_suffix(".meta.json").is_file() else 0) for p in files)
    for stale in files:
        if total + needed <= max_bytes:
            break
        sc = stale.with_suffix(".meta.json")
        total -= stale.stat().st_size + (sc.stat().st_size if sc.is_file() else 0)
        stale.unlink(missing_ok=True)
        sc.unlink(missing_ok=True)
    if shutil.disk_usage(directory).free < needed + 2 * 1024**3:
        return source
    temporary = target.with_name(target.name + ".tmp")
    try:
        shutil.copyfile(source, temporary)
        if has_sidecar:
            tmp_sc = target_sidecar.with_name(target_sidecar.name + ".tmp")
            shutil.copyfile(sidecar, tmp_sc)
            tmp_sc.replace(target_sidecar)
        temporary.replace(target)
    except OSError:
        temporary.unlink(missing_ok=True)
        return source
    return target


def detach_optimizer_counters(optimizer):
    # Adam's CPU scalar steps otherwise retain the entire checkpoint mmap.
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.ndim == 0:
                state[key] = value.clone()


def release_host_memory():
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except (AttributeError, OSError):
            pass


def streaming_torch_save(obj, path: Path, *, fsync: bool = False) -> None:
    """Write a pickle-free `.safetensors` checkpoint container on CPU."""
    save_safetensors_checkpoint(obj, Path(path), fsync=fsync)


def streaming_torch_load(
    path: Path,
    *,
    target_device: torch.device | str | None = None,
    min_gpu_bytes: int = 65536,
):
    """Load a `.safetensors` (or legacy `.pt`) checkpoint, streaming large tensors to `target_device`."""
    return load_checkpoint(path, target_device=target_device, min_gpu_bytes=min_gpu_bytes)
