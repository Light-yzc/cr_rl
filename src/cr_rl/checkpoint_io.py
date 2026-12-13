"""Pickle-free safetensors checkpoint serialization with transparent legacy .pt fallback.

Stores arbitrary nested PyTorch checkpoint dictionaries (model state_dicts, optimizer states
with integer parameter keys, numpy arrays, RNG byte tensors, tuples, and JSON metadata) inside
a single atomic `.safetensors` container (`__metadata__["payload_json"]` + flat tensor table).
Contains zero ZIP archives (`PK\\x03\\x04`) and zero Python `pickle` opcodes, eliminating Google
Drive malware false positives while preserving fast memory-mapped / direct-to-VRAM loading.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import ctypes
import gc
import json
import math
import os
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
from safetensors import safe_open
import torch

SAFETENSORS_FORMAT = "crrl_safetensors_v1"
CHECKPOINT_SUFFIXES: tuple[str, ...] = (".safetensors", ".pt", ".pth", ".bin")

_TORCH_TO_SAFETENSORS_DTYPE: dict[torch.dtype, str] = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}


def prefer_safetensors_path(path: str | Path) -> Path:
    """Return `<stem>.safetensors` when `path` uses `.pt`/`.pth`, keeping other names intact."""
    p = Path(path)
    if p.name.endswith(".tmp.pt"):
        return p.with_name(p.name[:-7] + ".tmp.safetensors")
    if p.name.endswith(".pt.tmp"):
        return p.with_name(p.name[:-7] + ".safetensors.tmp")
    if p.suffix in (".pt", ".pth"):
        return p.with_suffix(".safetensors")
    return p


def resolve_checkpoint_path(path: str | Path) -> Path:
    """Resolve an existing checkpoint path, transparently bridging `.safetensors` and `.pt`."""
    p = Path(path)
    if p.is_file():
        return p
    if p.suffix in CHECKPOINT_SUFFIXES:
        st = p.with_suffix(".safetensors")
        if st.is_file():
            return st
        pt = p.with_suffix(".pt")
        if pt.is_file():
            return pt
    else:
        for ext in (".safetensors", ".pt"):
            cand = p.with_suffix(p.suffix + ext if p.suffix else ext)
            if cand.is_file():
                return cand
    return p


def checkpoint_exists(path: str | Path) -> bool:
    """Return True if `path` or its `.safetensors` / `.pt` sibling exists as a non-empty file."""
    resolved = resolve_checkpoint_path(path)
    return resolved.is_file() and resolved.stat().st_size > 0


def is_safetensors_file(path: str | Path) -> bool:
    """Detect valid `.safetensors` files (`uint64_le` header length followed immediately by `'{'`)."""
    p = Path(path)
    with p.open("rb") as fh:
        head = fh.read(10)
    if len(head) < 9 or head[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
        return False
    hdr_len = int.from_bytes(head[:8], "little", signed=False)
    return 0 < hdr_len <= 100_000_000 and head[8:9] == b"{"


def is_legacy_torch_archive(path: str | Path) -> bool:
    """Detect legacy `torch.save` ZIP (`PK\\x03\\x04`) or raw Python pickle (`0x80`) files."""
    if is_safetensors_file(path):
        return False
    p = Path(path)
    with p.open("rb") as fh:
        head = fh.read(8)
    if len(head) < 2:
        return False
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
        return True
    if head[0] == 0x80 and 2 <= head[1] <= 5:
        return True
    return False


def _encode_tree(obj: Any, add_tensor) -> Any:
    if torch.is_tensor(obj):
        return {"__tensor__": add_tensor(obj)}
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ("b", "i", "u", "f"):
            t = torch.from_numpy(np.ascontiguousarray(obj))
            return {"__ndarray__": add_tensor(t), "dtype": str(obj.dtype)}
        return {"__ndlist__": obj.tolist(), "dtype": str(obj.dtype)}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float):
        if math.isnan(obj):
            return {"__float__": "nan"}
        if math.isinf(obj):
            return {"__float__": "inf" if obj > 0 else "-inf"}
        return obj
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    if isinstance(obj, bytes):
        return {"__bytes__": base64.b64encode(obj).decode("ascii")}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, tuple):
        return {"__tuple__": [_encode_tree(x, add_tensor) for x in obj]}
    if isinstance(obj, list):
        return [_encode_tree(x, add_tensor) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return {"__set__": [_encode_tree(x, add_tensor) for x in obj]}
    if isinstance(obj, dict):
        is_ordered = isinstance(obj, OrderedDict)
        meta_attr = getattr(obj, "_metadata", None)
        if not is_ordered and meta_attr is None and all(
            isinstance(k, str) and not k.startswith("__") for k in obj.keys()
        ):
            return {k: _encode_tree(v, add_tensor) for k, v in obj.items()}
        encoded: dict[str, Any] = {
            "__kv__": [[_encode_tree(k, add_tensor), _encode_tree(v, add_tensor)] for k, v in obj.items()]
        }
        if is_ordered:
            encoded["__ordered__"] = True
        if meta_attr is not None:
            encoded["__state_dict_metadata__"] = _encode_tree(meta_attr, add_tensor)
        return encoded
    raise TypeError(f"Unsupported type in safetensors checkpoint payload: {type(obj)!r}")


def _decode_tree(node: Any, get_tensor) -> Any:
    if isinstance(node, list):
        return [_decode_tree(x, get_tensor) for x in node]
    if not isinstance(node, dict):
        return node
    if "__tensor__" in node and len(node) == 1:
        return get_tensor(node["__tensor__"])
    if "__ndarray__" in node:
        raw_t = get_tensor(node["__ndarray__"])
        if raw_t is None:
            return None
        t = raw_t.detach().cpu()
        return t.numpy().astype(np.dtype(node["dtype"]), copy=False)
    if "__ndlist__" in node:
        return np.asarray(node["__ndlist__"], dtype=np.dtype(node["dtype"]))
    if "__float__" in node and len(node) == 1:
        tag = node["__float__"]
        return float("nan") if tag == "nan" else (float("inf") if tag == "inf" else float("-inf"))
    if "__bytes__" in node and len(node) == 1:
        return base64.b64decode(node["__bytes__"])
    if "__tuple__" in node and len(node) == 1:
        return tuple(_decode_tree(x, get_tensor) for x in node["__tuple__"])
    if "__set__" in node and len(node) == 1:
        return {_decode_tree(x, get_tensor) for x in node["__set__"]}
    if "__kv__" in node:
        pairs = [(_decode_tree(k, get_tensor), _decode_tree(v, get_tensor)) for k, v in node["__kv__"]]
        out = OrderedDict(pairs) if node.get("__ordered__") else dict(pairs)
        if "__state_dict_metadata__" in node:
            out._metadata = _decode_tree(node["__state_dict_metadata__"], get_tensor)  # type: ignore[attr-defined]
        return out
    return {k: _decode_tree(v, get_tensor) for k, v in node.items()}


def _drop_file_page_cache(fd: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _trim_host_malloc() -> None:
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except (AttributeError, OSError):
            pass


def save_safetensors_checkpoint(obj: Any, path: str | Path, *, fsync: bool = False) -> Path:
    """Stream `obj` to a single `.safetensors` file one tensor at a time (<32 MB peak host RAM, zero pickle)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    # Pass 1: collect lightweight tensor references & byte offsets without copying GPU/mmap tensors to RAM.
    records: list[tuple[str, torch.Tensor, str, list[int], int, int]] = []
    ptr_to_key: dict[tuple[str, int, torch.dtype, tuple[int, ...], tuple[int, ...], int], str] = {}
    counter = 0
    cur_offset = 0

    def _add_tensor(t: torch.Tensor) -> str:
        nonlocal counter, cur_offset
        dt_str = _TORCH_TO_SAFETENSORS_DTYPE.get(t.dtype)
        if dt_str is None:
            raise TypeError(f"Unsupported tensor dtype for safetensors: {t.dtype}")
        nbytes = int(t.numel()) * int(t.element_size())
        if t.numel() > 0:
            sig = (
                str(t.device),
                int(t.untyped_storage().data_ptr()),
                t.dtype,
                tuple(int(d) for d in t.shape),
                tuple(int(s) for s in t.stride()),
                int(t.storage_offset()),
            )
            if sig in ptr_to_key:
                return ptr_to_key[sig]
            key = f"t_{counter:06d}"
            counter += 1
            ptr_to_key[sig] = key
        else:
            key = f"t_{counter:06d}"
            counter += 1
        lo = cur_offset
        hi = lo + nbytes
        cur_offset = hi
        records.append((key, t, dt_str, [int(d) for d in t.shape], lo, hi))
        return key

    tree = _encode_tree(obj, _add_tensor)
    if not records:
        records.append(("__empty__", torch.zeros((0,), dtype=torch.uint8), "U8", [0], 0, 0))

    header_obj: dict[str, Any] = {
        "__metadata__": {
            "format": SAFETENSORS_FORMAT,
            "payload_json": json.dumps(tree, ensure_ascii=False, separators=(",", ":")),
        }
    }
    for key, _t, dt_str, shp, lo, hi in records:
        header_obj[key] = {"dtype": dt_str, "shape": shp, "data_offsets": [lo, hi]}

    hdr_raw = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pad_len = (8 - (len(hdr_raw) % 8)) % 8
    hdr_bytes = hdr_raw + (b" " * pad_len)
    del tree, header_obj, hdr_raw

    # Pass 2: stream raw little-endian tensor buffers sequentially one tensor at a time.
    with target.open("wb", buffering=8 * 1024 * 1024) as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        del hdr_bytes
        for _key, t_src, _dt_str, _shp, lo, hi in records:
            expected = hi - lo
            if expected == 0:
                continue
            tc = t_src.detach()
            if tc.device.type != "cpu" or not tc.is_contiguous():
                tc = tc.to(device="cpu", memory_format=torch.contiguous_format)
            u8_view = tc.reshape(-1).view(torch.uint8).numpy()
            mv = memoryview(u8_view)
            pos = 0
            while pos < expected:
                step = fh.write(mv[pos : min(expected, pos + 16 * 1024 * 1024)])
                if not step:
                    raise IOError(f"Short write while streaming safetensors tensor {_key}")
                pos += step
            del mv, u8_view, tc
        fh.flush()
        if fsync:
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        _drop_file_page_cache(fh.fileno())

    records.clear()
    ptr_to_key.clear()
    _trim_host_malloc()
    return target


def load_safetensors_checkpoint(
    path: str | Path,
    *,
    target_device: torch.device | str | None = None,
    min_gpu_bytes: int = 65536,
) -> Any:
    """Load a `.safetensors` checkpoint (embedded `payload_json`, `.meta.json` sidecar, or raw state_dict)."""
    st_path = Path(path)
    dev = None if target_device is None else torch.device(target_device)
    use_cuda = dev is not None and dev.type == "cuda"

    with safe_open(str(st_path), framework="pt", device="cpu") as reader:
        meta = reader.metadata() or {}
        payload_json = meta.get("payload_json")
        tree = None
        if payload_json is not None:
            tree = json.loads(payload_json)
        else:
            sidecar = st_path.with_suffix(".meta.json")
            if sidecar.is_file():
                raw_meta = json.loads(sidecar.read_text(encoding="utf-8"))
                tree = raw_meta.get("payload", raw_meta)

        cache: dict[str, torch.Tensor] = {}

        def _get_tensor(key: str) -> torch.Tensor:
            if key in cache:
                return cache[key]
            t = reader.get_tensor(key)
            if use_cuda and t.numel() * t.element_size() > min_gpu_bytes:
                t = t.to(device=dev)
            elif dev is not None and dev.type != "cpu" and min_gpu_bytes <= 0:
                t = t.to(device=dev)
            cache[key] = t
            return t

        if tree is None:
            return {k: _get_tensor(k) for k in reader.keys() if k != "__empty__"}
        return _decode_tree(tree, _get_tensor)


def load_checkpoint(
    path: str | Path,
    *,
    map_location: torch.device | str | None = "cpu",
    target_device: torch.device | str | None = None,
    min_gpu_bytes: int = 65536,
    mmap: bool = True,
) -> Any:
    """Unified checkpoint loader: prefers `.safetensors`, falls back to legacy `.pt` (`torch.load`)."""
    resolved = resolve_checkpoint_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path} (resolved: {resolved})")

    eff_device = target_device if target_device is not None else map_location
    if not is_legacy_torch_archive(resolved):
        eff_min = min_gpu_bytes if target_device is not None else 0
        return load_safetensors_checkpoint(resolved, target_device=eff_device, min_gpu_bytes=eff_min)

    dev = None if eff_device is None else (eff_device if isinstance(eff_device, torch.device) else torch.device(eff_device))
    if target_device is not None and dev is not None and dev.type == "cuda":
        def _map_to_vram(storage, _loc):
            if storage.nbytes() <= min_gpu_bytes:
                return storage
            return storage.to(device=dev)
        return torch.load(resolved, map_location=_map_to_vram, mmap=False, weights_only=False)

    loc = "cpu" if dev is None else dev
    use_mmap = bool(mmap and (isinstance(loc, str) and loc == "cpu" or (isinstance(loc, torch.device) and loc.type == "cpu")))
    return torch.load(resolved, map_location=loc, mmap=use_mmap, weights_only=False)


def load_checkpoint_header(path: str | Path) -> dict[str, Any]:
    """Read non-tensor metadata from a checkpoint without materializing multi-hundred-MB tensors when possible."""
    resolved = resolve_checkpoint_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    if not is_legacy_torch_archive(resolved):
        with safe_open(str(resolved), framework="pt", device="cpu") as reader:
            meta = reader.metadata() or {}
            payload_json = meta.get("payload_json")
            if payload_json is not None:
                tree = json.loads(payload_json)
            else:
                sidecar = resolved.with_suffix(".meta.json")
                if not sidecar.is_file():
                    return {}
                raw_meta = json.loads(sidecar.read_text(encoding="utf-8"))
                tree = raw_meta.get("payload", raw_meta)
            return _decode_tree(tree, lambda _k: None)
    return torch.load(resolved, map_location="cpu", mmap=True, weights_only=False)
