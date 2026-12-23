"""24 GB-aware VRAM helpers and persistent cross-stage Tier0 -> Tier1/Tier2 cache registry.

PyTorch 2.6.0+cu124 clean (pure tensor + CUDA memory-info APIs only).
On high-VRAM GPUs (>= 16 GiB, e.g. L4 23 GB / RTX 4090 24 GB) with sufficient Host RAM (>= 24 GiB),
keeps Tier0's GPU-resident 1/8-scale gallery tensors (`~599 MB` for 1,048 12MP images),
compressed JPEG bytes (`~4.2 GB` Host RAM), parsed `JpegHeader420` tables (`~9.5 MB`),
and Linux pinned DMA staging buffer alive past Tier0 so Tier1/Tier2 avoid disk re-reads,
CPU JPEG re-decodes, and redundant H2D transfers.

On 8 GB laptops (< 16 GiB VRAM), defaults to conservative non-persistent behavior and calls
`torch.cuda.empty_cache()` normally. Includes explicit `ensure_vram_headroom()` / `clear_tier0_caches()`
eviction hooks to guarantee VRAM stays safely below watermark (<= 19 GiB on 24 GB GPUs).
"""
from __future__ import annotations

import os
import threading
from typing import Any, Sequence

import torch

_LOCK = threading.RLock()
_TOTAL_VRAM_GIB_CACHE: dict[int, float] = {}

# Persistent cross-stage caches (keyed by gallery image path string)
_SMALLS8_GPU_BY_PATH: dict[str, torch.Tensor] = {}
_SMALLS8_GPU_KEEPALIVE: list[torch.Tensor] = []
_SMALLS8_GPU_BYTES: int = 0

_RAW_BYTES_BY_PATH: dict[str, bytes] = {}
_RAW_BYTES_TOTAL: int = 0

_JPEG_HDR_BY_PATH: dict[str, Any] = {}
_PIN_HOLDER: list[torch.Tensor | None] = [None]

_RGB4_GPU_BY_PATH: dict[str, torch.Tensor] = {}
_RGB4_GPU_BYTES: int = 0
_PRESYNC = None


def register_presync_cache(img_paths: Sequence[str], presync_cache) -> None:
    global _PRESYNC
    with _LOCK:
        presync_cache.key_map = {img_paths[j]: hit for j, hit in presync_cache.key_map.items()}
        _PRESYNC = presync_cache


def get_presync_cache():
    with _LOCK:
        return _PRESYNC


def prune_presync_cache(keep_paths: set[str]) -> None:
    global _PRESYNC
    with _LOCK:
        if _PRESYNC is None:
            return
        # Publish a fresh snapshot so an in-flight decode can finish on the old chunks.
        old = _PRESYNC
        kept = type(old)(old.max_bytes)
        groups = {}
        for path, (cid, slot) in old.key_map.items():
            if path in keep_paths:
                groups.setdefault(cid, {})[path] = slot
        try:
            for cid, slots in groups.items():
                chunk = old.chunks[cid]
                if len(slots) == chunk.n_b:
                    kept.add_chunk(chunk, slots)
                else:
                    kept.add_chunk(chunk.select(list(slots.values())), {p: i for i, p in enumerate(slots)})
        except torch.cuda.OutOfMemoryError:
            _PRESYNC = None
            return
        _PRESYNC = kept if kept.key_map else None


def release_presync_cache(device: torch.device | None = None) -> int:
    global _PRESYNC
    with _LOCK:
        if _PRESYNC is None:
            return 0
        freed = _PRESYNC.used_bytes
        _PRESYNC = None
    if device is not None and device.type == "cuda":
        maybe_empty_cache(device)
    return freed


def gpu_total_vram_gib(device: torch.device | None) -> float:
    """Return cached total VRAM in GiB (queried at most once per device index)."""
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    try:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        hit = _TOTAL_VRAM_GIB_CACHE.get(idx)
        if hit is not None:
            return hit
        val = float(torch.cuda.get_device_properties(idx).total_memory) / float(1024 ** 3)
        _TOTAL_VRAM_GIB_CACHE[idx] = val
        return val
    except Exception:
        return 0.0


def gpu_free_vram_gib(device: torch.device | None) -> float:
    """Return effective free VRAM in GiB (OS free + PyTorch allocator reusable pool)."""
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    try:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        free_b, _ = torch.cuda.mem_get_info(idx)
        pool_free = max(0, int(torch.cuda.memory_reserved(idx)) - int(torch.cuda.memory_allocated(idx)))
        return float(free_b + pool_free) / float(1024 ** 3)
    except Exception:
        return 0.0


def _fast_headroom_ok(device: torch.device, min_free_gib: float) -> bool:
    """Zero-ioctl fast headroom check using cached total VRAM and in-process allocator stats."""
    tot = gpu_total_vram_gib(device)
    if tot <= 0.0:
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    alloc_gib = float(torch.cuda.memory_allocated(idx)) / float(1024 ** 3)
    res_gib = float(torch.cuda.memory_reserved(idx)) / float(1024 ** 3)
    # Under expandable_segments:True, reserved-but-unallocated blocks are reusable immediately.
    if (tot - alloc_gib) >= (min_free_gib + 2.0) and ((tot - res_gib) >= 2.5 or (res_gib - alloc_gib) < 1.0):
        return True
    return False


def is_high_vram(device: torch.device | None) -> bool:
    """Return True when total VRAM >= 16 GiB (overridable via ZM_HIGH_VRAM=0/1)."""
    if device is None or device.type != "cuda":
        return False
    raw = os.environ.get("ZM_HIGH_VRAM")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return gpu_total_vram_gib(device) >= 16.0


def maybe_empty_cache(device: torch.device | None, min_free_gib: float = 4.0) -> None:
    """Avoid expensive device-syncing `empty_cache()` stalls when >= min_free_gib VRAM is free on >=16 GiB GPUs."""
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return
    if is_high_vram(device) and _fast_headroom_ok(device, min_free_gib):
        return
    torch.cuda.empty_cache()


def should_persist_tier0_caches(device: torch.device | None, avail_host_mb: int) -> bool:
    raw = os.environ.get("ZM_T0_PERSIST_CACHE")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return is_high_vram(device) and avail_host_mb >= 24576


def register_tier0_caches(
    img_paths: Sequence[str],
    gpu_smalls8_batches: Sequence[tuple[tuple[int, int, int, int], list[int], torch.Tensor]] | None,
    raw_bytes_cache: dict[int, bytes] | None,
    jpeg_hdr_cache: dict[int, Any] | None,
    pin_holder: list[torch.Tensor | None] | None,
    device: torch.device | None,
    max_smalls8_gpu_bytes: int = 2 * 1024 * 1024 * 1024,
) -> dict[str, int]:
    """Persist Tier0 GPU smalls8 tensors, compressed JPEG bytes, parsed headers, and pinned staging buffer."""
    global _SMALLS8_GPU_BYTES, _RAW_BYTES_TOTAL
    with _LOCK:
        _SMALLS8_GPU_BY_PATH.clear()
        _SMALLS8_GPU_KEEPALIVE.clear()
        _SMALLS8_GPU_BYTES = 0
        _RAW_BYTES_BY_PATH.clear()
        _RAW_BYTES_TOTAL = 0
        _JPEG_HDR_BY_PATH.clear()
        _RGB4_GPU_BY_PATH.clear()

        if gpu_smalls8_batches and device is not None and device.type == "cuda":
            kept_b = 0
            for _, b_js, img_u8_g in gpu_smalls8_batches:
                nb = int(img_u8_g.numel() * img_u8_g.element_size())
                if kept_b + nb > max_smalls8_gpu_bytes:
                    break
                _SMALLS8_GPU_KEEPALIVE.append(img_u8_g)
                kept_b += nb
                for loc_i, j in enumerate(b_js):
                    if 0 <= j < len(img_paths):
                        _SMALLS8_GPU_BY_PATH[img_paths[j]] = img_u8_g[loc_i]
            _SMALLS8_GPU_BYTES = kept_b

        if raw_bytes_cache:
            tot_r = 0
            for j, data in raw_bytes_cache.items():
                if 0 <= j < len(img_paths) and data:
                    _RAW_BYTES_BY_PATH[img_paths[j]] = data
                    tot_r += len(data)
            _RAW_BYTES_TOTAL = tot_r

        if jpeg_hdr_cache:
            for j, hdr in jpeg_hdr_cache.items():
                if 0 <= j < len(img_paths):
                    _JPEG_HDR_BY_PATH[img_paths[j]] = hdr

        if pin_holder is not None and len(pin_holder) > 0 and pin_holder[0] is not None:
            _PIN_HOLDER[0] = pin_holder[0]

        return {
            "n_smalls8_gpu": len(_SMALLS8_GPU_BY_PATH),
            "smalls8_gpu_mb": _SMALLS8_GPU_BYTES // (1024 * 1024),
            "n_raw_bytes": len(_RAW_BYTES_BY_PATH),
            "raw_bytes_mb": _RAW_BYTES_TOTAL // (1024 * 1024),
            "n_jpeg_hdr": len(_JPEG_HDR_BY_PATH),
        }


def get_smalls8_gpu(path: str) -> torch.Tensor | None:
    """Return GPU-resident uint8 `[H8, W8, 3]` tensor if cached from Tier0a, else None."""
    with _LOCK:
        return _SMALLS8_GPU_BY_PATH.get(path)


def get_raw_jpeg_bytes(path: str) -> bytes | None:
    """Return cached compressed JPEG bytes if persisted from Tier0, else None."""
    with _LOCK:
        return _RAW_BYTES_BY_PATH.get(path)


def get_jpeg_hdr_cache() -> dict[str, Any]:
    """Return shared path-keyed `JpegHeader420` cache dict."""
    return _JPEG_HDR_BY_PATH


def get_pin_holder() -> list[torch.Tensor | None]:
    """Return shared reusable pinned host staging buffer holder `[tensor | None]`."""
    return _PIN_HOLDER


def put_rgb4_gpu(path: str, rgb4_hwc: torch.Tensor, max_bytes: int = 2 * 1024 * 1024 * 1024) -> None:
    """Optionally cache a GPU-resident uint8 `[H4, W4, 3]` tensor under watermark `max_bytes`."""
    global _RGB4_GPU_BYTES
    nb = int(rgb4_hwc.numel() * rgb4_hwc.element_size())
    if nb <= 0 or nb > max_bytes:
        return
    with _LOCK:
        old = _RGB4_GPU_BY_PATH.pop(path, None)
        if old is not None:
            _RGB4_GPU_BYTES -= int(old.numel() * old.element_size())
        if _RGB4_GPU_BYTES + nb <= max_bytes:
            _RGB4_GPU_BY_PATH[path] = rgb4_hwc
            _RGB4_GPU_BYTES += nb


def get_rgb4_gpu(path: str) -> torch.Tensor | None:
    with _LOCK:
        return _RGB4_GPU_BY_PATH.get(path)


def release_vram_caches(device: torch.device | None = None) -> int:
    """Release only VRAM-resident caches (`smalls8_gpu`, `rgb4_gpu`), keeping Host RAM caches intact."""
    global _SMALLS8_GPU_BYTES, _RGB4_GPU_BYTES
    with _LOCK:
        freed = _SMALLS8_GPU_BYTES + _RGB4_GPU_BYTES + release_presync_cache()
        _SMALLS8_GPU_BY_PATH.clear()
        _SMALLS8_GPU_KEEPALIVE.clear()
        _SMALLS8_GPU_BYTES = 0
        _RGB4_GPU_BY_PATH.clear()
        _RGB4_GPU_BYTES = 0
    if freed > 0 and device is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return freed


def ensure_vram_headroom(device: torch.device | None, min_free_gib: float = 3.0) -> bool:
    """If free VRAM drops below `min_free_gib`, release GPU caches and return True."""
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return False
    if _fast_headroom_ok(device, min_free_gib):
        return False
    release_vram_caches(device)
    return True


def clear_tier0_caches(device: torch.device | None = None) -> None:
    """Release ALL persisted Tier0 VRAM + Host RAM caches."""
    global _SMALLS8_GPU_BYTES, _RAW_BYTES_TOTAL, _RGB4_GPU_BYTES
    with _LOCK:
        had_vram = (_SMALLS8_GPU_BYTES + _RGB4_GPU_BYTES + release_presync_cache()) > 0
        _SMALLS8_GPU_BY_PATH.clear()
        _SMALLS8_GPU_KEEPALIVE.clear()
        _SMALLS8_GPU_BYTES = 0
        _RAW_BYTES_BY_PATH.clear()
        _RAW_BYTES_TOTAL = 0
        _JPEG_HDR_BY_PATH.clear()
        _RGB4_GPU_BY_PATH.clear()
        _RGB4_GPU_BYTES = 0
        _PIN_HOLDER[0] = None
    if had_vram and device is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
