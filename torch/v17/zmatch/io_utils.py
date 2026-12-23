from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
import os
import threading
from typing import TypeVar

import cv2
import numpy as np

T = TypeVar("T")
R = TypeVar("R")

def _reset_cache_locks() -> None:
    global _CACHE_LOCK, _DECODE_LOCKS
    _CACHE_LOCK = threading.Lock()
    _DECODE_LOCKS = tuple(threading.Lock() for _ in range(64))


_reset_cache_locks()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_cache_locks)

_RGB_CACHE: OrderedDict[str, tuple[np.ndarray, int]] = OrderedDict()
_RGB_CACHE_BYTES = 0
_RGB_CACHE_LIMIT_BYTES: int | None = None
_HALF_RGB_CACHE: OrderedDict[str, tuple[np.ndarray, int, int, int]] = OrderedDict()
_HALF_RGB_CACHE_BYTES = 0
_HALF_RGB_CACHE_LIMIT_BYTES: int | None = None
# Tier0b uses full LRU membership to decide whether to run its coarse filter.
# Reuse evicted pixels without making them visible to that decision.
_RGB_SPILL: dict[str, np.ndarray] = {}
_RGB_SPILL_BYTES = 0


def _detect_avail_mb() -> int:
    avail_mb = 8192
    if os.name == "nt":
        try:
            import ctypes

            class _MemStat(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MemStat()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                avail_mb = max(512, int(min(st.ullAvailPhys, st.ullAvailPageFile) // (1024 * 1024)))
        except Exception:
            pass
        return avail_mb
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    avail_mb = int(ln.split()[1]) // 1024
                    break
    except OSError:
        pass
    for cg_path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(cg_path, encoding="utf-8") as cf:
                raw_cg = cf.read().strip()
            if raw_cg.isdigit():
                cg_mb = int(raw_cg) // (1024 * 1024)
                if 256 <= cg_mb < 1024 * 1024:
                    avail_mb = min(avail_mb, cg_mb)
                    break
        except OSError:
            pass
    return avail_mb


def _resolve_cache_limits() -> tuple[int, int]:
    global _RGB_CACHE_LIMIT_BYTES, _HALF_RGB_CACHE_LIMIT_BYTES
    with _CACHE_LOCK:
        if _RGB_CACHE_LIMIT_BYTES is not None and _HALF_RGB_CACHE_LIMIT_BYTES is not None:
            return _RGB_CACHE_LIMIT_BYTES, _HALF_RGB_CACHE_LIMIT_BYTES
        raw = os.environ.get("ZM_IMG_CACHE_MB")
        if raw is not None and raw.strip() != "":
            mb = max(0, int(raw))
        else:
            avail = _detect_avail_mb()
            if os.name != "nt" and avail >= 50000:
                mb = min(28672, max(0, int(avail * 0.45)))
            elif os.name != "nt" and avail >= 40960:
                mb = min(20480, max(0, int(avail * 0.32)))
            else:
                mb = min(6144, max(0, int(avail * (0.06 if avail < 6144 else 0.15))))
        total_b = mb * 1024 * 1024
        half_b = int(total_b * 0.35) if total_b >= 128 * 1024 * 1024 else 0
        _HALF_RGB_CACHE_LIMIT_BYTES = half_b
        _RGB_CACHE_LIMIT_BYTES = total_b - half_b
        return _RGB_CACHE_LIMIT_BYTES, _HALF_RGB_CACHE_LIMIT_BYTES


def _trim_rgb_spill(total_limit: int) -> None:
    global _RGB_SPILL_BYTES
    # Keep the oldest evictions for the next scan instead of cycling them out.
    while _RGB_SPILL and _RGB_CACHE_BYTES + _HALF_RGB_CACHE_BYTES + _RGB_SPILL_BYTES > total_limit:
        _, rgb = _RGB_SPILL.popitem()
        _RGB_SPILL_BYTES -= rgb.nbytes


def clear_rgb_cache() -> None:
    global _RGB_CACHE_BYTES, _RGB_CACHE_LIMIT_BYTES, _HALF_RGB_CACHE_BYTES, _HALF_RGB_CACHE_LIMIT_BYTES
    global _RGB_SPILL_BYTES
    with _CACHE_LOCK:
        _RGB_SPILL.clear()
        _RGB_SPILL_BYTES = 0
        _RGB_CACHE.clear()
        _RGB_CACHE_BYTES = 0
        _RGB_CACHE_LIMIT_BYTES = None
        _HALF_RGB_CACHE.clear()
        _HALF_RGB_CACHE_BYTES = 0
        _HALF_RGB_CACHE_LIMIT_BYTES = None


def _evict_rgb_cache() -> None:
    global _RGB_CACHE_BYTES, _HALF_RGB_CACHE_BYTES, _RGB_SPILL_BYTES
    with _CACHE_LOCK:
        _RGB_SPILL.clear()
        _RGB_SPILL_BYTES = 0
        _RGB_CACHE.clear()
        _RGB_CACHE_BYTES = 0
        _HALF_RGB_CACHE.clear()
        _HALF_RGB_CACHE_BYTES = 0


def is_rgb_cached(path: str) -> bool:
    with _CACHE_LOCK:
        return path in _RGB_CACHE


def _imread_fast(path: str, flag: int) -> np.ndarray | None:
    if os.name != "nt" and path.isascii():
        try:
            img = cv2.imread(path, flag)
            if img is not None and img.size > 0:
                return img
        except (cv2.error, MemoryError):
            _evict_rgb_cache()
            try:
                img = cv2.imread(path, flag)
                if img is not None and img.size > 0:
                    return img
            except (cv2.error, MemoryError):
                pass
    try:
        buf = np.fromfile(path, np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    try:
        img = cv2.imdecode(buf, flag)
    except (cv2.error, MemoryError):
        _evict_rgb_cache()
        img = cv2.imdecode(buf, flag)
    return img


def read_rgb(path: str, *, retain_evicted: bool = False) -> np.ndarray | None:
    with _DECODE_LOCKS[hash(path) % len(_DECODE_LOCKS)]:
        return _read_rgb(path, retain_evicted=retain_evicted)


def _read_rgb(path: str, *, retain_evicted: bool = False) -> np.ndarray | None:
    global _RGB_CACHE_BYTES, _RGB_SPILL_BYTES
    limit, half_limit = _resolve_cache_limits()
    rgb = None
    if limit > 0:
        with _CACHE_LOCK:
            hit = _RGB_CACHE.get(path)
            if hit is not None:
                _RGB_CACHE.move_to_end(path)
                return hit[0]
            rgb = _RGB_SPILL.pop(path, None)
            if rgb is not None:
                _RGB_SPILL_BYTES -= rgb.nbytes
    if rgb is None:
        img = _imread_fast(path, cv2.IMREAD_COLOR)
        if img is None:
            return None
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB, dst=img)
    if limit > 0:
        nb = int(rgb.nbytes)
        if nb <= limit:
            with _CACHE_LOCK:
                # The separately budgeted half decode can outlive the full image between passes.
                old = _RGB_CACHE.pop(path, None)
                if old is not None:
                    _RGB_CACHE_BYTES -= old[1]
                _RGB_CACHE[path] = (rgb, nb)
                _RGB_CACHE_BYTES += nb
                while _RGB_CACHE_BYTES > limit and len(_RGB_CACHE) > 1:
                    ev_path, (ev_rgb, ev_b) = _RGB_CACHE.popitem(last=False)
                    _RGB_CACHE_BYTES -= ev_b
                    if retain_evicted:
                        _RGB_SPILL[ev_path] = ev_rgb
                        _RGB_SPILL_BYTES += ev_b
                _trim_rgb_spill(limit + half_limit)
    return rgb


def read_rgb_half(path: str, expected_w: int = 0, expected_h: int = 0) -> tuple[np.ndarray | None, int, int]:
    with _DECODE_LOCKS[hash(path) % len(_DECODE_LOCKS)]:
        return _read_rgb_half(path, expected_w, expected_h)


def _read_rgb_half(path: str, expected_w: int, expected_h: int) -> tuple[np.ndarray | None, int, int]:
    global _HALF_RGB_CACHE_BYTES
    limit, half_limit = _resolve_cache_limits()
    if limit > 0 or half_limit > 0:
        with _CACHE_LOCK:
            hit = _RGB_CACHE.get(path)
            if hit is not None:
                _RGB_CACHE.move_to_end(path)
                arr = hit[0]
                return arr, int(arr.shape[1]), int(arr.shape[0])
            hhit = _HALF_RGB_CACHE.get(path)
            if hhit is not None:
                _HALF_RGB_CACHE.move_to_end(path)
                return hhit[0], hhit[1], hhit[2]
    if path.lower().endswith((".jpg", ".jpeg")) and expected_w >= 1024 and expected_h >= 1024:
        img = _imread_fast(path, cv2.IMREAD_REDUCED_COLOR_2)
        if (
            img is not None
            and abs(img.shape[1] * 2 - expected_w) <= 2
            and abs(img.shape[0] * 2 - expected_h) <= 2
        ):
            rgb_h = cv2.cvtColor(img, cv2.COLOR_BGR2RGB, dst=img)
            if half_limit > 0:
                nb = int(rgb_h.nbytes)
                if nb <= half_limit:
                    with _CACHE_LOCK:
                        old = _HALF_RGB_CACHE.pop(path, None)
                        if old is not None:
                            _HALF_RGB_CACHE_BYTES -= old[3]
                        _HALF_RGB_CACHE[path] = (rgb_h, int(expected_w), int(expected_h), nb)
                        _HALF_RGB_CACHE_BYTES += nb
                        while _HALF_RGB_CACHE_BYTES > half_limit and len(_HALF_RGB_CACHE) > 1:
                            _, (_, _, _, ev_b) = _HALF_RGB_CACHE.popitem(last=False)
                            _HALF_RGB_CACHE_BYTES -= ev_b
                        _trim_rgb_spill(limit + half_limit)
            return rgb_h, int(expected_w), int(expected_h)
    rgb = _read_rgb(path)
    if rgb is None:
        return None, 0, 0
    return rgb, int(rgb.shape[1]), int(rgb.shape[0])


def read_gray(path: str) -> np.ndarray | None:
    return _imread_fast(path, cv2.IMREAD_GRAYSCALE)


def sanitize_rgb(img: np.ndarray | None, fallback_size: int = 128) -> np.ndarray:
    side = max(1, int(fallback_size))
    if img is None or img.size == 0:
        return np.zeros((side, side, 3), dtype=np.uint8)
    arr = img
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        return np.zeros((side, side, 3), dtype=np.uint8)
    return np.ascontiguousarray(arr)


def prefetch(
    pool: ThreadPoolExecutor, fn: Callable[[T], R], items: Iterable[T], ahead: int
) -> Iterator[R]:
    queue = deque()
    it = iter(items)
    limit = max(1, ahead)
    for item in it:
        queue.append(pool.submit(fn, item))
        if len(queue) >= limit:
            break
    while queue:
        result = queue.popleft().result()
        for item in it:
            queue.append(pool.submit(fn, item))
            break
        yield result
