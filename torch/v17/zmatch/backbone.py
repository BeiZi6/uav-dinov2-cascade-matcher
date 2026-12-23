from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextlib import nullcontext
import ctypes
import math
import os
import sys
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F


class PinnedBufferPool:
    """Thread-safe reusable pinned host buffer pool (eliminates per-batch cudaHostAlloc GPU stalls)."""

    def __init__(self, max_cached: int = 16) -> None:
        self._lock = threading.Lock()
        self._free: list[torch.Tensor] = []
        self._max = max_cached

    def copy_async(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nbytes = int(src.numel() * src.element_size())
        raw: torch.Tensor | None = None
        if nbytes > 0:
            with self._lock:
                best_i = -1
                best_n = 1 << 60
                for idx, buf in enumerate(self._free):
                    bn = int(buf.numel())
                    if nbytes <= bn < best_n:
                        best_n = bn
                        best_i = idx
                if best_i >= 0:
                    raw = self._free.pop(best_i)
        if raw is None:
            alloc_n = max(65536, int(nbytes * 1.25))
            raw = torch.empty((alloc_n,), dtype=torch.uint8, pin_memory=True)
        view = raw[:nbytes].view(src.dtype).view(src.shape)
        view.copy_(src, non_blocking=True)
        return view, raw

    def release(self, raw: torch.Tensor | None) -> None:
        if raw is None:
            return
        with self._lock:
            if len(self._free) < self._max:
                self._free.append(raw)


_GPU_TOTAL_GIB_CACHE: dict[int, float] = {}
_HOST_TOTAL_GIB_CACHE: float | None = None
_CUDNN_SDP_OK_CACHE: dict[int, bool] = {}
_FP8_E4M3_MAX: float = 448.0


def gpu_total_gib(device: torch.device | str | None = None) -> float:
    if not torch.cuda.is_available():
        return 0.0
    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda":
            return 0.0
        idx = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
    else:
        idx = int(torch.cuda.current_device())
    cached = _GPU_TOTAL_GIB_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        val = float(torch.cuda.get_device_properties(idx).total_memory) / float(1024 ** 3)
    except Exception:
        val = 0.0
    _GPU_TOTAL_GIB_CACHE[idx] = val
    return val


def gpu_free_gib(device: torch.device | str | None = None) -> float:
    tot = gpu_total_gib(device)
    if tot <= 0.0:
        return 0.0
    try:
        alloc_gib = float(torch.cuda.memory_allocated(device)) / float(1024 ** 3)
        # Account for ~2.0 GiB CUDA/driver context overhead; cached reserved blocks are reusable
        # under expandable_segments:True so reserved fragmentation should not starve caches.
        return max(0.0, tot - alloc_gib - 2.0)
    except Exception:
        return 0.0


def is_high_vram(device: torch.device | str | None = None, min_gib: float = 16.0) -> bool:
    return gpu_total_gib(device) >= float(min_gib)


def maybe_empty_cache(device: torch.device | str | None = None, min_free_gib: float = 2.5) -> None:
    if not torch.cuda.is_available():
        return
    if device is not None and torch.device(device).type != "cuda":
        return
    tot = gpu_total_gib(device)
    if tot <= 0.0:
        return
    try:
        res_gib = float(torch.cuda.memory_reserved(device)) / float(1024 ** 3)
        alloc_gib = float(torch.cuda.memory_allocated(device)) / float(1024 ** 3)
    except Exception:
        return
    # Only flush the caching allocator when reserved headroom is genuinely tight and reclaimable.
    if (tot - res_gib) >= float(min_free_gib) or (res_gib - alloc_gib) < 1.0:
        return
    torch.cuda.empty_cache()


def _cgroup_memory_limit_gib() -> float | None:
    if os.name == "nt":
        return None
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
            if not raw or raw == "max":
                continue
            val = int(raw)
            if 0 < val < (1 << 50):
                return float(val) / float(1024 ** 3)
        except Exception:
            continue
    return None


def host_total_gib() -> float:
    global _HOST_TOTAL_GIB_CACHE
    if _HOST_TOTAL_GIB_CACHE is not None:
        return _HOST_TOTAL_GIB_CACHE
    val = 0.0
    try:
        if os.name == "nt":
            class _MEMSTAT(ctypes.Structure):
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
            st = _MEMSTAT()
            st.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                val = float(st.ullTotalPhys) / float(1024 ** 3)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            psize = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and psize > 0:
                val = float(pages * psize) / float(1024 ** 3)
            cg = _cgroup_memory_limit_gib()
            if cg is not None and (val <= 0.0 or cg < val):
                val = cg
    except Exception:
        val = 0.0
    _HOST_TOTAL_GIB_CACHE = val
    return val


def load_state_cpu(path: str) -> dict[str, torch.Tensor]:
    """Load checkpoint state_dict on CPU using mmap + async OS page-cache prefetch when supported."""
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
            finally:
                os.close(fd)
        except OSError:
            pass
    want_mmap = os.environ.get("ZM_LOAD_MMAP", "1").strip().lower() not in ("0", "false", "no", "off")
    if want_mmap:
        try:
            return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except TypeError:
            pass
    return torch.load(path, map_location="cpu", weights_only=True)


def want_cudnn_sdp(device: torch.device) -> bool:
    """Return True only when cuDNN SDPA is explicitly opted in via ZM_CUDNN_SDP=1 and verified."""
    if device.type != "cuda" or not torch.cuda.is_available() or not bool(torch.backends.cudnn.enabled):
        return False
    raw = (os.environ.get("ZM_CUDNN_SDP") or "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return False
    idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    cached = _CUDNN_SDP_OK_CACHE.get(idx)
    if cached is not None:
        return cached
    ok = False
    try:
        if torch.cuda.get_device_capability(idx) >= (8, 9):
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(True)
            from torch.nn.attention import SDPBackend, sdpa_kernel

            q = torch.empty((1, 1, 16, 64), device=device, dtype=torch.float16)
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                _ = F.scaled_dot_product_attention(q, q, q)
            ok = True
    except Exception:
        ok = False
    _CUDNN_SDP_OK_CACHE[idx] = ok
    return ok


def sdpa_priority_ctx(use_cudnn: bool):
    """Context manager prioritizing cuDNN SDPA with graceful fallback to Flash/MemEff/Math."""
    if not use_cudnn:
        return nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        order = [
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]
        try:
            return sdpa_kernel(order, set_priority=True)
        except TypeError:
            return sdpa_kernel(order)
    except Exception:
        return nullcontext()


class GpuImgCache:
    """Bounded LRU cache of uint8 (1, 3, H, W) gallery images in CUDA VRAM (24 GB-aware)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: OrderedDict[tuple[str, bool], tuple[torch.Tensor, int, int, int]] = OrderedDict()
        self._bytes = 0
        self._limit_bytes: int | None = None

    def _get_limit(self, device: torch.device) -> int:
        if self._limit_bytes is not None:
            return self._limit_bytes
        raw = os.environ.get("ZM_GPU_IMG_CACHE_MB")
        if raw is not None and raw.strip() != "":
            mb = max(0, int(raw))
        else:
            mb = 1536 if is_high_vram(device, 16.0) else 0
        self._limit_bytes = mb * 1024 * 1024
        return self._limit_bytes

    def enabled(self, device: torch.device) -> bool:
        return device.type == "cuda" and self._get_limit(device) > 0

    def get(self, path: str, want_half: bool, device: torch.device) -> tuple[torch.Tensor, int, int] | None:
        if device.type != "cuda" or self._get_limit(device) <= 0:
            return None
        dev_idx = device.index
        with self._lock:
            hit = self._items.get((path, want_half))
            if hit is not None and hit[0].device.type == "cuda" and (dev_idx is None or hit[0].device.index == dev_idx):
                self._items.move_to_end((path, want_half))
                return hit[0], hit[1], hit[2]
            if want_half:
                hit_f = self._items.get((path, False))
                if hit_f is not None and hit_f[0].device.type == "cuda" and (dev_idx is None or hit_f[0].device.index == dev_idx):
                    self._items.move_to_end((path, False))
                    return hit_f[0], hit_f[1], hit_f[2]
        return None

    def put(self, path: str, is_half: bool, img_gpu: torch.Tensor, orig_w: int, orig_h: int) -> None:
        dev = img_gpu.device
        if dev.type != "cuda" or img_gpu.dtype != torch.uint8:
            return
        lim = self._get_limit(dev)
        if lim <= 0:
            return
        nb = int(img_gpu.numel() * img_gpu.element_size())
        if nb <= 0 or nb > lim // 2:
            return
        if gpu_free_gib(dev) < 5.0:
            return
        key = (path, bool(is_half))
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= old[3]
            while self._items and self._bytes + nb > lim:
                _, (_, _, _, ev_b) = self._items.popitem(last=False)
                self._bytes -= ev_b
            self._items[key] = (img_gpu, int(orig_w), int(orig_h), nb)
            self._bytes += nb

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0
            self._limit_bytes = None


GPU_IMG_CACHE = GpuImgCache()


def _make_layer_weights(count: int, preset3: tuple[float, float, float], power: float) -> tuple[float, ...]:
    if count == 1:
        return (1.0,)
    if count == 3:
        return preset3
    raw = [(i + 1) ** power for i in range(count)]
    total = sum(raw)
    return tuple(v / total for v in raw)


def _resolve_checkpoint(models_dir: str, ckpt_override: str | None) -> str:
    if ckpt_override:
        if os.path.isabs(ckpt_override):
            return ckpt_override
        return os.path.join(models_dir, ckpt_override)
    for name in (
        "dinov2_active_fp16.pth",
        "dinov2_vitl14_reg4_fp16.pth",
        "dinov2_vitb14_reg4_fp16.pth",
        "dinov2_vitb14_fp16.pth",
    ):
        cand = os.path.join(models_dir, name)
        if os.path.isfile(cand):
            return cand
    return os.path.join(models_dir, "dinov2_vitb14_fp16.pth")


class _InplaceGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The MLP's first projection has no other consumer during inference.
        return F.gelu(x, out=x)


class _PurePatchEmbed(nn.Module):
    def __init__(self, embed_dim: int, patch_size: int = 14) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)


class _PureLayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _PureAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = (
            self.qkv(x).view(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        )
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        return self.proj(a)


class _PureMlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        F.gelu(h, out=h)
        return self.fc2(h)


class _PureDinoBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_hidden: int, has_ls: bool = True) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _PureAttention(dim, num_heads)
        self.ls1: _PureLayerScale | None = _PureLayerScale(dim) if has_ls else None
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _PureMlp(dim, mlp_hidden)
        self.ls2: _PureLayerScale | None = _PureLayerScale(dim) if has_ls else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.attn(self.norm1(x))
        x = x + (self.ls1(a) if self.ls1 is not None else a)
        m = self.mlp(self.norm2(x))
        return x + (self.ls2(m) if self.ls2 is not None else m)


class _PureDinoNet(nn.Module):
    """Lightweight pure-PyTorch DINOv2 ViT container (zero dinov2/xFormers import overhead)."""

    def __init__(
        self,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_hidden: int,
        pos_len: int,
        num_register_tokens: int,
        has_ls: bool,
        has_mask_token: bool,
        patch_size: int = 14,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_features = embed_dim
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.num_register_tokens = num_register_tokens
        self.interpolate_antialias = num_register_tokens > 0
        self.interpolate_offset = 0.0 if num_register_tokens > 0 else 0.1
        self._on_move: Callable[[torch.device], None] | None = None

        self.patch_embed = _PurePatchEmbed(embed_dim, patch_size=patch_size)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.empty(1, pos_len, embed_dim))
        self.register_tokens: nn.Parameter | None = (
            nn.Parameter(torch.empty(1, num_register_tokens, embed_dim)) if num_register_tokens > 0 else None
        )
        self.blocks = nn.ModuleList(
            [_PureDinoBlock(embed_dim, num_heads, mlp_hidden, has_ls=has_ls) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.mask_token: nn.Parameter | None = (
            nn.Parameter(torch.empty(1, embed_dim)) if has_mask_token else None
        )

    def to(self, *args, **kwargs):  # type: ignore[override]
        old_dev = self.cls_token.device
        ret = super().to(*args, **kwargs)
        new_dev = self.cls_token.device
        if self._on_move is not None and new_dev != old_dev:
            self._on_move(new_dev)
        return ret

    def interpolate_pos_encoding(self, x: torch.Tensor, w: int, h: int) -> torch.Tensor:
        previous_dtype = x.dtype
        npatch = x.shape[1] - 1
        n_pos = self.pos_embed.shape[1] - 1
        if npatch == n_pos and w == h:
            return self.pos_embed.to(previous_dtype)
        pos_embed = self.pos_embed.float()
        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]
        dim = x.shape[-1]
        w0 = w // self.patch_size
        h0 = h // self.patch_size
        m_side = int(math.sqrt(n_pos))
        assert n_pos == m_side * m_side
        kwargs: dict[str, object] = {}
        if self.interpolate_offset:
            sx = float(w0 + self.interpolate_offset) / m_side
            sy = float(h0 + self.interpolate_offset) / m_side
            kwargs["scale_factor"] = (sx, sy)
        else:
            kwargs["size"] = (w0, h0)
        patch_pos_embed = F.interpolate(
            patch_pos_embed.reshape(1, m_side, m_side, dim).permute(0, 3, 1, 2),
            mode="bicubic",
            antialias=self.interpolate_antialias,
            **kwargs,  # type: ignore[arg-type]
        )
        assert (w0, h0) == patch_pos_embed.shape[-2:]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(previous_dtype)


def _can_use_pure_loader(state: dict[str, torch.Tensor]) -> bool:
    if os.environ.get("ZM_DINO_PURE_LOADER", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    required = ("cls_token", "pos_embed", "patch_embed.proj.weight", "norm.weight", "norm.bias", "blocks.0.mlp.fc1.weight")
    if not all(k in state for k in required):
        return False
    # Exclude chunked blocks (blocks.0.0.*) or SwiGLU checkpoints.
    for k in state:
        if k.endswith(".__g8") or k.endswith(".__s8"):
            continue
        if k.startswith("blocks."):
            parts = k.split(".")
            if len(parts) < 3 or not parts[1].isdigit() or parts[2].isdigit():
                return False
    return True


def _unpack_state_to_device(state: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Unpack group-64 INT4/INT8 on the target device, retaining convolution shapes."""
    nb = device.type == "cuda"
    moved: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k.endswith((".__g4", ".__g8", ".__s8")):
            continue
        s8_k = k + ".__s8"
        int4 = k + ".__g4" in state
        scale = state.get(k + (".__g4" if int4 else ".__g8"))
        if scale is not None:
            q = v.to(device=device, non_blocking=nb)
            if int4:
                q = q.view(torch.int8)
                q = torch.stack(((q << 4) >> 4, q >> 4), -1).flatten(1)
            sc = scale.to(device=device, dtype=torch.float16, non_blocking=nb)
            moved[k] = (q.reshape(*sc.shape, -1).half() * sc.unsqueeze(-1)).reshape(q.shape)
        elif s8_k in state:
            q_g = v.to(device=device, non_blocking=nb)
            s_g = state[s8_k].to(device=device, dtype=torch.float16, non_blocking=nb)
            moved[k] = q_g.half() * s_g[:, None]
        else:
            if v.device == device and v.dtype == torch.float16:
                moved[k] = v
            else:
                moved[k] = v.to(device=device, dtype=torch.float16, non_blocking=nb)
    return moved


def _build_pure_net(state: dict[str, torch.Tensor], device: torch.device) -> _PureDinoNet:
    embed_dim = int(state["cls_token"].shape[-1])
    num_heads = {384: 6, 768: 12, 1024: 16}.get(embed_dim)
    if num_heads is None:
        raise ValueError(f"Unsupported DINOv2 embed_dim {embed_dim}")
    depth = 0
    for k in state:
        if k.endswith(".__g8") or k.endswith(".__s8"):
            continue
        if k.startswith("blocks."):
            idx = int(k.split(".")[1])
            if idx + 1 > depth:
                depth = idx + 1
    mlp_hidden = int(state["blocks.0.mlp.fc1.weight"].shape[0])
    pos_len = int(state["pos_embed"].shape[1])
    num_reg = int(state["register_tokens"].shape[1]) if "register_tokens" in state else 0
    has_ls = "blocks.0.ls1.gamma" in state
    has_mask = "mask_token" in state

    # Move state tensors onto target device in fp16 before assign=True to avoid meta->device extra pass.
    moved = _unpack_state_to_device(state, device)

    with torch.device("meta"):
        net = _PureDinoNet(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_hidden=mlp_hidden,
            pos_len=pos_len,
            num_register_tokens=num_reg,
            has_ls=has_ls,
            has_mask_token=has_mask,
            patch_size=14,
        )
    net.load_state_dict(moved, strict=True, assign=True)
    return net.eval()


def _quantize_weight_fp8(w_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    am = w_nk.abs().amax().float().clamp(min=1e-12)
    sc = (am / _FP8_E4M3_MAX).reshape(1)
    w8_t = (w_nk.float() * (_FP8_E4M3_MAX / am)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).t()
    return w8_t, sc


def _resolve_fp8_mode(device: torch.device) -> str:
    raw = (os.environ.get("ZM_FP8_DINO") or "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if device.type != "cuda" or not torch.cuda.is_available():
        return "off"
    if not (hasattr(torch, "_scaled_mm") and hasattr(torch, "float8_e4m3fn")):
        return "off"
    try:
        idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
        if torch.cuda.get_device_capability(idx) < (8, 9):
            return "off"
    except Exception:
        return "off"
    if raw in ("fc1",):
        return "fc1"
    if raw in ("qkv_fc1", "qkv+fc1"):
        return "qkv_fc1"
    if raw in ("mlp",):
        return "mlp"
    if raw in ("1", "true", "yes", "on", "all"):
        return "all"
    return "off"


class DinoBackbone:
    @staticmethod
    def preload_cpu_state(models_dir: str, ckpt: str | None = None) -> tuple[str, dict[str, torch.Tensor]]:
        ckpt_path = _resolve_checkpoint(models_dir, ckpt)
        state = load_state_cpu(ckpt_path)
        return ckpt_path, state

    def __init__(
        self,
        models_dir: str,
        layers: Sequence[int] | None = None,
        device: str = "cuda",
        ckpt: str | None = None,
        preloaded_state: dict[str, torch.Tensor] | None = None,
    ) -> None:
        ckpt_path = _resolve_checkpoint(models_dir, ckpt)
        self.device = torch.device(device)
        if preloaded_state is not None:
            state = preloaded_state
        else:
            state = load_state_cpu(ckpt_path) if self.device.type == "cuda" else torch.load(
                ckpt_path, map_location=self.device, weights_only=True
            )

        embed_dim = int(state["cls_token"].shape[-1])
        num_reg = int(state["register_tokens"].shape[1]) if "register_tokens" in state else 0

        if _can_use_pure_loader(state):
            net: nn.Module = _build_pure_net(state, self.device)
        else:
            if models_dir not in sys.path:
                sys.path.insert(0, models_dir)
            from dinov2.models.vision_transformer import vit_base, vit_large, vit_small

            builders = {384: vit_small, 768: vit_base, 1024: vit_large}
            if embed_dim not in builders:
                raise ValueError(f"Unsupported DINOv2 embed_dim {embed_dim} in {ckpt_path}")
            with torch.device("meta"):
                net = builders[embed_dim](
                    patch_size=14,
                    img_size=518,
                    init_values=1.0,
                    act_layer=_InplaceGELU,
                    block_chunks=0,
                    num_register_tokens=num_reg,
                    interpolate_antialias=num_reg > 0,
                    interpolate_offset=0.0 if num_reg > 0 else 0.1,
                )
            net.load_state_dict(state, strict=True, assign=True)
            net = net.to(device=self.device, dtype=torch.float16).eval()

        self.ckpt_path: str = ckpt_path
        self.num_register_tokens: int = num_reg
        self._patch_start: int = 1 + num_reg
        self.net = net
        self.embed_dim: int = int(self.net.embed_dim)
        self.global_dim: int = self.embed_dim * 2

        depth = len(self.net.blocks)
        max_block = depth - 1
        if layers is None:
            layer_tuple = tuple(range(max(0, depth - 3), depth))
        else:
            layer_tuple = tuple(sorted({max(0, min(max_block, int(i))) for i in layers}))
        if not layer_tuple:
            raise ValueError(f"Invalid layer indices {layers} for depth {depth}")
        self.layers: tuple[int, ...] = layer_tuple
        self._layer_set: frozenset[int] = frozenset(layer_tuple)
        self.max_layer: int = layer_tuple[-1]

        self.mean = (
            torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            * 255.0
        )
        self.std = (
            torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            * 255.0
        )
        self._mean_h = self.mean.half()
        self._inv_std_h = (1.0 / self.std).half()

        self._cls_weights = _make_layer_weights(len(self.layers), (0.15, 0.25, 0.60), power=2.0)
        self._patch_weights = _make_layer_weights(len(self.layers), (0.25, 0.35, 0.40), power=0.6)

        self._pos_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._prefix_cache: dict[tuple[int, int, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self._taper_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._fast_blocks: list[tuple] = []
        self._fp8_blocks: list[tuple] = []
        self._fp8_mode: str = "off"
        self._fp8_scale_one: torch.Tensor | None = None
        self._use_cudnn_sdp: bool = False
        self._graph_enabled: bool = False
        self._graph_pool = None
        self._graph_seen: dict[tuple, int] = {}
        self._graphs: OrderedDict[tuple, tuple[torch.cuda.CUDAGraph, torch.Tensor, list[torch.Tensor], torch.Tensor]] = OrderedDict()
        self._graph_max: int = max(0, int(os.environ.get("ZM_DINO_GRAPH_MAX", "16")))

        self._sync_derived_buffers(self.device)
        if isinstance(self.net, _PureDinoNet):
            self.net._on_move = self._on_net_device_move

    def _on_net_device_move(self, new_dev: torch.device) -> None:
        self._graphs.clear()
        self._graph_seen.clear()
        self._graph_pool = None
        self._pos_cache.clear()
        self._prefix_cache.clear()
        if new_dev.type == "cuda":
            self.device = new_dev
            self.mean = self.mean.to(device=new_dev)
            self.std = self.std.to(device=new_dev)
            self._mean_h = self._mean_h.to(device=new_dev)
            self._inv_std_h = self._inv_std_h.to(device=new_dev)
            self._taper_cache.clear()
            self._sync_derived_buffers(new_dev)
        else:
            # Release GPU-resident derived copies when parked to CPU.
            self._fast_blocks.clear()
            self._fp8_blocks.clear()
            self._fp8_scale_one = None
            proj = self.net.patch_embed.proj
            self._proj_w = proj.weight.detach().reshape(self.embed_dim, -1).contiguous()
            self._proj_b = proj.bias.detach().contiguous() if proj.bias is not None else None

    def _sync_derived_buffers(self, device: torch.device) -> None:
        proj = self.net.patch_embed.proj
        self._proj_w = proj.weight.detach().reshape(self.embed_dim, -1).contiguous()
        self._proj_b = proj.bias.detach().contiguous() if proj.bias is not None else None
        self._use_cudnn_sdp = want_cudnn_sdp(device)
        self._build_fast_blocks()
        self._fp8_mode = _resolve_fp8_mode(device)
        self._build_fp8_blocks()
        raw_cg = os.environ.get("ZM_DINO_CUDAGRAPH", "0")
        want_cg = raw_cg.strip().lower() not in ("", "0", "false", "no", "off")
        self._graph_enabled = bool(
            want_cg and device.type == "cuda" and self._graph_max > 0 and is_high_vram(device, 16.0)
        )

    def _build_fast_blocks(self) -> None:
        self._fast_blocks.clear()
        self._fuse_ls = (
            self.device.type == "cuda"
            and os.environ.get("ZM_DINO_FUSE_LS", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        for blk in self.net.blocks:
            if not (hasattr(blk, "attn") and hasattr(blk, "mlp") and hasattr(blk, "norm1") and hasattr(blk, "norm2")):
                self._fast_blocks.clear()
                return
            ls1_g = getattr(getattr(blk, "ls1", None), "gamma", None)
            ls2_g = getattr(getattr(blk, "ls2", None), "gamma", None)
            nh = int(blk.attn.num_heads)
            hd = int(self.embed_dim // nh)
            if self._fuse_ls:
                pw = blk.attn.proj.weight.detach()
                pb = blk.attn.proj.bias.detach() if blk.attn.proj.bias is not None else None
                f2w = blk.mlp.fc2.weight.detach()
                f2b = blk.mlp.fc2.bias.detach() if blk.mlp.fc2.bias is not None else None
                pw_f = (pw * ls1_g[:, None]).contiguous() if ls1_g is not None else pw.contiguous()
                pw_t = pw_f.t().contiguous()
                pb_f = (pb * ls1_g).contiguous() if (ls1_g is not None and pb is not None) else pb
                f2w_f = (f2w * ls2_g[:, None]).contiguous() if ls2_g is not None else f2w.contiguous()
                f2w_t = f2w_f.t().contiguous()
                f2b_f = (f2b * ls2_g).contiguous() if (ls2_g is not None and f2b is not None) else f2b
                self._fast_blocks.append((
                    blk.norm1.weight, blk.norm1.bias, float(blk.norm1.eps),
                    blk.attn.qkv.weight, blk.attn.qkv.bias,
                    pw_t, pb_f,
                    pw_f, nh, hd,
                    blk.norm2.weight, blk.norm2.bias, float(blk.norm2.eps),
                    blk.mlp.fc1.weight, blk.mlp.fc1.bias,
                    f2w_t, f2b_f,
                    f2w_f,
                ))
            else:
                self._fast_blocks.append((
                    blk.norm1.weight, blk.norm1.bias, float(blk.norm1.eps),
                    blk.attn.qkv.weight, blk.attn.qkv.bias,
                    blk.attn.proj.weight, blk.attn.proj.bias,
                    ls1_g, nh, hd,
                    blk.norm2.weight, blk.norm2.bias, float(blk.norm2.eps),
                    blk.mlp.fc1.weight, blk.mlp.fc1.bias,
                    blk.mlp.fc2.weight, blk.mlp.fc2.bias,
                    ls2_g,
                ))

    def _build_fp8_blocks(self) -> None:
        self._fp8_blocks.clear()
        self._fp8_scale_one = None
        if self._fp8_mode == "off" or not self._fast_blocks or (self.embed_dim % 16 != 0):
            return
        self._fp8_scale_one = torch.ones((1,), device=self.device, dtype=torch.float32)
        for idx, blk in enumerate(self.net.blocks):
            fb = self._fast_blocks[idx]
            nh = int(blk.attn.num_heads)
            hd = int(self.embed_dim // nh)
            ls1 = getattr(getattr(blk, "ls1", None), "gamma", None)
            ls2 = getattr(getattr(blk, "ls2", None), "gamma", None)
            f1_w8, f1_ws = _quantize_weight_fp8(blk.mlp.fc1.weight.detach())
            if self._fp8_mode == "fc1":
                self._fp8_blocks.append((
                    fb[0], fb[1], fb[2], fb[3], fb[4], fb[5], fb[6], nh, hd,
                    fb[10], fb[11], fb[12], f1_w8, f1_ws, fb[14], fb[15], fb[16],
                ))
            elif self._fp8_mode == "qkv_fc1":
                qkv_w8, qkv_ws = _quantize_weight_fp8(blk.attn.qkv.weight.detach())
                self._fp8_blocks.append((
                    fb[0], fb[1], fb[2], qkv_w8, qkv_ws, fb[4], fb[5], fb[6], nh, hd,
                    fb[10], fb[11], fb[12], f1_w8, f1_ws, fb[14], fb[15], fb[16],
                ))
            elif self._fp8_mode == "mlp":
                f2_w8, f2_ws = _quantize_weight_fp8(blk.mlp.fc2.weight.detach())
                self._fp8_blocks.append((
                    fb[0], fb[1], fb[2], fb[3], fb[4], fb[5], fb[6], nh, hd,
                    fb[10], fb[11], fb[12], f1_w8, f1_ws, fb[14],
                    f2_w8, f2_ws, blk.mlp.fc2.bias.detach() if blk.mlp.fc2.bias is not None else None, ls2,
                ))
            else:
                qkv_w8, qkv_ws = _quantize_weight_fp8(blk.attn.qkv.weight.detach())
                p_w8, p_ws = _quantize_weight_fp8(blk.attn.proj.weight.detach())
                f2_w8, f2_ws = _quantize_weight_fp8(blk.mlp.fc2.weight.detach())
                self._fp8_blocks.append((
                    fb[0], fb[1], fb[2], qkv_w8, qkv_ws, fb[4],
                    p_w8, p_ws, blk.attn.proj.bias.detach() if blk.attn.proj.bias is not None else None, ls1, nh, hd,
                    fb[10], fb[11], fb[12], f1_w8, f1_ws, fb[14],
                    f2_w8, f2_ws, blk.mlp.fc2.bias.detach() if blk.mlp.fc2.bias is not None else None, ls2,
                ))

    def _get_prefix_and_pos_patch(self, H: int, W: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (H, W, dtype)
        cached = self._prefix_cache.get(key)
        if cached is None:
            pos = self._get_pos_embed(H, W, dtype)
            cls_p = self.net.cls_token.to(dtype=dtype) + pos[:, :1]
            if self.net.register_tokens is not None:
                pref = torch.cat((cls_p, self.net.register_tokens.to(dtype=dtype)), dim=1).contiguous()
            else:
                pref = cls_p.contiguous()
            pos_patch = pos[:, 1:].contiguous()
            cached = (pref, pos_patch)
            self._prefix_cache[key] = cached
        return cached

    def _get_pos_embed(self, H: int, W: int, dtype: torch.dtype) -> torch.Tensor:
        key = (H, W)
        pos = self._pos_cache.get(key)
        if pos is None:
            gh, gw = H // 14, W // 14
            dummy = torch.empty((1, 1 + gh * gw, self.embed_dim), device=self.device, dtype=dtype)
            pos = self.net.interpolate_pos_encoding(dummy, H, W).to(dtype=dtype).contiguous()
            self._pos_cache[key] = pos
        return pos if pos.dtype == dtype else pos.to(dtype=dtype)

    def _get_taper(self, gh: int, gw: int) -> torch.Tensor:
        key = (gh, gw)
        taper = self._taper_cache.get(key)
        if taper is None:
            ys = torch.linspace(-0.5 + 0.5 / gh, 0.5 - 0.5 / gh, gh, device=self.device, dtype=torch.float32)
            xs = torch.linspace(-0.5 + 0.5 / gw, 0.5 - 0.5 / gw, gw, device=self.device, dtype=torch.float32)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            r2 = xx * xx + yy * yy
            taper = torch.exp(-0.5 * r2 / (0.65 * 0.65)).reshape(1, gh * gw).contiguous()
            self._taper_cache[key] = taper
        return taper

    def _patch_embed(self, x_half: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x_half.shape
        if H % 14 != 0 or W % 14 != 0:
            raise ValueError(f"Input spatial size {(H, W)} must be divisible by 14")
        gh, gw = H // 14, W // 14
        patches = (
            x_half.reshape(B, C, gh, 14, gw, 14)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(B, gh * gw, C * 196)
        )
        return F.linear(patches, self._proj_w, self._proj_b)

    def _forward_layers_impl(
        self, x_0_255: torch.Tensor, *, patches_only: bool = False
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        B, _, H, W = x_0_255.shape
        x_half = (x_0_255.half() - self._mean_h) * self._inv_std_h
        tokens = self._patch_embed(x_half)
        del x_half
        pref, pos_patch = self._get_prefix_and_pos_patch(H, W, tokens.dtype)
        tokens.add_(pos_patch)
        x = torch.cat((pref.expand(B, -1, -1), tokens), dim=1)
        del tokens
        ps = self._patch_start
        normed_outputs: list[torch.Tensor] = []

        with sdpa_priority_ctx(self._use_cudnn_sdp):
            if self._fp8_blocks and self._fp8_scale_one is not None and x.device == self._fp8_scale_one.device:
                N = x.shape[1]
                C = self.embed_dim
                M = B * N
                M_pad = ((M + 15) // 16) * 16
                pad_rows = M_pad - M
                c_shape = (C,)
                norm_w = self.net.norm.weight
                norm_b = self.net.norm.bias
                norm_eps = float(self.net.norm.eps)
                sa1 = self._fp8_scale_one
                if pad_rows:
                    x_work = torch.zeros((M_pad, C), device=x.device, dtype=x.dtype)
                    x_work[:M] = x.view(M, C)
                else:
                    x_work = x.view(M, C)
                xv = x_work[:M]
                if self._fp8_mode == "fc1":
                    for idx, (
                        n1w, n1b, n1e, qkvw, qkvb, pw_t, pb_f, nh, hd,
                        n2w, n2b, n2e, f1_w8, f1_ws, f1b, f2w_t, f2b_f,
                    ) in enumerate(self._fp8_blocks):
                        h = F.layer_norm(xv, c_shape, n1w, n1b, n1e)
                        q, k, v = F.linear(h, qkvw, qkvb).view(B, N, 3, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
                        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(M, C)
                        if pb_f is not None:
                            xv.add_(pb_f)
                        torch.addmm(xv, a, pw_t, out=xv)
                        h2 = F.layer_norm(x_work, c_shape, n2w, n2b, n2e)
                        h2_8 = h2.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                        m = torch._scaled_mm(
                            h2_8, f1_w8, scale_a=sa1, scale_b=f1_ws, bias=f1b,
                            out_dtype=torch.float16, use_fast_accum=True,
                        )
                        F.gelu(m, out=m)
                        if f2b_f is not None:
                            xv.add_(f2b_f)
                        torch.addmm(xv, m[:M], f2w_t, out=xv)
                        if idx in self._layer_set:
                            x_view = xv.view(B, N, C)
                            src_n = x_view[:, ps:] if patches_only else x_view
                            normed_outputs.append(F.layer_norm(src_n, c_shape, norm_w, norm_b, norm_eps))
                        if idx == self.max_layer:
                            break
                elif self._fp8_mode == "qkv_fc1":
                    for idx, (
                        n1w, n1b, n1e, qkv_w8, qkv_ws, qkvb, pw_t, pb_f, nh, hd,
                        n2w, n2b, n2e, f1_w8, f1_ws, f1b, f2w_t, f2b_f,
                    ) in enumerate(self._fp8_blocks):
                        h = F.layer_norm(x_work, c_shape, n1w, n1b, n1e)
                        h8 = h.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                        qkv = torch._scaled_mm(
                            h8, qkv_w8, scale_a=sa1, scale_b=qkv_ws, bias=qkvb,
                            out_dtype=torch.float16, use_fast_accum=True,
                        )
                        q, k, v = qkv[:M].view(B, N, 3, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
                        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(M, C)
                        if pb_f is not None:
                            xv.add_(pb_f)
                        torch.addmm(xv, a, pw_t, out=xv)
                        h2 = F.layer_norm(x_work, c_shape, n2w, n2b, n2e)
                        h2_8 = h2.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                        m = torch._scaled_mm(
                            h2_8, f1_w8, scale_a=sa1, scale_b=f1_ws, bias=f1b,
                            out_dtype=torch.float16, use_fast_accum=True,
                        )
                        F.gelu(m, out=m)
                        if f2b_f is not None:
                            xv.add_(f2b_f)
                        torch.addmm(xv, m[:M], f2w_t, out=xv)
                        if idx in self._layer_set:
                            x_view = xv.view(B, N, C)
                            src_n = x_view[:, ps:] if patches_only else x_view
                            normed_outputs.append(F.layer_norm(src_n, c_shape, norm_w, norm_b, norm_eps))
                        if idx == self.max_layer:
                            break
                elif self._fp8_mode == "mlp":
                    for idx, (
                        n1w, n1b, n1e, qkvw, qkvb, pw_t, pb_f, nh, hd,
                        n2w, n2b, n2e, f1_w8, f1_ws, f1b, f2_w8, f2_ws, f2b, ls2,
                    ) in enumerate(self._fp8_blocks):
                        h = F.layer_norm(xv, c_shape, n1w, n1b, n1e)
                        q, k, v = F.linear(h, qkvw, qkvb).view(B, N, 3, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
                        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(M, C)
                        if pb_f is not None:
                            xv.add_(pb_f)
                        torch.addmm(xv, a, pw_t, out=xv)
                        h2 = F.layer_norm(x_work, c_shape, n2w, n2b, n2e)
                        h2_8 = h2.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                        m = torch._scaled_mm(
                            h2_8, f1_w8, scale_a=sa1, scale_b=f1_ws, bias=f1b,
                            out_dtype=torch.float16, use_fast_accum=False,
                        )
                        F.gelu(m, out=m)
                        m8 = m.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                        p2 = torch._scaled_mm(
                            m8, f2_w8, scale_a=sa1, scale_b=f2_ws, bias=f2b,
                            out_dtype=torch.float16, use_fast_accum=False,
                        )
                        if ls2 is not None:
                            x_work.addcmul_(p2, ls2)
                        else:
                            x_work.add_(p2)
                        if idx in self._layer_set:
                            x_view = xv.view(B, N, C)
                            src_n = x_view[:, ps:] if patches_only else x_view
                            normed_outputs.append(F.layer_norm(src_n, c_shape, norm_w, norm_b, norm_eps))
                        if idx == self.max_layer:
                            break
                else:
                    for idx, (
                        n1w, n1b, n1e, qkv_w8, qkv_ws, qkvb, p_w8, p_ws, pb, ls1, nh, hd,
                        n2w, n2b, n2e, f1_w8, f1_ws, f1b, f2_w8, f2_ws, f2b, ls2,
                    ) in enumerate(self._fp8_blocks):
                        h = F.layer_norm(x_work, c_shape, n1w, n1b, n1e)
                        h8 = h.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                        qkv = torch._scaled_mm(
                            h8, qkv_w8, scale_a=sa1, scale_b=qkv_ws, bias=qkvb,
                            out_dtype=torch.float16, use_fast_accum=True,
                        )
                        q, k, v = qkv[:M].view(B, N, 3, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
                        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(M, C)
                        ap = F.pad(a, (0, 0, 0, pad_rows)) if pad_rows else a
                        a8 = ap.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                        p = torch._scaled_mm(
                            a8, p_w8, scale_a=sa1, scale_b=p_ws, bias=pb,
                            out_dtype=torch.float16, use_fast_accum=True,
                        )
                        if ls1 is not None:
                            x_work.addcmul_(p, ls1)
                        else:
                            x_work.add_(p)
                        h2 = F.layer_norm(x_work, c_shape, n2w, n2b, n2e)
                        h2_8 = h2.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                        m = torch._scaled_mm(
                            h2_8, f1_w8, scale_a=sa1, scale_b=f1_ws, bias=f1b,
                            out_dtype=torch.float16, use_fast_accum=True,
                        )
                        F.gelu(m, out=m)
                        m8 = m.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                        p2 = torch._scaled_mm(
                            m8, f2_w8, scale_a=sa1, scale_b=f2_ws, bias=f2b,
                            out_dtype=torch.float16, use_fast_accum=True,
                        )
                        if ls2 is not None:
                            x_work.addcmul_(p2, ls2)
                        else:
                            x_work.add_(p2)
                        if idx in self._layer_set:
                            x_view = xv.view(B, N, C)
                            src_n = x_view[:, ps:] if patches_only else x_view
                            normed_outputs.append(F.layer_norm(src_n, c_shape, norm_w, norm_b, norm_eps))
                        if idx == self.max_layer:
                            break
                x = xv.view(B, N, C)
            elif self._fast_blocks and x.device == self._fast_blocks[0][0].device:
                N = x.shape[1]
                C = self.embed_dim
                c_shape = (C,)
                norm_w = self.net.norm.weight
                norm_b = self.net.norm.bias
                norm_eps = float(self.net.norm.eps)
                if self._fuse_ls:
                    x2d = x.view(B * N, C)
                    use_addln = (
                        x.is_cuda
                        and x.dtype == torch.float16
                        and C in (768, 1024)
                        and os.environ.get("ZM_DINO_FUSED_ADDLN", "0") == "1"
                    )
                    kerns_d = None
                    if use_addln:
                        from .t0_native.lg_sp_cuda import dino_add_ln_fp16, get_lg_sp_kernels
                        kerns_d = get_lg_sp_kernels(x.device)
                    if kerns_d is not None:
                        n_blks = len(self._fast_blocks)
                        b0 = self._fast_blocks[0]
                        h = F.layer_norm(x, c_shape, b0[0], b0[1], b0[2])
                        for idx, (
                            n1w, n1b, n1e, qkvw, qkvb, pw_t, pb_f, pw_f, nh, hd,
                            n2w, n2b, n2e, f1w, f1b, f2w_t, f2b_f, f2w_f,
                        ) in enumerate(self._fast_blocks):
                            q, k, v = F.linear(h, qkvw, qkvb).view(B, N, 3, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
                            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B * N, C)
                            p = F.linear(a, pw_f, pb_f)
                            h2 = dino_add_ln_fp16(kerns_d, x2d, p, n2w, n2b, n2e, h_out=h.view(B * N, C))
                            m = F.linear(h2, f1w, f1b)
                            F.gelu(m, out=m)
                            if idx < self.max_layer and idx + 1 < n_blks:
                                nb = self._fast_blocks[idx + 1]
                                p2 = F.linear(m, f2w_f, f2b_f)
                                h = dino_add_ln_fp16(kerns_d, x2d, p2, nb[0], nb[1], nb[2], h_out=h2).view(B, N, C)
                            else:
                                if f2b_f is not None:
                                    x2d.add_(f2b_f)
                                torch.addmm(x2d, m, f2w_t, out=x2d)
                            if idx in self._layer_set:
                                src_n = x[:, ps:] if patches_only else x
                                normed_outputs.append(F.layer_norm(src_n, c_shape, norm_w, norm_b, norm_eps))
                            if idx == self.max_layer:
                                break
                    else:
                        for idx, (
                            n1w, n1b, n1e, qkvw, qkvb, pw_t, pb_f, _, nh, hd,
                            n2w, n2b, n2e, f1w, f1b, f2w_t, f2b_f, _,
                        ) in enumerate(self._fast_blocks):
                            h = F.layer_norm(x, c_shape, n1w, n1b, n1e)
                            q, k, v = F.linear(h, qkvw, qkvb).view(B, N, 3, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
                            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B * N, C)
                            if pb_f is not None:
                                x2d.add_(pb_f)
                            torch.addmm(x2d, a, pw_t, out=x2d)
                            h2 = F.layer_norm(x, c_shape, n2w, n2b, n2e)
                            m = F.linear(h2, f1w, f1b)
                            F.gelu(m, out=m)
                            if f2b_f is not None:
                                x2d.add_(f2b_f)
                            torch.addmm(x2d, m.view(B * N, -1), f2w_t, out=x2d)
                            if idx in self._layer_set:
                                src_n = x[:, ps:] if patches_only else x
                                normed_outputs.append(F.layer_norm(src_n, c_shape, norm_w, norm_b, norm_eps))
                            if idx == self.max_layer:
                                break
                else:
                    for idx, (
                        n1w, n1b, n1e, qkvw, qkvb, pw, pb, ls1, nh, hd,
                        n2w, n2b, n2e, f1w, f1b, f2w, f2b, ls2,
                    ) in enumerate(self._fast_blocks):
                        h = F.layer_norm(x, c_shape, n1w, n1b, n1e)
                        q, k, v = F.linear(h, qkvw, qkvb).view(B, N, 3, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
                        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
                        p = F.linear(a, pw, pb)
                        if ls1 is not None:
                            x.addcmul_(p, ls1)
                        else:
                            x.add_(p)
                        h2 = F.layer_norm(x, c_shape, n2w, n2b, n2e)
                        m = F.linear(h2, f1w, f1b)
                        F.gelu(m, out=m)
                        p2 = F.linear(m, f2w, f2b)
                        if ls2 is not None:
                            x.addcmul_(p2, ls2)
                        else:
                            x.add_(p2)
                        if idx in self._layer_set:
                            src_n = x[:, ps:] if patches_only else x
                            normed_outputs.append(F.layer_norm(src_n, c_shape, norm_w, norm_b, norm_eps))
                        if idx == self.max_layer:
                            break
            else:
                for idx, blk in enumerate(self.net.blocks):
                    x = blk(x)
                    if idx in self._layer_set:
                        src_n = x[:, ps:] if patches_only else x
                        normed_outputs.append(self.net.norm(src_n))
                    if idx == self.max_layer:
                        break

        prenorm_norm = x[:, ps:].float().norm(dim=-1)
        med = prenorm_norm.median(dim=1, keepdim=True).values.clamp(min=1e-3)
        clean = ((2.6 * med - prenorm_norm) / (0.8 * med)).clamp(0.0, 1.0)
        clean = torch.where(clean.sum(dim=1, keepdim=True) < 1.0, torch.ones_like(clean), clean)
        return normed_outputs, clean

    @torch.inference_mode()
    def _forward_layers(
        self, x_0_255: torch.Tensor, *, patches_only: bool = False
    ) -> tuple[list[torch.Tensor], torch.Tensor, int, int]:
        B, C_in, H, W = x_0_255.shape
        gh, gw = H // 14, W // 14
        if (
            self._graph_enabled
            and x_0_255.is_cuda
            and C_in == 3
            and H * W <= 518 * 518
            and self._fast_blocks
            and x_0_255.device == self._fast_blocks[0][0].device
        ):
            hi_v = is_high_vram(x_0_255.device, 16.0)
            max_b = 128 if (H * W <= 196 * 196 or (hi_v and H * W <= 364 * 364)) else (64 if H * W <= 364 * 364 else 8)
            if B <= max_b:
                gkey = (B, H, W, patches_only, x_0_255.dtype)
                entry = self._graphs.get(gkey)
                if entry is not None:
                    self._graphs.move_to_end(gkey)
                    graph, s_in, s_outs, s_clean = entry
                    s_in.copy_(x_0_255)
                    graph.replay()
                    return s_outs, s_clean.clone(), gh, gw
                seen = self._graph_seen.get(gkey, 0) + 1
                self._graph_seen[gkey] = seen
                if (
                    seen >= 2
                    and len(self._graphs) < self._graph_max
                    and gpu_free_gib(x_0_255.device) >= (3.5 if hi_v else 2.2)
                ):
                    # Capture exact shape on 2nd hit into a shared graph memory pool (never evict-thrash).
                    try:
                        _ = self._get_prefix_and_pos_patch(H, W, torch.float16)
                        if self._graph_pool is None:
                            self._graph_pool = torch.cuda.graph_pool_handle()
                        s_in = x_0_255.clone()
                        stream = torch.cuda.Stream(device=x_0_255.device)
                        stream.wait_stream(torch.cuda.current_stream(x_0_255.device))
                        with torch.cuda.stream(stream):
                            _ = self._forward_layers_impl(s_in, patches_only=patches_only)
                        torch.cuda.current_stream(x_0_255.device).wait_stream(stream)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=self._graph_pool):
                            s_outs, s_clean = self._forward_layers_impl(s_in, patches_only=patches_only)
                        self._graphs[gkey] = (graph, s_in, s_outs, s_clean)
                        graph.replay()
                        return s_outs, s_clean.clone(), gh, gw
                    except Exception:
                        self._graph_enabled = False
                        self._graphs.clear()

        normed_outputs, clean = self._forward_layers_impl(x_0_255, patches_only=patches_only)
        return normed_outputs, clean, gh, gw

    def _pool_cls(self, normed_outputs: list[torch.Tensor]) -> torch.Tensor:
        acc = F.normalize(normed_outputs[0][:, 0].float(), dim=-1) * self._cls_weights[0]
        for out, w in zip(normed_outputs[1:], self._cls_weights[1:]):
            acc.add_(F.normalize(out[:, 0].float(), dim=-1), alpha=w)
        return F.normalize(acc, dim=-1)

    def _blend_patches(self, normed_outputs: list[torch.Tensor], *, patches_only: bool = False) -> torch.Tensor:
        ps = 0 if patches_only else self._patch_start
        acc = F.normalize(normed_outputs[0][:, ps:].float(), dim=-1) * self._patch_weights[0]
        for out, w in zip(normed_outputs[1:], self._patch_weights[1:]):
            acc.add_(F.normalize(out[:, ps:].float(), dim=-1), alpha=w)
        return acc

    def _blend_patches_fp16(self, normed_outputs: list[torch.Tensor], *, patches_only: bool = False) -> torch.Tensor:
        ps = 0 if patches_only else self._patch_start
        acc = F.normalize(normed_outputs[0][:, ps:], dim=-1, eps=1e-6) * self._patch_weights[0]
        for out, w in zip(normed_outputs[1:], self._patch_weights[1:]):
            acc.add_(F.normalize(out[:, ps:], dim=-1, eps=1e-6), alpha=w)
        return acc

    @torch.inference_mode()
    def embed_global(self, x_0_255: torch.Tensor) -> torch.Tensor:
        normed_outputs, clean, gh, gw = self._forward_layers(x_0_255)
        cls_vec = self._pool_cls(normed_outputs)
        ps = self._patch_start
        w = clean * self._get_taper(gh, gw)
        w_h = (w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)).half().unsqueeze(1)
        patch_acc = (
            torch.bmm(w_h, F.normalize(normed_outputs[0][:, ps:], dim=-1)).squeeze(1).float()
            * self._patch_weights[0]
        )
        for out, alpha in zip(normed_outputs[1:], self._patch_weights[1:]):
            patch_acc.add_(
                torch.bmm(w_h, F.normalize(out[:, ps:], dim=-1)).squeeze(1).float(),
                alpha=alpha,
            )
        patch_vec = F.normalize(patch_acc, dim=-1)
        return F.normalize(torch.cat((cls_vec, patch_vec), dim=1), dim=-1)

    @torch.inference_mode()
    def extract_dense(self, x_0_255: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normed_outputs, clean, _, _ = self._forward_layers(x_0_255, patches_only=True)
        if (
            normed_outputs[0].dtype == torch.float16
            and os.environ.get("ZM_DINO_FP16_BLEND", "1").strip().lower() not in ("0", "false", "no", "off")
        ):
            blended_h = self._blend_patches_fp16(normed_outputs, patches_only=True)
            return F.normalize(blended_h, dim=-1, eps=1e-6), clean
        blended = self._blend_patches(normed_outputs, patches_only=True)
        return F.normalize(blended, dim=-1).half(), clean

    @torch.inference_mode()
    def extract_global_and_dense(
        self, x_0_255: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normed_outputs, clean, gh, gw = self._forward_layers(x_0_255)
        cls_vec = self._pool_cls(normed_outputs)
        if (
            normed_outputs[0].dtype == torch.float16
            and os.environ.get("ZM_DINO_FP16_BLEND", "1").strip().lower() not in ("0", "false", "no", "off")
        ):
            blended_h = self._blend_patches_fp16(normed_outputs)
            w = clean * self._get_taper(gh, gw)
            w_h = (w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)).half().unsqueeze(1)
            patch_vec = F.normalize(torch.bmm(w_h, blended_h).squeeze(1).float(), dim=-1)
            global_vec = F.normalize(torch.cat((cls_vec, patch_vec), dim=1), dim=-1)
            dense_tokens = F.normalize(blended_h, dim=-1, eps=1e-6)
            return global_vec, dense_tokens, clean
        blended = self._blend_patches(normed_outputs)
        weights = (clean * self._get_taper(gh, gw)).unsqueeze(-1)
        patch_vec = F.normalize((blended * weights).sum(dim=1), dim=-1)
        global_vec = F.normalize(torch.cat((cls_vec, patch_vec), dim=1), dim=-1)
        dense_tokens = F.normalize(blended, dim=-1).half()
        return global_vec, dense_tokens, clean
