from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import PinnedBufferPool, _unpack_state_to_device, gpu_free_gib, is_high_vram, load_state_cpu, sdpa_priority_ctx, want_cudnn_sdp
from .geometry import dihedral_vec, prep_patch_tensor, warp_aligned_crop
from .local_geo import _rgb_to_gray_01, _solve_local_geometry
from .t0_native.eloftr_cuda import (
    add_bilinear4x_lrelu_inplace_fp16,
    dw_agg4x4_nhwc_fp16,
    eloftr_dual_softmax_mnn_fp16,
    get_eloftr_kernels,
    ln256_add_fp16,
    maxpool4x4_nhwc_fp16,
    rope2d_fp16,
    warmup_eloftr_kernels_async,
)
from .types import LocalGeoResult, SimilarityTransform
from .warp_verify import extract_canonical_corrs, fit_canonical_similarity


def _conv_bn(in_c: int, out_c: int, kernel_size: int, stride: int, padding: int) -> nn.Sequential:
    seq = nn.Sequential()
    seq.add_module(
        "conv",
        nn.Conv2d(in_c, out_c, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
    )
    seq.add_module("bn", nn.BatchNorm2d(out_c))
    return seq


class RepVGGBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1, deploy: bool = False) -> None:
        super().__init__()
        self.in_channels = in_c
        self.deploy = deploy
        self.nonlinearity = nn.ReLU(inplace=True)
        if deploy:
            self.rbr_reparam = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=True)
        else:
            self.rbr_identity: nn.BatchNorm2d | None = (
                nn.BatchNorm2d(in_c) if out_c == in_c and stride == 1 else None
            )
            self.rbr_dense = _conv_bn(in_c, out_c, 3, stride, 1)
            self.rbr_1x1 = _conv_bn(in_c, out_c, 1, stride, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "rbr_reparam"):
            return self.nonlinearity(self.rbr_reparam(x))
        id_out = self.rbr_identity(x) if self.rbr_identity is not None else 0
        return self.nonlinearity(self.rbr_dense(x) + self.rbr_1x1(x) + id_out)

    def _fuse_bn(self, branch: nn.Module | None) -> tuple[torch.Tensor | float, torch.Tensor | float]:
        if branch is None:
            return 0.0, 0.0
        if isinstance(branch, nn.Sequential):
            kernel = branch.conv.weight.float()
            rm = branch.bn.running_mean.float()
            rv = branch.bn.running_var.float()
            gamma = branch.bn.weight.float()
            beta = branch.bn.bias.float()
            eps = float(branch.bn.eps)
        else:
            assert isinstance(branch, nn.BatchNorm2d)
            kernel = torch.zeros((self.in_channels, self.in_channels, 3, 3), dtype=torch.float32)
            idx = torch.arange(self.in_channels)
            kernel[idx, idx, 1, 1] = 1.0
            rm = branch.running_mean.float()
            rv = branch.running_var.float()
            gamma = branch.weight.float()
            beta = branch.bias.float()
            eps = float(branch.eps)
        std = torch.sqrt(rv + eps)
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - rm * gamma / std

    def switch_to_deploy(self) -> None:
        if hasattr(self, "rbr_reparam"):
            return
        k3, b3 = self._fuse_bn(self.rbr_dense)
        k1, b1 = self._fuse_bn(self.rbr_1x1)
        kid, bid = self._fuse_bn(self.rbr_identity)
        assert isinstance(k3, torch.Tensor) and isinstance(k1, torch.Tensor)
        k_eq = k3 + F.pad(k1, (1, 1, 1, 1)) + (kid if isinstance(kid, torch.Tensor) else 0.0)
        b_eq = b3 + b1 + bid
        c_in = self.rbr_dense.conv.in_channels
        c_out = self.rbr_dense.conv.out_channels
        stride = self.rbr_dense.conv.stride
        self.rbr_reparam = nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=True)
        self.rbr_reparam.weight.data.copy_(k_eq)
        assert isinstance(b_eq, torch.Tensor)
        self.rbr_reparam.bias.data.copy_(b_eq)
        del self.rbr_dense
        del self.rbr_1x1
        if hasattr(self, "rbr_identity"):
            del self.rbr_identity
        self.deploy = True


class RepVGGBackbone(nn.Module):
    def __init__(self, deploy: bool = False) -> None:
        super().__init__()
        self.layer0 = RepVGGBlock(1, 64, stride=2, deploy=deploy)
        self.layer1 = nn.ModuleList([RepVGGBlock(64, 64, stride=1, deploy=deploy) for _ in range(2)])
        self.layer2 = nn.ModuleList(
            [
                RepVGGBlock(64 if i == 0 else 128, 128, stride=2 if i == 0 else 1, deploy=deploy)
                for i in range(4)
            ]
        )
        self.layer3 = nn.ModuleList(
            [
                RepVGGBlock(128 if i == 0 else 256, 256, stride=2 if i == 0 else 1, deploy=deploy)
                for i in range(14)
            ]
        )
        self._use_cl = False
        self._graph_enabled = False
        self._graph_pool = None
        self._graph_seen: dict[tuple, int] = {}
        self._graphs: OrderedDict[tuple, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
        self._graph_max = max(0, int(os.environ.get("ZM_EL_GRAPH_MAX", "16")))

    def configure_cuda_graphs(self, device: torch.device) -> None:
        self._graphs.clear()
        self._graph_seen.clear()
        self._graph_pool = None
        raw = os.environ.get("ZM_EL_CUDAGRAPH", "0")
        want = raw.strip().lower() not in ("", "0", "false", "no", "off")
        self._graph_enabled = bool(want and device.type == "cuda" and self._graph_max > 0 and is_high_vram(device, 16.0))

    def _forward_impl(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bb_wmma = (
            x.is_cuda and x.dtype == torch.float16 and not torch.backends.cudnn.enabled
            and os.environ.get("ZM_EL_BB_WMMA", "0") == "1"
        )
        if bb_wmma:
            from .t0_native.conv3x3_nhwc_cuda import conv3x3_nhwc_cublas
            b, _, h, w = x.shape
            ho, wo = (h + 1) // 2, (w + 1) // 2
            l0c = self.layer0.rbr_reparam
            w0_t = getattr(self, "_w0_t", None)
            if w0_t is None or w0_t.device != x.device or w0_t.dtype != x.dtype:
                w0_t = l0c.weight.detach().reshape(l0c.out_channels, 9).t().contiguous()
                self._w0_t = w0_t
            col0 = F.unfold(x, 3, padding=1, stride=2).transpose(1, 2).reshape(-1, 9)
            out = torch._addmm_activation(l0c.bias, col0, w0_t).view(b, ho, wo, l0c.out_channels)
            del col0
            features = []
            for layer in (self.layer1, self.layer2, self.layer3):
                for blk in layer:
                    out = conv3x3_nhwc_cublas(out, blk.rbr_reparam, allow_wmma=True)
                features.append(out.permute(0, 3, 1, 2))
            return features[2], features[1], features[0]
        # Bypass cuDNN on in_ch=1 layer0: avoids cold NVRTC runtime_compiled JIT and is 1.6x faster on sm_89.
        with torch.backends.cudnn.flags(enabled=False):
            out = self.layer0(x)
        if (out.is_cuda and out.dtype == torch.float16 and not torch.backends.cudnn.enabled
                and os.environ.get("ZM_EL_BB_NHWC", os.environ.get("ZM_EL_NHWC_CUDA", "0")) == "1"):
            from .t0_native.conv3x3_nhwc_cuda import conv3x3_nhwc_cublas
            out = out.permute(0, 2, 3, 1).contiguous()
            features = []
            for layer in (self.layer1, self.layer2, self.layer3):
                for blk in layer:
                    out = conv3x3_nhwc_cublas(out, blk.rbr_reparam)
                features.append(out.permute(0, 3, 1, 2))
            return features[2], features[1], features[0]
        if self._use_cl:
            out = out.to(memory_format=torch.channels_last)
        for blk in self.layer1:
            out = blk(out)
        x1 = out
        for blk in self.layer2:
            out = blk(out)
        x2 = out
        for blk in self.layer3:
            out = blk(out)
        return out, x2, x1

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._graph_enabled and x.is_cuda:
            b, c_in, h_in, w_in = x.shape
            if 1 <= b <= 32 and c_in == 1:
                gkey = (b, h_in, w_in, x.dtype)
                entry = self._graphs.get(gkey)
                if entry is not None:
                    self._graphs.move_to_end(gkey)
                    graph, s_in, o_c, o_x2, o_x1 = entry
                    s_in.copy_(x)
                    graph.replay()
                    return o_c.clone(), o_x2.clone(), o_x1.clone()
                seen = self._graph_seen.get(gkey, 0) + 1
                self._graph_seen[gkey] = seen
                hi_v = is_high_vram(x.device, 16.0)
                if (
                    seen >= 2
                    and len(self._graphs) < self._graph_max
                    and gpu_free_gib(x.device) >= (3.5 if hi_v else 2.2)
                ):
                    try:
                        if self._graph_pool is None:
                            self._graph_pool = torch.cuda.graph_pool_handle()
                        s_in = x.clone()
                        stream = torch.cuda.Stream(device=x.device)
                        stream.wait_stream(torch.cuda.current_stream(x.device))
                        with torch.cuda.stream(stream):
                            _ = self._forward_impl(s_in)
                        torch.cuda.current_stream(x.device).wait_stream(stream)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=self._graph_pool):
                            o_c, o_x2, o_x1 = self._forward_impl(s_in)
                        self._graphs[gkey] = (graph, s_in, o_c, o_x2, o_x1)
                        graph.replay()
                        return o_c.clone(), o_x2.clone(), o_x1.clone()
                    except Exception:
                        self._graph_enabled = False
                        self._graphs.clear()
        return self._forward_impl(x)


class RoPE2D(nn.Module):
    def __init__(self, d_model: int, max_shape: tuple[int, int] = (64, 64)) -> None:
        super().__init__()
        self.d_model = int(d_model)
        sin_b, cos_b = self._build_sincos(max_shape, torch.device("cpu"))
        self.register_buffer("sin", sin_b, persistent=False)
        self.register_buffer("cos", cos_b, persistent=False)
        self._sc_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _build_sincos(
        self, max_shape: tuple[int, int], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_model = self.d_model
        i_pos = torch.ones(max_shape, device=device, dtype=torch.float32).cumsum(0).unsqueeze(-1)
        j_pos = torch.ones(max_shape, device=device, dtype=torch.float32).cumsum(1).unsqueeze(-1)
        div = torch.exp(
            torch.arange(0, d_model // 4, 1, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / (d_model // 4))
        )
        div = div[None, None, :]
        sin = torch.zeros((*max_shape, d_model // 2), device=device, dtype=torch.float32)
        cos = torch.zeros((*max_shape, d_model // 2), device=device, dtype=torch.float32)
        sin[:, :, 0::2] = torch.sin(i_pos * div)
        sin[:, :, 1::2] = torch.sin(j_pos * div)
        cos[:, :, 0::2] = torch.cos(i_pos * div)
        cos[:, :, 1::2] = torch.cos(j_pos * div)
        return (
            sin.repeat_interleave(2, dim=-1).unsqueeze(0),
            cos.repeat_interleave(2, dim=-1).unsqueeze(0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.cos.size(1) or x.size(2) > self.cos.size(2):
            nh = max(x.size(1), self.cos.size(1))
            nw = max(x.size(2), self.cos.size(2))
            sin_b, cos_b = self._build_sincos((nh, nw), x.device)
            self.sin = sin_b.to(dtype=self.sin.dtype)
            self.cos = cos_b.to(dtype=self.cos.dtype)
            self._sc_cache.clear()
        ckey = (x.device, x.dtype)
        sc = self._sc_cache.get(ckey)
        if sc is None:
            sc = (self.sin.to(device=x.device, dtype=x.dtype).contiguous(), self.cos.to(device=x.device, dtype=x.dtype).contiguous())
            self._sc_cache[ckey] = sc
        sin_all, cos_all = sc
        if x.is_cuda and x.dtype == torch.float16 and x.is_contiguous() and os.environ.get("ZM_EL_COARSE_NHWC", "1") != "0":
            kerns = get_eloftr_kernels(x.device)
            if kerns is not None:
                return rope2d_fp16(kerns, x, cos_all, sin_all)
        cos = cos_all[:, : x.size(1), : x.size(2), :]
        sin = sin_all[:, : x.size(1), : x.size(2), :]
        u = x.unflatten(-1, (-1, 2))
        x1, x2 = u.unbind(dim=-1)
        rot = torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)
        return x * cos + rot * sin


class AGRoPEEncoderLayer(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 8, agg_size: int = 4, use_rope: bool = False) -> None:
        super().__init__()
        self.dim = d_model // nhead
        self.nhead = nhead
        self.agg_size = agg_size
        self.rope = use_rope

        self.aggregate = nn.Conv2d(
            d_model, d_model, kernel_size=agg_size, stride=agg_size, padding=0, bias=False, groups=d_model
        )
        self.max_pool = nn.MaxPool2d(kernel_size=agg_size, stride=agg_size)
        if use_rope:
            self.rope_pos_enc = RoPE2D(d_model, max_shape=(64, 64))

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.merge = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2, bias=False),
            nn.LeakyReLU(inplace=True),
            nn.Linear(d_model * 2, d_model, bias=False),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self._fused_kv_w: torch.Tensor | None = None
        self._mlp_wx: torch.Tensor | None = None
        self._mlp_wm: torch.Tensor | None = None
        self._mlp_wm_t: torch.Tensor | None = None
        self._mlp_w2: torch.Tensor | None = None
        self._dw_w_16c: torch.Tensor | None = None
        self._fused_merge_wm: torch.Tensor | None = None

    def pack_fast_weights(self) -> None:
        self._fused_kv_w = torch.cat((self.k_proj.weight.detach(), self.v_proj.weight.detach()), dim=0).contiguous()
        w0 = self.mlp[0].weight.detach()
        half_in = w0.shape[1] // 2
        self._mlp_wx = w0[:, :half_in].contiguous()
        self._mlp_wm = w0[:, half_in:].contiguous()
        self._mlp_wm_t = self._mlp_wm.t().contiguous()
        self._mlp_w2 = self.mlp[2].weight.detach().contiguous()
        self._dw_w_16c = self.aggregate.weight.detach().reshape(self.aggregate.out_channels, -1).t().contiguous()
        self._fused_merge_wm = (self._mlp_wm @ self.merge.weight.detach()).contiguous()

    def forward_nhwc_cuda(
        self, x_nhwc: torch.Tensor, s_nhwc: torch.Tensor, kerns: dict, *, inplace_out: bool = False
    ) -> torch.Tensor:
        bs, H0, W0, C = x_nhwc.shape
        _, Hs, Ws, _ = s_nhwc.shape
        hq, wq = H0 >> 2, W0 >> 2
        hk, wk = Hs >> 2, Ws >> 2
        assert self._dw_w_16c is not None and self._fused_kv_w is not None
        assert self._fused_merge_wm is not None and self._mlp_wx is not None and self._mlp_w2 is not None
        q_agg = dw_agg4x4_nhwc_fp16(kerns, x_nhwc, self._dw_w_16c)
        s_mp = maxpool4x4_nhwc_fp16(kerns, s_nhwc)
        q = self.q_proj(self.norm1(q_agg))
        k, v = F.linear(self.norm1(s_mp), self._fused_kv_w).chunk(2, dim=-1)
        if self.rope:
            q = self.rope_pos_enc(q)
            k = self.rope_pos_enc(k)
        q_h = q.reshape(bs, hq * wq, self.nhead, self.dim).transpose(1, 2)
        k_h = k.reshape(bs, hk * wk, self.nhead, self.dim).transpose(1, 2)
        v_h = v.reshape(bs, hk * wk, self.nhead, self.dim).transpose(1, 2)
        m = F.scaled_dot_product_attention(q_h, k_h, v_h).transpose(1, 2).reshape(bs, hq * wq, C)
        m512 = F.linear(m, self._fused_merge_wm).reshape(bs, hq, wq, C * 2)
        h = F.linear(x_nhwc, self._mlp_wx)
        add_bilinear4x_lrelu_inplace_fp16(kerns, h, m512)
        p2 = F.linear(h, self._mlp_w2)
        return ln256_add_fp16(
            kerns,
            p2,
            x_nhwc,
            self.norm2.weight,
            self.norm2.bias,
            float(self.norm2.eps),
            out_nhwc=x_nhwc if inplace_out else None,
        )

    def forward(self, x: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        bs, C, H0, W0 = x.shape
        if (
            x.is_cuda
            and x.dtype == torch.float16
            and C == 256
            and self.agg_size == 4
            and (H0 & 3) == 0
            and (W0 & 3) == 0
            and (source.shape[2] & 3) == 0
            and (source.shape[3] & 3) == 0
            and self._fused_merge_wm is not None
            and self._fused_merge_wm.device == x.device
            and self._fused_merge_wm.dtype == x.dtype
            and os.environ.get("ZM_EL_COARSE_NHWC", os.environ.get("ZM_EL_NHWC_CUDA", "0")).strip().lower() not in ("0", "false", "no", "off")
        ):
            kerns = get_eloftr_kernels(x.device)
            if kerns is not None:
                x_nhwc = x.permute(0, 2, 3, 1).contiguous()
                s_nhwc = x_nhwc if (source is x) else source.permute(0, 2, 3, 1).contiguous()
                return self.forward_nhwc_cuda(x_nhwc, s_nhwc, kerns, inplace_out=False).permute(0, 3, 1, 2)
        with torch.backends.cudnn.flags(enabled=False):
            q_agg = self.aggregate(x)
        q_in = self.norm1(q_agg.permute(0, 2, 3, 1))
        s_in = self.norm1(self.max_pool(source).permute(0, 2, 3, 1))
        q = self.q_proj(q_in)
        if self._fused_kv_w is not None and self._fused_kv_w.device == s_in.device and self._fused_kv_w.dtype == s_in.dtype:
            k, v = F.linear(s_in, self._fused_kv_w).chunk(2, dim=-1)
        else:
            k = self.k_proj(s_in)
            v = self.v_proj(s_in)
        if self.rope:
            q = self.rope_pos_enc(q)
            k = self.rope_pos_enc(k)

        hq, wq = q.shape[1], q.shape[2]
        hk, wk = k.shape[1], k.shape[2]
        q_h = q.reshape(bs, hq * wq, self.nhead, self.dim).transpose(1, 2)
        k_h = k.reshape(bs, hk * wk, self.nhead, self.dim).transpose(1, 2)
        v_h = v.reshape(bs, hk * wk, self.nhead, self.dim).transpose(1, 2)
        m = F.scaled_dot_product_attention(q_h, k_h, v_h)
        m = m.transpose(1, 2).reshape(bs, hq * wq, self.nhead * self.dim)
        m = self.merge(m).reshape(bs, hq, wq, -1).permute(0, 3, 1, 2)
        m = F.interpolate(m, size=(H0, W0), mode="bilinear", align_corners=False)
        if (
            self._mlp_wx is not None
            and self._mlp_wm_t is not None
            and self._mlp_w2 is not None
            and self._mlp_wx.device == x.device
            and self._mlp_wx.dtype == x.dtype
            and os.environ.get("ZM_EL_SPLIT_MLP", "1").strip().lower() not in ("0", "false", "no", "off")
        ):
            x_nhwc = x.permute(0, 2, 3, 1)
            h = F.linear(x_nhwc, self._mlp_wx)
            h2d = h.view(-1, h.shape[-1])
            m_nhwc = m.permute(0, 2, 3, 1)
            torch.addmm(h2d, m_nhwc.reshape(-1, m_nhwc.shape[-1]), self._mlp_wm_t, out=h2d)
            F.leaky_relu_(h, 0.01)
            out_nhwc = self.norm2(F.linear(h, self._mlp_w2))
            out_nhwc.add_(x_nhwc)
            return out_nhwc.permute(0, 3, 1, 2)
        m = self.mlp(torch.cat((x, m), dim=1).permute(0, 2, 3, 1))
        m = self.norm2(m).permute(0, 3, 1, 2)
        return x + m


class CoarseTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer_names = ("self", "cross") * 4
        self.layers = nn.ModuleList(
            [AGRoPEEncoderLayer(256, 8, 4, use_rope=(name == "self")) for name in self.layer_names]
        )
        self._use_cudnn_sdp = False
        self._graph_enabled = False
        self._graph_pool = None
        self._graph_seen: dict[tuple, int] = {}
        self._graphs: OrderedDict[tuple, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
        self._graph_max = max(0, int(os.environ.get("ZM_EL_GRAPH_MAX", "16")))

    def configure_fast_runtime(self, device: torch.device) -> None:
        self._use_cudnn_sdp = want_cudnn_sdp(device)
        self._graphs.clear()
        self._graph_seen.clear()
        self._graph_pool = None
        raw = os.environ.get("ZM_EL_CUDAGRAPH", "0")
        want = raw.strip().lower() not in ("", "0", "false", "no", "off")
        self._graph_enabled = bool(want and device.type == "cuda" and self._graph_max > 0 and is_high_vram(device, 16.0))

    def _forward_impl(
        self, feat0: torch.Tensor, feat1: torch.Tensor, skip_first_self: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start = 1 if skip_first_self else 0
        if (
            feat0.is_cuda
            and feat0.dtype == torch.float16
            and feat0.shape[1] == 256
            and feat1.shape[1] == 256
            and (feat0.shape[2] & 3) == 0
            and (feat0.shape[3] & 3) == 0
            and (feat1.shape[2] & 3) == 0
            and (feat1.shape[3] & 3) == 0
            and self.layers[0]._fused_merge_wm is not None
            and self.layers[0]._fused_merge_wm.device == feat0.device
            and self.layers[0]._fused_merge_wm.dtype == feat0.dtype
            and os.environ.get("ZM_EL_COARSE_NHWC", os.environ.get("ZM_EL_NHWC_CUDA", "0")).strip().lower() not in ("0", "false", "no", "off")
        ):
            kerns = get_eloftr_kernels(feat0.device)
            if kerns is not None:
                x0 = feat0.permute(0, 2, 3, 1).contiguous()
                x1 = feat1.permute(0, 2, 3, 1).contiguous()
                # Never overwrite caller's buffer if feat0/feat1 was already channels_last contiguous!
                own0 = x0.data_ptr() != feat0.data_ptr()
                own1 = x1.data_ptr() != feat1.data_ptr()
                with sdpa_priority_ctx(self._use_cudnn_sdp):
                    for layer, name in zip(self.layers[start:], self.layer_names[start:]):
                        if name == "self":
                            x0 = layer.forward_nhwc_cuda(x0, x0, kerns, inplace_out=own0)
                            x1 = layer.forward_nhwc_cuda(x1, x1, kerns, inplace_out=own1)
                        else:
                            x0 = layer.forward_nhwc_cuda(x0, x1, kerns, inplace_out=own0)
                            x1 = layer.forward_nhwc_cuda(x1, x0, kerns, inplace_out=own1)
                        own0 = True
                        own1 = True
                return x0.permute(0, 3, 1, 2), x1.permute(0, 3, 1, 2)
        with sdpa_priority_ctx(self._use_cudnn_sdp):
            for layer, name in zip(self.layers[start:], self.layer_names[start:]):
                if name == "self":
                    feat0 = layer(feat0, feat0)
                    feat1 = layer(feat1, feat1)
                else:
                    feat0 = layer(feat0, feat1)
                    feat1 = layer(feat1, feat0)
        return feat0, feat1

    def forward(
        self, feat0: torch.Tensor, feat1: torch.Tensor, skip_first_self: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._graph_enabled and feat0.is_cuda and feat1.is_cuda:
            b = int(feat0.shape[0])
            if b <= 64 and feat1.shape[0] == b:
                is_cl = feat0.is_contiguous(memory_format=torch.channels_last)
                gkey = (
                    b,
                    int(feat0.shape[2]),
                    int(feat0.shape[3]),
                    int(feat1.shape[2]),
                    int(feat1.shape[3]),
                    bool(skip_first_self),
                    feat0.dtype,
                    is_cl,
                )
                entry = self._graphs.get(gkey)
                if entry is not None:
                    self._graphs.move_to_end(gkey)
                    graph, s0, s1, o0, o1 = entry
                    s0.copy_(feat0)
                    s1.copy_(feat1)
                    graph.replay()
                    return o0.clone(), o1.clone()
                seen = self._graph_seen.get(gkey, 0) + 1
                self._graph_seen[gkey] = seen
                hi_v = is_high_vram(feat0.device, 16.0)
                if (
                    seen >= 2
                    and len(self._graphs) < self._graph_max
                    and gpu_free_gib(feat0.device) >= (3.5 if hi_v else 2.2)
                ):
                    try:
                        if self._graph_pool is None:
                            self._graph_pool = torch.cuda.graph_pool_handle()
                        mf = torch.channels_last if is_cl else torch.contiguous_format
                        s0 = feat0.clone().to(memory_format=mf)
                        s1 = feat1.clone().to(memory_format=mf)
                        stream = torch.cuda.Stream(device=feat0.device)
                        stream.wait_stream(torch.cuda.current_stream(feat0.device))
                        with torch.cuda.stream(stream):
                            _ = self._forward_impl(s0, s1, skip_first_self=skip_first_self)
                        torch.cuda.current_stream(feat0.device).wait_stream(stream)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=self._graph_pool):
                            o0, o1 = self._forward_impl(s0, s1, skip_first_self=skip_first_self)
                        self._graphs[gkey] = (graph, s0, s1, o0, o1)
                        graph.replay()
                        return o0.clone(), o1.clone()
                    except Exception:
                        self._graph_enabled = False
                        self._graphs.clear()
        return self._forward_impl(feat0, feat1, skip_first_self=skip_first_self)


class FinePreprocessNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer3_outconv = nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0, bias=False)
        self.layer2_outconv = nn.Conv2d(128, 256, kernel_size=1, stride=1, padding=0, bias=False)
        self.layer2_outconv2 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(),
            nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1, bias=False),
        )
        self.layer1_outconv = nn.Conv2d(64, 128, kernel_size=1, stride=1, padding=0, bias=False)
        self.layer1_outconv2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(),
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1, bias=False),
        )
        self._wmma_ready = False

    def pack_fast_weights(self) -> None:
        p = self.layer3_outconv.weight
        if not (p.is_cuda and p.dtype == torch.float16 and not torch.backends.cudnn.enabled):
            self._wmma_ready = False
            return
        from .t0_native.conv3x3_nhwc_cuda import pack_wmma_weight

        def _prep_cbn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            rm = bn.running_mean.float()
            rv = bn.running_var.float()
            g = bn.weight.detach().float()
            b = bn.bias.detach().float()
            sc = (g / torch.sqrt(rv + float(bn.eps))).contiguous()
            bf = (b - rm * sc).contiguous()
            return pack_wmma_weight(conv.weight), sc, bf

        self._w3_1x1 = self.layer3_outconv.weight.detach().reshape(256, 256).contiguous()
        self._w2_1x1 = self.layer2_outconv.weight.detach().reshape(256, 128).contiguous()
        self._w1_1x1 = self.layer1_outconv.weight.detach().reshape(128, 64).contiguous()
        self._w2_0_wmma, self._s2_0, self._b2_0 = _prep_cbn(self.layer2_outconv2[0], self.layer2_outconv2[1])
        self._w2_1_wmma = pack_wmma_weight(self.layer2_outconv2[3].weight)
        self._w1_0_wmma, self._s1_0, self._b1_0 = _prep_cbn(self.layer1_outconv2[0], self.layer1_outconv2[1])
        self._w1_1_wmma = pack_wmma_weight(self.layer1_outconv2[3].weight)
        self._wmma_ready = True

    def _layer1_input(self, feat_c: torch.Tensor, x2: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        fc = F.interpolate(self.layer3_outconv(feat_c), scale_factor=2.0, mode="bilinear", align_corners=False)
        x2 = self.layer2_outconv2(self.layer2_outconv(x2) + fc)
        x2 = F.interpolate(x2, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.layer1_outconv(x1) + x2

    def inter_fpn(self, feat_c: torch.Tensor, x2: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        if self._wmma_ready and feat_c.is_cuda and feat_c.dtype == torch.float16 and os.environ.get("ZM_EL_FINE_WMMA", "1") != "0":
            from .t0_native.conv3x3_nhwc_cuda import conv3x3_wmma_nhwc
            fc_p = F.linear(feat_c.permute(0, 2, 3, 1), self._w3_1x1).permute(0, 3, 1, 2)
            fc_u = F.interpolate(fc_p, scale_factor=2.0, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
            x2_h = (F.linear(x2.permute(0, 2, 3, 1), self._w2_1x1) + fc_u).contiguous()
            del fc_p, fc_u
            x2_h = conv3x3_wmma_nhwc(x2_h, self._w2_0_wmma, bn_scale=self._s2_0, bn_bias=self._b2_0, pad=1, act=2)
            x2_h = conv3x3_wmma_nhwc(x2_h, self._w2_1_wmma, None, pad=1, act=0)
            x2_u = F.interpolate(x2_h.permute(0, 3, 1, 2), scale_factor=2.0, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
            del x2_h
            x1_h = (F.linear(x1.permute(0, 2, 3, 1), self._w1_1x1) + x2_u).contiguous()
            del x2_u
            x1_h = conv3x3_wmma_nhwc(x1_h, self._w1_0_wmma, bn_scale=self._s1_0, bn_bias=self._b1_0, pad=1, act=2)
            x1_h = conv3x3_wmma_nhwc(x1_h, self._w1_1_wmma, None, pad=1, act=0)
            return x1_h.permute(0, 3, 1, 2)
        return self.layer1_outconv2(self._layer1_input(feat_c, x2, x1))

    def sparse_fine_windows_wmma(
        self, feat_c: torch.Tensor, x2: torch.Tensor, x1: torch.Tensor,
        batch: torch.Tensor, index: torch.Tensor, window: int, pad_w: int,
    ) -> torch.Tensor:
        from .t0_native.conv3x3_nhwc_cuda import conv3x3_wmma_nhwc
        wc = x1.shape[3] // 4
        y_c = torch.div(index, wc, rounding_mode="floor")
        z_c = index % wc
        fc_p = F.linear(feat_c.permute(0, 2, 3, 1), self._w3_1x1).permute(0, 3, 1, 2)
        fc_u = F.interpolate(fc_p, scale_factor=2.0, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        x2_in = F.linear(x2.permute(0, 2, 3, 1), self._w2_1x1) + fc_u
        del fc_p, fc_u
        t2 = x2_in.unfold(1, 10, 2).unfold(2, 10, 2)[batch, y_c - 2, z_c - 2].permute(0, 2, 3, 1).contiguous()
        del x2_in
        t2 = conv3x3_wmma_nhwc(t2, self._w2_0_wmma, bn_scale=self._s2_0, bn_bias=self._b2_0, pad=0, act=2)
        t2 = conv3x3_wmma_nhwc(t2, self._w2_1_wmma, None, pad=0, act=0)
        up2 = F.interpolate(t2.permute(0, 3, 1, 2), scale_factor=2.0, mode="bilinear", align_corners=False)
        del t2
        x1_t = x1.unfold(2, 10, 1).unfold(3, 10, 1)[batch, :, 4 * y_c - 3, 4 * z_c - 3].permute(0, 2, 3, 1)
        t1 = (F.linear(x1_t, self._w1_1x1) + up2[:, :, 1:11, 1:11].permute(0, 2, 3, 1)).contiguous()
        del x1_t, up2
        t1 = conv3x3_wmma_nhwc(t1, self._w1_0_wmma, bn_scale=self._s1_0, bn_bias=self._b1_0, pad=0, act=2)
        t1 = conv3x3_wmma_nhwc(t1, self._w1_1_wmma, None, pad=0, act=0)
        up1 = F.interpolate(t1.permute(0, 3, 1, 2), scale_factor=2.0, mode="bilinear", align_corners=False)
        del t1
        cut = 2 - pad_w
        size = window + 2 * pad_w
        return up1[:, :, cut : cut + size, cut : cut + size].flatten(2).transpose(1, 2).float().contiguous()


def _fine_map(
    fpn: FinePreprocessNet, feat_c: torch.Tensor, x2: torch.Tensor, x1: torch.Tensor,
    batch: torch.Tensor, index: torch.Tensor, *, sparse: bool, l2_sparse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, _, height, width = x1.shape
    rows, cols = height // 12, width // 12
    padded = (height, width) == (128, 128)
    capacity = rows * cols
    count = index.numel()
    allow_cudnn_sparse = os.environ.get("ZM_EL_SPARSE_WITH_CUDNN", "1").strip().lower() not in ("0", "false", "no", "off")
    if (
        not sparse or not x1.is_cuda or x1.dtype != torch.float16
        or (torch.backends.cudnn.enabled and not allow_cudnn_sparse)
        or not isinstance(fpn, FinePreprocessNet) or fpn.training or fpn.layer1_outconv2[1].training or not count
        or (not padded and (height % 12 or width % 12)) or feat_c.shape[-2:] != (height // 4, width // 4)
        or count > (bs // 2) * capacity
    ):
        return fpn.inter_fpn(feat_c, x2, x1), batch, index

    wc = width // 4
    h2, w2 = x2.shape[2], x2.shape[3]
    r2, c2 = h2 // 10, w2 // 10
    cap2 = r2 * c2
    use_l2 = (
        l2_sparse
        and cap2 > 0
        and not fpn.layer2_outconv2[1].training
        and h2 == height // 2
        and w2 == width // 2
        and count <= (bs // 2) * cap2
        and os.environ.get("ZM_EL_SPARSE_FPN_L2", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    if use_l2:
        # Exact receptive field for L2->L1:
        # L1 interior [-1..4] needs [-3..6] (10x10) before layer1_outconv2 -> 2x-bilinear of L2 6x6 [2y-2..2y+3].
        # Two 3x3 convs in layer2_outconv2 extend 6x6 to 10x10 at [2y-4..2y+5], strictly inside x2_in for border_rm>=2.
        y_c = torch.div(index, wc, rounding_mode="floor")
        z_c = index % wc
        fc_up = F.interpolate(fpn.layer3_outconv(feat_c), scale_factor=2.0, mode="bilinear", align_corners=False)
        x2_in = fpn.layer2_outconv(x2) + fc_up
        del fc_up
        pages2 = (count + cap2 - 1) // cap2
        slots2 = torch.arange(pages2 * cap2, device=x1.device)
        src2 = slots2.clamp_max(count - 1)
        tiles2 = x2_in.unfold(2, 10, 2).unfold(3, 10, 2)[batch[src2], :, (y_c - 2)[src2], (z_c - 2)[src2]]
        del x2_in
        packed2 = tiles2.view(pages2, r2, c2, -1, 10, 10).permute(0, 3, 1, 4, 2, 5).reshape(pages2, -1, r2 * 10, c2 * 10)
        del tiles2
        pad2_h = h2 - r2 * 10
        pad2_w = w2 - c2 * 10
        if pad2_h or pad2_w:
            packed2 = F.pad(packed2, (0, pad2_w, 0, pad2_h))
        out2 = fpn.layer2_outconv2(packed2)
        del packed2
        if pad2_h or pad2_w:
            out2 = out2[:, :, : r2 * 10, : c2 * 10]
        out2_tiles = (
            out2.view(pages2, -1, r2, 10, c2, 10)[:, :, :, 2:8, :, 2:8]
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(pages2 * cap2, -1, 6, 6)[:count]
        )
        del out2
        up2_tiles = F.interpolate(out2_tiles, scale_factor=2.0, mode="bilinear", align_corners=False)
        del out2_tiles

        pages = (count + capacity - 1) // capacity
        slots = torch.arange(pages * capacity, device=x1.device)
        src = slots.clamp_max(count - 1)
        x1_tiles = x1.unfold(2, 12, 4).unfold(3, 12, 4)[batch[src], :, (y_c - 1)[src], (z_c - 1)[src]]
        x1_packed = x1_tiles.view(pages, rows, cols, -1, 12, 12).permute(0, 3, 1, 4, 2, 5).reshape(pages, -1, rows * 12, cols * 12)
        del x1_tiles
        x1_proj = fpn.layer1_outconv(x1_packed)
        del x1_packed
        up2_pad = up2_tiles[src] if pages * capacity > count else up2_tiles
        del up2_tiles
        up2_packed = up2_pad.view(pages, rows, cols, -1, 12, 12).permute(0, 3, 1, 4, 2, 5).reshape(pages, -1, rows * 12, cols * 12)
        del up2_pad
        packed = x1_proj + up2_packed
        del x1_proj, up2_packed
        if padded:
            packed = F.pad(packed, (0, 8, 0, 8))
        slots = slots[:count]
        centers = (3 * (slots // cols % rows) + 1) * wc + 3 * (slots % cols) + 1
        return fpn.layer1_outconv2(packed), slots // capacity, centers

    # Both pads read offsets -1..4. Two 3x3 convolutions extend that to -3..6,
    # wholly inside a 12x12 tile starting four pixels before the coarse point.
    x = fpn._layer1_input(feat_c, x2, x1)
    pages = (count + capacity - 1) // capacity
    slots = torch.arange(pages * capacity, device=x.device)
    src = slots.clamp_max(count - 1)
    y = (index // wc - 1)[src]
    z = (index % wc - 1)[src]
    tiles = x.unfold(2, 12, 4).unfold(3, 12, 4)[batch[src], :, y, z]
    del x
    packed = tiles.view(pages, rows, cols, -1, 12, 12).permute(0, 3, 1, 4, 2, 5).reshape(pages, -1, rows * 12, cols * 12)
    del tiles
    if padded:
        # The 10x10 tiles occupy 120x120. Preserve the dense convolution shape and row stride.
        packed = F.pad(packed, (0, 8, 0, 8))
    slots = slots[:count]
    centers = (3 * (slots // cols % rows) + 1) * wc + 3 * (slots % cols) + 1
    return fpn.layer1_outconv2(packed), slots // capacity, centers


def _fine_windows(
    x: torch.Tensor, batch: torch.Tensor, index: torch.Tensor, window: int, pad: int, *, interior: bool = False
) -> torch.Tensor:
    bs, _, height, width = x.shape
    size = window + 2 * pad
    stride = 4
    y = torch.div(index, width // stride, rounding_mode="floor")
    z = index % (width // stride)
    if index.numel() * 256 > bs * height * width:
        full = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        if pad and not interior:
            full = F.pad(full, (pad,) * 4)
        offset = pad if interior else 0
        windows = full.unfold(2, size, 1).unfold(3, size, 1).permute(0, 2, 3, 4, 5, 1)
        return windows[batch, 8 * y - offset, 8 * z - offset].flatten(1, 2).float()
    side = window // 2 + 2
    if interior:
        tiles = x.unfold(2, side, 1).unfold(3, side, 1)[batch, :, stride * y - 1, stride * z - 1]
    else:
        padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
        tiles = padded.unfold(2, side, stride).unfold(3, side, stride)[batch, :, y, z]
    up = F.interpolate(tiles, scale_factor=2.0, mode="bilinear", align_corners=False)
    cut = 2 - pad
    selected = up[:, :, cut:cut + size, cut:cut + size]
    if pad and not interior:
        axis = torch.arange(-pad, window + pad, device=x.device)
        ry = 8 * y[:, None] + axis
        rx = 8 * z[:, None] + axis
        valid = ((ry >= 0) & (ry < 2 * height))[:, :, None] & ((rx >= 0) & (rx < 2 * width))[:, None, :]
        selected.masked_fill_(~valid[:, None], 0)
    return selected.flatten(2).transpose(1, 2).float().contiguous()


def _coarse_matches(
    conf: torch.Tensor, hw0: tuple[int, int], hw1: tuple[int, int], threshold: float, border: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # O(B*(L+S)) 1D mutual-max MNN (bit-exact with 3D conf==rows & conf==cols, avoids 2 GB 3D masks).
    row_vals, row_idx = conf.max(dim=2)
    col_vals = conf.amax(dim=1)
    if border > 0:
        bs = conf.size(0)
        g0 = row_vals.view(bs, *hw0)
        g0[:, :border] = g0[:, -border:] = torch.nan
        g0[:, :, :border] = g0[:, :, -border:] = torch.nan
        g1 = col_vals.view(bs, *hw1)
        g1[:, :border] = g1[:, -border:] = torch.nan
        g1[:, :, :border] = g1[:, :, -border:] = torch.nan
    mask_v = (row_vals > threshold) & (row_vals == col_vals.gather(1, row_idx))
    return mask_v, row_idx


def _fine_candidates(counts: torch.Tensor, views: Sequence[int], min_rot_inl: int) -> torch.Tensor:
    if min_rot_inl <= 4 or not views:
        return counts >= 4
    rotated = tuple(view not in (0, 4) for view in views)
    if all(rotated):
        return counts >= min_rot_inl
    if not any(rotated):
        return counts >= 4
    by_view = counts.view(len(views), -1)
    return torch.cat([row >= (min_rot_inl if rot else 4) for row, rot in zip(by_view, rotated)])


class EfficientLoFTRNet(nn.Module):
    def __init__(self, deploy: bool = False, coarse_thr: float = 0.20, border_rm: int = 2) -> None:
        super().__init__()
        self.backbone = RepVGGBackbone(deploy=deploy)
        self.loftr_coarse = CoarseTransformer()
        self.fine_preprocess = FinePreprocessNet()
        self.coarse_thr = float(coarse_thr)
        self.border_rm = int(border_rm)
        self.temperature = 0.1
        self.fine_window = 8
        self.fine_temp = 10.0
        self.slice_dim = 8
        self._fine_const_cache: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_fine_consts(self, w_sz: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (w_sz, device)
        cached = self._fine_const_cache.get(key)
        if cached is None:
            coords = torch.arange(w_sz, device=device, dtype=torch.float32) - (w_sz // 2) + 0.5
            gy, gx = torch.meshgrid(coords, coords, indexing="ij")
            grid = torch.stack((gx, gy), dim=-1).reshape(w_sz * w_sz, 2).contiguous()
            d_axis = torch.tensor((-1, 0, 1), device=device, dtype=torch.long)
            dy, dx = torch.meshgrid(d_axis, d_axis, indexing="ij")
            dy = dy.contiguous()
            dx = dx.contiguous()
            g1 = torch.tensor((-1.0, 0.0, 1.0), device=device, dtype=torch.float32)
            g1_x = g1.view(1, 1, 3).contiguous()
            g1_y = g1.view(1, 3, 1).contiguous()
            cached = (grid, dy, dx, g1_x, g1_y)
            self._fine_const_cache[key] = cached
        return cached

    def switch_to_deploy(self) -> None:
        for m in self.backbone.modules():
            if isinstance(m, RepVGGBlock):
                m.switch_to_deploy()

    def pack_fast_weights(self) -> None:
        if (next(self.backbone.parameters()).is_cuda and not torch.backends.cudnn.enabled
                and (os.environ.get("ZM_EL_BB_WMMA", "0") == "1" or os.environ.get("ZM_EL_BB_NHWC", os.environ.get("ZM_EL_NHWC_CUDA", "0")) == "1")):
            from .t0_native.conv3x3_nhwc_cuda import pack_fast_weights
            pack_fast_weights(self.backbone)
        for layer in self.loftr_coarse.layers:
            layer.pack_fast_weights()
        self.fine_preprocess.pack_fast_weights()

    @torch.inference_mode()
    def match_from_feats(
        self,
        fc0_in: torch.Tensor,
        x2_0: torch.Tensor,
        x1_0: torch.Tensor,
        fc1_in: torch.Tensor,
        x2_1: torch.Tensor,
        x1_1: torch.Tensor,
        skip_first_self: bool = False,
        gallery_views: int = 1,
        fine_views: Sequence[int] = (),
        min_rot_inl: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bs = fc0_in.shape[0]
        h0c, w0c = fc0_in.shape[2], fc0_in.shape[3]
        h1c, w1c = fc1_in.shape[2], fc1_in.shape[3]
        device = fc0_in.device

        fc0, fc1 = self.loftr_coarse(fc0_in, fc1_in, skip_first_self=skip_first_self)
        fc0_flat = fc0.permute(0, 2, 3, 1).reshape(bs, h0c * w0c, 256)
        fc1_flat = fc1.permute(0, 2, 3, 1).reshape(bs, h1c * w1c, 256)

        used_fused_mnn = False
        if (
            fc0_flat.dtype == torch.float16
            and os.environ.get("ZM_EL_FAST_BMM", "1").strip().lower() not in ("0", "false", "no", "off")
        ):
            if os.environ.get("ZM_EL_FP16_SIM", "1").strip().lower() not in ("0", "false", "no", "off"):
                inv_sc = 1.0 / (16.0 * math.sqrt(self.temperature))
                sim = torch.bmm(fc0_flat * inv_sc, (fc1_flat * inv_sc).transpose(1, 2))
                if sim.is_cuda and os.environ.get("ZM_EL_DUAL_MNN_CUDA", "1") != "0":
                    kerns = get_eloftr_kernels(sim.device)
                    if kerns is not None:
                        row_vals, all_j, col_vals = eloftr_dual_softmax_mnn_fp16(
                            kerns, sim.contiguous(), (h0c, w0c), (h1c, w1c), self.border_rm
                        )
                        del sim
                        mask_v = (row_vals > self.coarse_thr) & (row_vals == col_vals.gather(1, all_j))
                        active = _fine_candidates(mask_v.sum(dim=1), fine_views, min_rot_inl)
                        b_ids, i_ids = torch.where(mask_v & active[:, None])
                        j_ids = all_j[b_ids, i_ids]
                        mconf = row_vals[b_ids, i_ids]
                        used_fused_mnn = True
                if not used_fused_mnn:
                    conf = F.softmax(sim, dim=1, dtype=torch.float32).mul_(F.softmax(sim, dim=2, dtype=torch.float32))
            else:
                sim = torch.bmm(fc0_flat * 0.0625, (fc1_flat * 0.0625).transpose(1, 2)).float() / self.temperature
                conf = F.softmax(sim, dim=1).mul_(F.softmax(sim, dim=2))
        else:
            f0_n = fc0_flat.float() / 16.0
            f1_n = fc1_flat.float() / 16.0
            sim = torch.einsum("nlc,nsc->nls", f0_n, f1_n) / self.temperature
            conf = F.softmax(sim, dim=1).mul_(F.softmax(sim, dim=2))

        if not used_fused_mnn:
            del sim
            mask_v, all_j = _coarse_matches(conf, (h0c, w0c), (h1c, w1c), self.coarse_thr, self.border_rm)
            active = _fine_candidates(mask_v.sum(dim=1), fine_views, min_rot_inl)
            b_ids, i_ids = torch.where(mask_v & active[:, None])
            j_ids = all_j[b_ids, i_ids]
            mconf = conf[b_ids, i_ids, j_ids]
            del conf

        M = b_ids.shape[0]
        if M == 0:
            empty_i = torch.empty((0,), device=device, dtype=torch.long)
            empty_p = torch.empty((0, 2), device=device, dtype=torch.float32)
            empty_c = torch.empty((0,), device=device, dtype=torch.float32)
            return empty_i, empty_p, empty_p, empty_c

        active_b = torch.nonzero(active, as_tuple=False).squeeze(-1)
        if gallery_views > 1:
            gallery_size = x1_1.size(0)
            if gallery_size * gallery_views != bs or x2_1.size(0) != gallery_size:
                raise ValueError("ELoFTR gallery features do not match view-major batch")
            gallery_rows = active_b.remainder(gallery_size)
            x2_1 = x2_1.index_select(0, gallery_rows)
            x1_1 = x1_1.index_select(0, gallery_rows)
        if active_b.numel() < bs:
            remap = torch.full((bs,), -1, device=device, dtype=torch.long)
            remap[active_b] = torch.arange(active_b.numel(), device=device, dtype=torch.long)
            sub_b_ids = remap[b_ids]
            fc0_s = (fc0[active_b] / 16.0).to(dtype=x2_0.dtype)
            fc1_s = (fc1[active_b] / 16.0).to(dtype=x2_1.dtype)
            x2_0, x1_0 = x2_0[active_b], x1_0[active_b]
            if gallery_views == 1:
                x2_1, x1_1 = x2_1[active_b], x1_1[active_b]
        else:
            sub_b_ids = b_ids
            fc0_s = (fc0 / 16.0).to(dtype=x2_0.dtype)
            fc1_s = (fc1 / 16.0).to(dtype=x2_1.dtype)

        W = self.fine_window
        interior = self.border_rm > 0 and W == 8
        sparse = interior and not self.training and os.environ.get("ZM_EL_SPARSE_FPN") == "1"
        l2_sparse = sparse and self.border_rm >= 2
        use_wmma_sparse = (
            l2_sparse
            and self.fine_preprocess._wmma_ready
            and x1_0.is_cuda
            and x1_0.dtype == torch.float16
            and os.environ.get("ZM_EL_FINE_WMMA", "1") != "0"
        )
        mkpts0_c = torch.stack((i_ids % w0c, torch.div(i_ids, w0c, rounding_mode="floor")), dim=1).float() * 8.0
        mkpts1_c = torch.stack((j_ids % w1c, torch.div(j_ids, w1c, rounding_mode="floor")), dim=1).float() * 8.0
        WW = W * W
        if use_wmma_sparse and M * 100 < x1_0.shape[0] * x1_0.shape[2] * x1_0.shape[3]:
            f0_sel = self.fine_preprocess.sparse_fine_windows_wmma(fc0_s, x2_0, x1_0, sub_b_ids, i_ids, W, 0)
        else:
            feat_f0_map, b0, i0 = _fine_map(
                self.fine_preprocess, fc0_s, x2_0, x1_0, sub_b_ids, i_ids, sparse=sparse, l2_sparse=l2_sparse
            )
            f0_sel = _fine_windows(feat_f0_map, b0, i0, W, 0, interior=interior)
        if use_wmma_sparse and M * 100 < x1_1.shape[0] * x1_1.shape[2] * x1_1.shape[3]:
            f1_sel = self.fine_preprocess.sparse_fine_windows_wmma(fc1_s, x2_1, x1_1, sub_b_ids, j_ids, W, 1)
        else:
            feat_f1_map, b1, j1 = _fine_map(
                self.fine_preprocess, fc1_s, x2_1, x1_1, sub_b_ids, j_ids, sparse=sparse, l2_sparse=l2_sparse
            )
            f1_sel = _fine_windows(feat_f1_map, b1, j1, W, 1, interior=interior)
        C = f0_sel.shape[-1]

        sd = self.slice_dim
        ff_a0, ff_a1 = f0_sel[..., :-sd] / math.sqrt(C), f1_sel[..., :-sd] / math.sqrt(C)
        ff_b0, ff_b1 = f0_sel[..., -sd:], f1_sel[..., -sd:] / math.sqrt(sd)
        cm_f = torch.bmm(ff_a0, ff_a1.transpose(1, 2))
        cm_ff = torch.bmm(ff_b0, ff_b1.transpose(1, 2))

        sm_f = F.softmax(cm_f, dim=1) * F.softmax(cm_f, dim=2)
        sm_f = sm_f.reshape(M, WW, W + 2, W + 2)[..., 1:-1, 1:-1].reshape(M, WW * WW)
        idx = sm_f.argmax(dim=-1)
        idx_l = torch.div(idx, WW, rounding_mode="floor")
        idx_r = idx % WW

        grid, dy, dx, g1_x, g1_y = self._get_fine_consts(W, device)
        mkpts0_f = mkpts0_c + grid[idx_l]
        mkpts1_base = mkpts1_c + grid[idx_r]

        idx_ri = torch.div(idx_r, W, rounding_mode="floor")
        idx_rj = idx_r % W
        m_ids = torch.arange(M, device=device, dtype=torch.long)[:, None, None].expand(M, 3, 3)
        il_exp = idx_l[:, None, None].expand(M, 3, 3)
        ri_exp = idx_ri[:, None, None] + 1 + dy[None]
        rj_exp = idx_rj[:, None, None] + 1 + dx[None]

        cm_ff_4d = cm_ff.reshape(M, WW, W + 2, W + 2)
        patch3 = cm_ff_4d[m_ids, il_exp, ri_exp, rj_exp].reshape(M, 9)
        hm = F.softmax(patch3 / self.fine_temp, dim=-1).reshape(M, 3, 3)
        exp_x = (hm * g1_x).sum(dim=(1, 2))
        exp_y = (hm * g1_y).sum(dim=(1, 2))
        mkpts1_f = mkpts1_base + torch.stack((exp_x, exp_y), dim=-1)
        return b_ids, mkpts0_f, mkpts1_f, mconf


class ELoFTRQueryBank:
    def __init__(
        self,
        fc: torch.Tensor,
        x2: torch.Tensor,
        x1: torch.Tensor,
        fc_flip: torch.Tensor | None,
        x2_flip: torch.Tensor | None,
        x1_flip: torch.Tensor | None,
        q_gray: torch.Tensor,
        q_res: int,
        rot_cache_max: int = 256,
        patch_imgs: Sequence[np.ndarray | None] | None = None,
        encoded_mask: list[bool] | None = None,
        pre_s0: bool = True,
    ) -> None:
        self.fc = fc
        self.x2 = x2
        self.x1 = x1
        self.fc_flip = fc_flip
        self.x2_flip = x2_flip
        self.x1_flip = x1_flip
        self.q_gray = q_gray
        self.q_res = q_res
        self.rot_cache: OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
        self.rot_cache_max = max(0, int(rot_cache_max))
        self.patch_imgs = list(patch_imgs) if patch_imgs is not None else None
        self.encoded_mask = encoded_mask
        self.pre_s0 = bool(pre_s0)


class ELoFTRMatcher:
    def __init__(
        self,
        ckpt_path: str,
        device: torch.device,
        q_res: int = 256,
        search_res: int = 448,
        context_mult: float = 2.4,
        coarse_thr: float = 0.20,
        preloaded_state: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.device = device
        self.q_res = max(64, (int(q_res) // 32) * 32)
        self.search_res = max(128, (int(search_res) // 32) * 32)
        self.context_mult = float(context_mult)
        self.use_half = device.type == "cuda"

        sd = preloaded_state if preloaded_state is not None else torch.load(ckpt_path, map_location=device, weights_only=True)
        if any(k.endswith(".__g8") for k in sd):
            sd = _unpack_state_to_device(sd, device)
        is_deploy = any("rbr_reparam" in k for k in sd)
        if is_deploy:
            with torch.device("meta"):
                net = EfficientLoFTRNet(deploy=True, coarse_thr=coarse_thr)
            net.load_state_dict(sd, strict=True, assign=True)
        else:
            sd_cpu = {k: v.cpu() for k, v in sd.items()}
            net = EfficientLoFTRNet(deploy=False, coarse_thr=coarse_thr)
            net.load_state_dict(sd_cpu, strict=True, assign=True)
            net.switch_to_deploy()
        self.net = net.to(device=device, dtype=torch.float16 if self.use_half else torch.float32).eval().requires_grad_(False)
        self.net.pack_fast_weights()
        if (
            self.use_half
            and device.type == "cuda"
            and bool(torch.backends.cudnn.enabled)
            and os.environ.get("ZM_EL_CHANNELS_LAST", "1").strip().lower() not in ("0", "false", "no", "off")
        ):
            self.net.backbone = self.net.backbone.to(memory_format=torch.channels_last)
            self.net.backbone.layer0 = self.net.backbone.layer0.to(memory_format=torch.contiguous_format)
            self.net.backbone._use_cl = True
            self.net.loftr_coarse = self.net.loftr_coarse.to(memory_format=torch.channels_last)
            self.net.fine_preprocess = self.net.fine_preprocess.to(memory_format=torch.channels_last)
        if self.use_half and device.type == "cuda":
            warmup_eloftr_kernels_async(device)
        self.net.backbone.configure_cuda_graphs(device)
        self.net.loftr_coarse.configure_fast_runtime(device)
        n_rc = max(4, min(32 if os.name != "nt" else 8, int(os.cpu_count() or 8)))
        self._ransac_pool = ThreadPoolExecutor(max_workers=n_rc)
        self._decode_exec = ThreadPoolExecutor(max_workers=2)
        self._el_chunk_bs = 128 if is_high_vram(device) else 64

    @classmethod
    def resolve_path(cls, models_dir: str) -> str | None:
        el_override = os.environ.get("ZM_ELOFTR_CKPT")
        names = (
            (el_override,)
            if el_override
            else ("eloftr_outdoor_deploy_fp16.pth", "eloftr_outdoor_fp16.pth")
        )
        for name in names:
            p = name if os.path.isabs(name) else os.path.join(models_dir, name)
            if os.path.isfile(p):
                return p
        return None

    @classmethod
    def preload_cpu_state(cls, models_dir: str) -> tuple[str, dict[str, torch.Tensor]] | None:
        p = cls.resolve_path(models_dir)
        if p is None:
            return None
        return p, load_state_cpu(p)

    @classmethod
    def try_load(
        cls,
        models_dir: str,
        device: torch.device,
        q_res: int = 256,
        search_res: int = 448,
        preloaded: tuple[str, dict[str, torch.Tensor]] | None = None,
    ) -> ELoFTRMatcher | None:
        if preloaded is not None:
            p, sd = preloaded
            return cls(p, device, q_res=q_res, search_res=search_res, preloaded_state=sd)
        p = cls.resolve_path(models_dir)
        if p is not None:
            return cls(p, device, q_res=q_res, search_res=search_res)
        return None

    @torch.inference_mode()
    def encode_queries(
        self,
        patch_imgs: Sequence[np.ndarray | None],
        batch_size: int = 32,
        active_qs: Sequence[int] | set[int] | None = None,
    ) -> ELoFTRQueryBank:
        n = len(patch_imgs)
        dtype = torch.float16 if self.use_half else torch.float32
        if n == 0:
            z = torch.empty((0, 1, 1, 1), device=self.device, dtype=dtype)
            return ELoFTRQueryBank(z, z, z, z, z, z, z, self.q_res)

        high_vram = is_high_vram(self.device)
        store_dev = torch.device("cpu") if n > (2000 if high_vram else 900) else self.device
        rot_cache_max = 512
        eager_flip = os.environ.get("ZM_EL_LAZY_FLIP", "1").strip().lower() in ("0", "false", "no", "off")

        s0_layer = self.net.loftr_coarse.layers[0]
        if active_qs is None:
            init_ids = list(range(n))
        else:
            init_ids = sorted({int(q) for q in active_qs if 0 <= int(q) < n})
            if not init_ids:
                init_ids = [0]

        fc_all: torch.Tensor | None = None
        x2_all: torch.Tensor | None = None
        x1_all: torch.Tensor | None = None
        fcf_all: torch.Tensor | None = None
        x2f_all: torch.Tensor | None = None
        x1f_all: torch.Tensor | None = None
        qg_all = torch.empty((n, 1, self.q_res, self.q_res), device=store_dev, dtype=dtype)
        enc_mask = [False] * n

        step = max(1, int(batch_size))
        for start in range(0, len(init_ids), step):
            ids_c = init_ids[start : start + step]
            batch = torch.cat([prep_patch_tensor(patch_imgs[qi], self.q_res, self.device) for qi in ids_c], dim=0)
            gray = _rgb_to_gray_01(batch).to(dtype=dtype)
            fc, x2, x1 = self.net.backbone(gray)
            fc = s0_layer(fc, fc)
            if fc_all is None:
                fc_all = torch.empty((n, *fc.shape[1:]), device=store_dev, dtype=dtype)
                x2_all = torch.empty((n, *x2.shape[1:]), device=store_dev, dtype=dtype)
                x1_all = torch.empty((n, *x1.shape[1:]), device=store_dev, dtype=dtype)
                if eager_flip:
                    fcf_all = torch.empty_like(fc_all)
                    x2f_all = torch.empty_like(x2_all)
                    x1f_all = torch.empty_like(x1_all)
            assert x2_all is not None and x1_all is not None
            idx_st = torch.tensor(ids_c, device=store_dev, dtype=torch.long)
            if eager_flip:
                assert fcf_all is not None and x2f_all is not None and x1f_all is not None
                fcf, x2f, x1f = self.net.backbone(gray.flip(-1))
                fcf_all[idx_st] = s0_layer(fcf, fcf).to(device=store_dev)
                x2f_all[idx_st] = x2f.to(device=store_dev)
                x1f_all[idx_st] = x1f.to(device=store_dev)
            qg_all[idx_st] = gray.to(device=store_dev)
            fc_all[idx_st] = fc.to(device=store_dev)
            x2_all[idx_st] = x2.to(device=store_dev)
            x1_all[idx_st] = x1.to(device=store_dev)
            for qi in ids_c:
                enc_mask[qi] = True

        assert fc_all is not None and x2_all is not None and x1_all is not None
        all_done = all(enc_mask)
        return ELoFTRQueryBank(
            fc=fc_all,
            x2=x2_all,
            x1=x1_all,
            fc_flip=fcf_all,
            x2_flip=x2f_all,
            x1_flip=x1f_all,
            q_gray=qg_all,
            q_res=self.q_res,
            rot_cache_max=rot_cache_max,
            patch_imgs=None if all_done else patch_imgs,
            encoded_mask=None if all_done else enc_mask,
            pre_s0=True,
        )

    def _decode_one_bucket(
        self,
        idxs: list[int],
        p0: np.ndarray,
        p1: np.ndarray,
        conf: np.ndarray,
        tf_wide: SimilarityTransform,
        q_view_idx: int,
    ) -> LocalGeoResult:
        if len(idxs) < 4:
            return LocalGeoResult.empty()
        src = p0[idxs].astype(np.float32)
        dst = p1[idxs].astype(np.float32)
        sc_v = conf[idxs].astype(np.float32)
        n_inl, g_sc, cov, reproj, c_px, est_sc, inl_m = _solve_local_geometry(
            src, dst, sc_v, float(self.q_res), self.search_res
        )
        if n_inl >= 4 and c_px is not None:
            u_c = (c_px[0] + 0.5) / float(self.search_res) - 0.5
            v_c = (c_px[1] + 0.5) / float(self.search_res) - 0.5
            u_v, v_v = dihedral_vec(u_c, v_c, tf_wide.view_idx)
            gx = tf_wide.cx + tf_wide.a * u_v - tf_wide.b * v_v
            gy = tf_wide.cy + tf_wide.b * u_v + tf_wide.a * v_v
            phys_scale = est_sc * (float(self.q_res) / float(self.search_res)) * tf_wide.scale
            cq, cg, cw = extract_canonical_corrs(
                src,
                dst,
                sc_v,
                float(self.q_res),
                q_view_idx,
                float(self.search_res),
                tf_wide.cx,
                tf_wide.cy,
                tf_wide.a,
                tf_wide.b,
                tf_wide.view_idx,
                max_keep=320,
                inl_mask=inl_m,
            )
            if inl_m is not None and int(inl_m.sum()) >= 3:
                cq_i, cg_i, cw_i = extract_canonical_corrs(
                    src[inl_m],
                    dst[inl_m],
                    sc_v[inl_m],
                    float(self.q_res),
                    q_view_idx,
                    float(self.search_res),
                    tf_wide.cx,
                    tf_wide.cy,
                    tf_wide.a,
                    tf_wide.b,
                    tf_wide.view_idx,
                    max_keep=256,
                )
                a_est, b_est, v_est = fit_canonical_similarity(cq_i, cg_i, cw_i)
            else:
                a_est, b_est, v_est = fit_canonical_similarity(cq, cg, cw)
            return LocalGeoResult(
                inliers=n_inl,
                score=float(g_sc),
                coverage=float(cov),
                reproj_err=float(reproj),
                center=(float(gx), float(gy)),
                scale=float(phys_scale),
                a=float(a_est),
                b=float(b_est),
                view_idx=int(v_est),
                corr_q=cq,
                corr_g=cg,
                corr_w=cw,
            )
        return LocalGeoResult.empty()

    def _decode_batch(
        self,
        b_ids: np.ndarray,
        p0: np.ndarray,
        p1: np.ndarray,
        conf: np.ndarray,
        wide_tfs: Sequence[SimilarityTransform],
        q_view_idx: int = 0,
    ) -> list[LocalGeoResult]:
        b_len = len(wide_tfs)
        buckets: list[list[int]] = [[] for _ in range(b_len)]
        for idx, b_i in enumerate(b_ids):
            buckets[int(b_i)].append(idx)
        if b_len <= 1:
            return [
                self._decode_one_bucket(buckets[k_i], p0, p1, conf, wide_tfs[k_i], q_view_idx)
                for k_i in range(b_len)
            ]
        return list(
            self._ransac_pool.map(
                lambda k_i: self._decode_one_bucket(buckets[k_i], p0, p1, conf, wide_tfs[k_i], q_view_idx),
                range(b_len),
            )
        )

    @torch.inference_mode()
    def encode_gallery(self, r_gray: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = torch.float16 if self.use_half else torch.float32
        return self.net.backbone(r_gray.to(dtype=dtype))

    @torch.inference_mode()
    def encode_gallery_pre_s0(
        self, r_gray: torch.Tensor, qbank: ELoFTRQueryBank
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rfc, rx2, rx1 = self.encode_gallery(r_gray)
        if bool(getattr(qbank, "pre_s0", False)):
            rfc = self.net.loftr_coarse.layers[0](rfc, rfc)
        return rfc, rx2, rx1

    @torch.inference_mode()
    def verify_gray_batch_async(
        self,
        r_gray: torch.Tensor,
        qbank: ELoFTRQueryBank,
        q_indices: Sequence[int],
        wide_tfs: Sequence[SimilarityTransform],
        views: Sequence[int] | None = None,
        min_rot_inl: int = 0,
    ) -> Future[list[LocalGeoResult]]:
        if not q_indices or (views is not None and len(views) == 0):
            fut0: Future[list[LocalGeoResult]] = Future()
            fut0.set_result([LocalGeoResult.empty() for _ in q_indices])
            return fut0
        return self.verify_gallery_batch_async(
            self.encode_gallery(r_gray), qbank, q_indices, wide_tfs, views, min_rot_inl
        )

    @torch.inference_mode()
    def verify_gallery_batch_async(
        self,
        gallery: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        qbank: ELoFTRQueryBank,
        q_indices: Sequence[int],
        wide_tfs: Sequence[SimilarityTransform],
        views: Sequence[int] | None = None,
        min_rot_inl: int = 0,
        *,
        pre_s0_gallery: bool = False,
    ) -> Future[list[LocalGeoResult]]:
        if views is None:
            use_rot8 = os.environ.get("ZM_ELOFTR_ROT8", "1").strip() in ("1", "true", "True")
            use_rot5 = use_rot8 or (os.environ.get("ZM_ELOFTR_ROT5", "0").strip() in ("1", "true", "True"))
            active_views: tuple[int, ...] = (
                (0, 4, 1, 2, 3, 5, 6, 7) if use_rot8 else ((0, 4, 1, 2, 3) if use_rot5 else (0, 4))
            )
        else:
            active_views = tuple(views)
        if not q_indices or not active_views:
            fut_e: Future[list[LocalGeoResult]] = Future()
            fut_e.set_result([LocalGeoResult.empty() for _ in q_indices])
            return fut_e
        b = len(q_indices)
        n_av = len(active_views)
        rfc, rx2, rx1 = gallery
        skip_s0 = bool(getattr(qbank, "pre_s0", False))
        if skip_s0 and not pre_s0_gallery:
            rfc = self.net.loftr_coarse.layers[0](rfc, rfc)
        tfs_snap = list(wide_tfs)
        fine_min = min_rot_inl if os.environ.get("ZM_EL_BOUND_FINE", "1").strip().lower() not in ("0", "false", "no", "off") else 0
        if n_av == 1:
            dv0 = active_views[0]
            qfc0, qx20, qx10 = self._get_query_view_feats(qbank, q_indices, dv0)
            b_ids, p0, p1, mconf = self.net.match_from_feats(
                qfc0, qx20, qx10, rfc, rx2, rx1, skip_first_self=skip_s0,
                fine_views=active_views, min_rot_inl=fine_min,
            )
            if b_ids.numel() == 0:
                fut_z: Future[list[LocalGeoResult]] = Future()
                fut_z.set_result([LocalGeoResult.empty() for _ in range(b)])
                return fut_z
            if self.device.type == "cuda":
                pool_p = getattr(self, "_pin_pool", None)
                if pool_p is None:
                    pool_p = PinnedBufferPool()
                    self._pin_pool = pool_p
                b_i32 = b_ids.to(torch.int32)
                packed_f = torch.cat((p0, p1, mconf.unsqueeze(1)), dim=1)
                b_cpu, r_b = pool_p.copy_async(b_i32)
                pf_cpu, r_pf = pool_p.copy_async(packed_f)
                ev_el = torch.cuda.Event()
                ev_el.record()

                def _finish() -> list[LocalGeoResult]:
                    try:
                        ev_el.synchronize()
                        b_np = b_cpu.numpy()
                        pf_np = pf_cpu.numpy()
                        out = self._decode_batch(b_np, pf_np[:, :2], pf_np[:, 2:4], pf_np[:, 4], tfs_snap, q_view_idx=dv0)
                    finally:
                        pool_p.release(r_b)
                        pool_p.release(r_pf)
                    if min_rot_inl > 0 and dv0 not in (0, 4):
                        out = [r if r.inliers >= min_rot_inl else LocalGeoResult.empty() for r in out]
                    return out

                return self._decode_exec.submit(_finish)
            b_np = b_ids.cpu().numpy()
            p0_np = p0.cpu().numpy()
            p1_np = p1.cpu().numpy()
            mc_np = mconf.cpu().numpy()

            def _finish() -> list[LocalGeoResult]:
                out = self._decode_batch(b_np, p0_np, p1_np, mc_np, tfs_snap, q_view_idx=dv0)
                if min_rot_inl > 0 and dv0 not in (0, 4):
                    out = [r if r.inliers >= min_rot_inl else LocalGeoResult.empty() for r in out]
                return out

            return self._decode_exec.submit(_finish)

        v_per_chunk = max(1, self._el_chunk_bs // b)
        defer_fine = os.environ.get("ZM_EL_DEFER_FINE", "1").strip().lower() not in ("0", "false", "no", "off")
        b_parts: list[torch.Tensor] = []
        p0_parts: list[torch.Tensor] = []
        p1_parts: list[torch.Tensor] = []
        mc_parts: list[torch.Tensor] = []
        for vs in range(0, n_av, v_per_chunk):
            sub_vs = active_views[vs : vs + v_per_chunk]
            nv = len(sub_vs)
            if nv == 1:
                qfc_c, qx2_c, qx1_c = self._get_query_view_feats(qbank, q_indices, sub_vs[0])
                bc, p0c, p1c, mcc = self.net.match_from_feats(
                    qfc_c, qx2_c, qx1_c, rfc, rx2, rx1, skip_first_self=skip_s0,
                    fine_views=sub_vs, min_rot_inl=fine_min,
                )
            else:
                qfl = [self._get_query_view_feats(qbank, q_indices, dv) for dv in sub_vs]
                qfc_c = torch.cat([t[0] for t in qfl], dim=0)
                qx2_c = torch.cat([t[1] for t in qfl], dim=0)
                qx1_c = torch.cat([t[2] for t in qfl], dim=0)
                rfc_e = torch.cat([rfc] * nv, dim=0)
                if defer_fine:
                    rx2_e, rx1_e = rx2, rx1
                else:
                    rx2_e = torch.cat([rx2] * nv, dim=0)
                    rx1_e = torch.cat([rx1] * nv, dim=0)
                bc, p0c, p1c, mcc = self.net.match_from_feats(
                    qfc_c, qx2_c, qx1_c, rfc_e, rx2_e, rx1_e, skip_first_self=skip_s0,
                    gallery_views=nv if defer_fine else 1,
                    fine_views=sub_vs, min_rot_inl=fine_min,
                )
                del qfl, qfc_c, qx2_c, qx1_c, rfc_e, rx2_e, rx1_e
            if bc.numel() > 0:
                b_parts.append(bc + (vs * b))
                p0_parts.append(p0c)
                p1_parts.append(p1c)
                mc_parts.append(mcc)

        if not b_parts:
            fut_empty: Future[list[LocalGeoResult]] = Future()
            fut_empty.set_result([LocalGeoResult.empty() for _ in range(b)])
            return fut_empty

        if self.device.type == "cuda":
            pool_p = getattr(self, "_pin_pool", None)
            if pool_p is None:
                pool_p = PinnedBufferPool()
                self._pin_pool = pool_p
            b_all_t = torch.cat(b_parts, dim=0).to(torch.int32)
            pf_all_t = torch.cat(
                (torch.cat(p0_parts, dim=0), torch.cat(p1_parts, dim=0), torch.cat(mc_parts, dim=0).unsqueeze(1)),
                dim=1,
            )
            b_all_cpu, r_ba = pool_p.copy_async(b_all_t)
            pf_all_cpu, r_pfa = pool_p.copy_async(pf_all_t)
            ev_m = torch.cuda.Event()
            ev_m.record()
        else:
            pool_p = None
            b_all_cpu = None
            pf_all_cpu = None
            r_ba = r_pfa = None
            ev_m = None
            b_all_np_sync = torch.cat(b_parts, dim=0).cpu().numpy()
            p0_all_np_sync = torch.cat(p0_parts, dim=0).cpu().numpy()
            p1_all_np_sync = torch.cat(p1_parts, dim=0).cpu().numpy()
            mc_all_np_sync = torch.cat(mc_parts, dim=0).cpu().numpy()

        def _finish_multi() -> list[LocalGeoResult]:
            if ev_m is not None:
                assert b_all_cpu is not None and pf_all_cpu is not None and pool_p is not None
                try:
                    ev_m.synchronize()
                    b_all_np = b_all_cpu.numpy().copy()
                    pf_all_np = pf_all_cpu.numpy().copy()
                finally:
                    pool_p.release(r_ba)
                    pool_p.release(r_pfa)
                p0_all_np = pf_all_np[:, :2]
                p1_all_np = pf_all_np[:, 2:4]
                mc_all_np = pf_all_np[:, 4]
            else:
                b_all_np = b_all_np_sync
                p0_all_np = p0_all_np_sync
                p1_all_np = p1_all_np_sync
                mc_all_np = mc_all_np_sync
            buckets: list[list[list[int]]] = [[[] for _ in range(b)] for _ in range(n_av)]
            for idx, bg in enumerate(b_all_np):
                bgi = int(bg)
                buckets[bgi // b][bgi % b].append(idx)
            dv0_m = active_views[0]
            orig_res: list[LocalGeoResult] = [LocalGeoResult.empty() for _ in range(b)]
            act0 = [k_i for k_i in range(b) if len(buckets[0][k_i]) >= 4]
            if act0:
                if len(act0) == 1:
                    k0 = act0[0]
                    r0 = self._decode_one_bucket(buckets[0][k0], p0_all_np, p1_all_np, mc_all_np, tfs_snap[k0], dv0_m)
                    orig_res[k0] = r0
                else:
                    dec0 = list(
                        self._ransac_pool.map(
                            lambda k_i: self._decode_one_bucket(
                                buckets[0][k_i], p0_all_np, p1_all_np, mc_all_np, tfs_snap[k_i], dv0_m
                            ),
                            act0,
                        )
                    )
                    for k_i, r0 in zip(act0, dec0):
                        orig_res[k_i] = r0
            if min_rot_inl > 0 and dv0_m not in (0, 4):
                orig_res = [r if r.inliers >= min_rot_inl else LocalGeoResult.empty() for r in orig_res]
            for vi in range(1, n_av):
                dv = active_views[vi]
                rpos = [k_i for k_i, r in enumerate(orig_res) if r.inliers < 14]
                if not rpos:
                    break
                act_v = [k_i for k_i in rpos if len(buckets[vi][k_i]) >= 4]
                if not act_v:
                    continue
                if len(act_v) == 1:
                    kv = act_v[0]
                    vres = [
                        self._decode_one_bucket(buckets[vi][kv], p0_all_np, p1_all_np, mc_all_np, tfs_snap[kv], dv)
                    ]
                else:
                    vres = list(
                        self._ransac_pool.map(
                            lambda k_i: self._decode_one_bucket(
                                buckets[vi][k_i], p0_all_np, p1_all_np, mc_all_np, tfs_snap[k_i], dv
                            ),
                            act_v,
                        )
                    )
                for k_i, vr in zip(act_v, vres):
                    if min_rot_inl > 0 and dv not in (0, 4) and vr.inliers < min_rot_inl:
                        continue
                    if (vr.score, vr.inliers) > (orig_res[k_i].score, orig_res[k_i].inliers):
                        orig_res[k_i] = vr
            return orig_res

        return self._decode_exec.submit(_finish_multi)

    @torch.inference_mode()
    def _ensure_queries_encoded(self, qbank: ELoFTRQueryBank, q_ids: Sequence[int]) -> None:
        enc_mask = qbank.encoded_mask
        if enc_mask is None or qbank.patch_imgs is None:
            return
        miss = sorted({int(q_i) for q_i in q_ids if not enc_mask[int(q_i)]})
        if not miss:
            return
        dtype = torch.float16 if self.use_half else torch.float32
        store_dev = qbank.fc.device
        s0_layer = self.net.loftr_coarse.layers[0]
        for start in range(0, len(miss), 32):
            ids_c = miss[start : start + 32]
            batch = torch.cat([prep_patch_tensor(qbank.patch_imgs[qi], self.q_res, self.device) for qi in ids_c], dim=0)
            gray = _rgb_to_gray_01(batch).to(dtype=dtype)
            fc, x2, x1 = self.net.backbone(gray)
            if qbank.pre_s0:
                fc = s0_layer(fc, fc)
            idx_st = torch.tensor(ids_c, device=store_dev, dtype=torch.long)
            if qbank.fc_flip is not None:
                assert qbank.x2_flip is not None and qbank.x1_flip is not None
                fcf, x2f, x1f = self.net.backbone(gray.flip(-1))
                if qbank.pre_s0:
                    fcf = s0_layer(fcf, fcf)
                qbank.fc_flip[idx_st] = fcf.to(device=store_dev)
                qbank.x2_flip[idx_st] = x2f.to(device=store_dev)
                qbank.x1_flip[idx_st] = x1f.to(device=store_dev)
            qbank.q_gray[idx_st] = gray.to(device=store_dev)
            qbank.fc[idx_st] = fc.to(device=store_dev)
            qbank.x2[idx_st] = x2.to(device=store_dev)
            qbank.x1[idx_st] = x1.to(device=store_dev)
            for qi in ids_c:
                enc_mask[qi] = True
        if all(enc_mask):
            qbank.patch_imgs = None
            qbank.encoded_mask = None

    def _get_query_view_feats(
        self,
        qbank: ELoFTRQueryBank,
        q_ids: Sequence[int],
        dv: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._ensure_queries_encoded(qbank, q_ids)
        bank_dev = qbank.fc.device
        if dv == 0:
            idx_t = torch.tensor(q_ids, device=bank_dev, dtype=torch.long)
            return (
                qbank.fc[idx_t].to(device=self.device, non_blocking=True),
                qbank.x2[idx_t].to(device=self.device, non_blocking=True),
                qbank.x1[idx_t].to(device=self.device, non_blocking=True),
            )
        if dv == 4 and qbank.fc_flip is not None:
            assert qbank.x2_flip is not None and qbank.x1_flip is not None
            idx_t = torch.tensor(q_ids, device=bank_dev, dtype=torch.long)
            return (
                qbank.fc_flip[idx_t].to(device=self.device, non_blocking=True),
                qbank.x2_flip[idx_t].to(device=self.device, non_blocking=True),
                qbank.x1_flip[idx_t].to(device=self.device, non_blocking=True),
            )
        missing = sorted({int(q_i) for q_i in q_ids if (int(q_i), dv) not in qbank.rot_cache})
        fresh: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        if missing:
            m_t = torch.tensor(missing, device=bank_dev, dtype=torch.long)
            qg = qbank.q_gray[m_t].to(device=self.device, non_blocking=True)
            if dv >= 4:
                qg = qg.flip(-1)
            if dv % 4:
                qg = torch.rot90(qg, dv % 4, (-2, -1)).contiguous()
            qfc, qx2, qx1 = self.net.backbone(qg)
            if qbank.pre_s0:
                qfc = self.net.loftr_coarse.layers[0](qfc, qfc)
            store_dev = bank_dev
            for k, q_i in enumerate(missing):
                entry = (
                    qfc[k : k + 1].clone().to(device=store_dev),
                    qx2[k : k + 1].clone().to(device=store_dev),
                    qx1[k : k + 1].clone().to(device=store_dev),
                )
                if qbank.rot_cache_max > 0:
                    qbank.rot_cache[(q_i, dv)] = entry
                    qbank.rot_cache.move_to_end((q_i, dv))
                else:
                    fresh[q_i] = entry
            del qfc, qx2, qx1, qg
        fcs, x2s, x1s = [], [], []
        for q_i in q_ids:
            key = (int(q_i), dv)
            if key in qbank.rot_cache:
                qbank.rot_cache.move_to_end(key)
                fc_i, x2_i, x1_i = qbank.rot_cache[key]
            else:
                fc_i, x2_i, x1_i = fresh[int(q_i)]
            fcs.append(fc_i)
            x2s.append(x2_i)
            x1s.append(x1_i)
        while len(qbank.rot_cache) > qbank.rot_cache_max:
            qbank.rot_cache.popitem(last=False)
        return (
            torch.cat([t.to(device=self.device, non_blocking=True) for t in fcs], dim=0),
            torch.cat([t.to(device=self.device, non_blocking=True) for t in x2s], dim=0),
            torch.cat([t.to(device=self.device, non_blocking=True) for t in x1s], dim=0),
        )

    @torch.inference_mode()
    def verify_gray_batch(
        self,
        r_gray: torch.Tensor,
        qbank: ELoFTRQueryBank,
        q_indices: Sequence[int],
        wide_tfs: Sequence[SimilarityTransform],
        views: Sequence[int] | None = None,
        min_rot_inl: int = 0,
    ) -> list[LocalGeoResult]:
        return self.verify_gray_batch_async(
            r_gray, qbank, q_indices, wide_tfs, views=views, min_rot_inl=min_rot_inl
        ).result()

    @torch.inference_mode()
    def verify_for_image(
        self,
        img_gpu: torch.Tensor,
        qbank: ELoFTRQueryBank,
        items: Sequence[tuple[int, SimilarityTransform]],
        batch_size: int = 8,
    ) -> dict[int, LocalGeoResult]:
        if not items:
            return {}
        step = max(1, int(batch_size))
        out: dict[int, LocalGeoResult] = {}

        for start in range(0, len(items), step):
            chunk = items[start : start + step]
            crops: list[torch.Tensor] = []
            wide_tfs: list[SimilarityTransform] = []
            q_indices: list[int] = []
            for q_idx, tf in chunk:
                tf_wide = SimilarityTransform(
                    cx=tf.cx,
                    cy=tf.cy,
                    a=tf.a * self.context_mult,
                    b=tf.b * self.context_mult,
                    view_idx=tf.view_idx,
                )
                crop, _ = warp_aligned_crop(img_gpu, tf_wide, self.search_res, return_mask=False)
                crops.append(crop)
                wide_tfs.append(tf_wide)
                q_indices.append(q_idx)

            r_gray = _rgb_to_gray_01(torch.cat(crops, dim=0))
            orig_res = self.verify_gray_batch(r_gray, qbank, q_indices, wide_tfs)
            for q_idx, res in zip(q_indices, orig_res):
                prev = out.get(q_idx)
                if prev is None or (res.score, res.inliers) > (prev.score, prev.inliers):
                    out[q_idx] = res

        return out
