"""Tier-0 fused ZNCC and PTX coarse snap, ECC, warp and photometric scoring."""
import ctypes
from dataclasses import dataclass

import cv2
import numpy as np

from cu_driver import DeviceBuf, CudaContext


def fused_unfold_norm_fp16_2d(sub_im4, kk, stride, sh_sub, gw):
    bs, channels, h, w = sub_im4.shape
    if (channels != 4 or sub_im4.dtype != np.float32 or min(stride, kk, sh_sub, gw) < 1
            or (sh_sub - 1)*stride + kk > h or (gw - 1)*stride + kk > w):
        raise ValueError("invalid NCHW input or patch grid")
    ctx = sub_im4.stream.context
    count = sh_sub * gw
    out = ctx.arena.alloc((4 * kk * kk, bs * count), np.float16)
    ctx.modules["vision"].launch("al_corr_fused_unfold_norm_fp16_2d", ((count+127)//128, bs), 128,
                              (sub_im4, out, bs, h, w, sh_sub, gw, stride, kk), stream=ctx.stream)
    return out


def fused_amax_pool5x5_topk4_2d(sim_2d, ang_cur, bs, n_q, nv_cur, sh_sub, gw, gy0,
                               stride, kk, sx_img, sy_img):
    if (sim_2d.shape != (n_q * nv_cur, bs * sh_sub * gw) or sim_2d.dtype != np.float16
            or ang_cur.shape != (nv_cur,) or ang_cur.dtype != np.float32
            or min(bs, n_q, nv_cur, sh_sub, gw, stride, kk) < 1):
        raise ValueError("invalid similarity matrix or angles")
    ctx = sim_2d.stream.context
    pool = int(sh_sub >= 3 and gw >= 3)
    tk = min(4, ((sh_sub+3)//4)*((gw+3)//4) if pool else sh_sub * gw)
    packed = ctx.arena.alloc((4, bs, n_q, tk), np.float32)
    out = [packed.view(i*bs*n_q*tk*4, (bs,n_q,tk)) for i in range(4)]
    ctx.modules["vision"].launch("al_corr_fused_amax_pool5x5_topk4_2d", (n_q, bs), 128,
                              (sim_2d, ang_cur, *out, bs, n_q, nv_cur, sh_sub, gw, gy0,
                               stride, kk, float(sx_img), float(sy_img), pool, tk), stream=ctx.stream)
    return packed


def zncc_gemm(templates, patches):
    ctx = templates.stream.context
    m, k = templates.shape
    rows, n = patches.shape
    if (k != rows or templates.dtype != np.float16 or patches.dtype != np.float16
            or max(m*k, m*n, n*k) >= 2**32):
        raise ValueError("expected compatible FP16 matrices with 32-bit indices")
    if patches.stream is not templates.stream:
        raise ValueError("mismatched streams")
    sim = ctx.arena.alloc((m, n), np.float16)
    ctx.call("gemm_f16", templates, patches, m, n, k, sim, ctx.stream.handle, 0)
    return sim


@dataclass
class GpuQueryBank:
    """Pre-uploaded query templates and ECC Jacobians on GPU (freed after alignment)."""
    device: CudaContext
    d_tpl_hp: DeviceBuf     # [Q, 5, 676] float32
    d_tpl_raw: DeviceBuf    # [Q, 5, 676] float32
    d_is_blurry: DeviceBuf  # [Q] int32
    is_blurry_np: np.ndarray   # [Q] bool
    d_qg: DeviceBuf         # [Q, 128*128] float32
    d_qhp: DeviceBuf        # [Q, 128*128] float32
    d_qg_u: DeviceBuf       # [Q, 112*112] float32
    d_qg_ok: DeviceBuf      # [Q] int32
    d_qhp_u: DeviceBuf      # [Q, 112*112] float32
    d_qhp_ok: DeviceBuf     # [Q] int32
    d_Tu0: DeviceBuf        # [Q, 12544] float32
    d_HJ0: DeviceBuf        # [Q, 4*12544] float32
    d_ok0: DeviceBuf        # [Q] int32
    d_Tu25: DeviceBuf       # [Q, 12544] float32
    d_HJ25: DeviceBuf       # [Q, 4*12544] float32
    d_ok25: DeviceBuf       # [Q] int32
    d_qrgb_hp: DeviceBuf    # [Q, 128*128*3] float32
    d_qrgb_u8: DeviceBuf    # [Q, 128*128*3] uint8
    d_direct: DeviceBuf
    d_qlab_u8: DeviceBuf    # [Q, 128*128*3] uint8



_PSF_SIGMAS = (0.0, 0.45, 0.7, 1.2, 1.8, 2.5)
_ECC_YY, _ECC_XX = np.mgrid[0:112, 0:112].astype(np.float64)
_ECC_U = _ECC_XX - 55.5
_ECC_V = _ECC_YY - 55.5
def _ecc_batch(hp, sigma, tu, hj, ok):
    if sigma:
        hp = np.stack([cv2.GaussianBlur(x, (0, 0), sigma) for x in hp])
    t = hp[:, 8:-8, 8:-8].astype(np.float64)
    t -= t.mean(axis=(1,2), keepdims=True)
    norm = np.linalg.norm(t, axis=(1,2))
    ok[:] = norm >= 1e-6
    t /= np.maximum(norm, 1e-6)[:,None,None]
    tu[:] = t.reshape(len(t), -1)
    gx, gy = (np.stack([cv2.Sobel(x, cv2.CV_64F, dx, 1-dx, scale=.125) for x in t])
              for dx in (1,0))
    jt = np.stack((gx, gy, _ECC_U*gx + _ECC_V*gy, _ECC_U*gy - _ECC_V*gx), axis=1).reshape(len(t),4,-1)
    hess = jt @ jt.transpose(0,2,1) + 1e-6*np.eye(4)
    hj[:] = (np.linalg.inv(hess) @ jt).reshape(len(t), -1)


def _prep_q_fast_grid(q_rgb_128: np.ndarray) -> tuple[bool, list[tuple[float, np.ndarray, np.ndarray]]]:
    qg = cv2.cvtColor(q_rgb_128, cv2.COLOR_RGB2GRAY).astype(np.float32)
    q32 = cv2.resize(qg, (32, 32), interpolation=cv2.INTER_AREA)
    q32_hp = q32 - cv2.GaussianBlur(q32, (5, 5), 1.0)
    is_blurry = bool(float(q32_hp[3:-3, 3:-3].std()) < 3.5)
    tpls: list[tuple[float, np.ndarray, np.ndarray]] = []
    for da in (-10.0, -5.0, 0.0, 5.0, 10.0):
        if abs(da) < 1e-6:
            rot_hp = q32_hp
            rot_raw = q32
        else:
            mat = cv2.getRotationMatrix2D((15.5, 15.5), da, 1.0)
            rot_hp = cv2.warpAffine(
                q32_hp, mat, (32, 32), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            rot_raw = cv2.warpAffine(
                q32, mat, (32, 32), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
        tpls.append(
            (
                da,
                np.ascontiguousarray(rot_hp[3:-3, 3:-3], dtype=np.float32),
                np.ascontiguousarray(rot_raw[3:-3, 3:-3], dtype=np.float32),
            )
        )
    return is_blurry, tpls



def _normalize(x):
    x = x - x.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm >= 1e-6), norm[..., 0]


def prepare_query_bank(q_photo, q_tpls, pool, staging):
    n = len(q_photo)
    if not n or len(q_tpls) != n:
        raise ValueError("expected one template set per query")
    spec = [("tpl_hp","f4",(5,676)), ("tpl_raw","f4",(5,676)), ("is_blurry","i4",()),
            ("qg","f4",(128,128)), ("qhp","f4",(128,128))]
    for name in ("qg","qhp"):
        spec.extend([(name+"_u","f4",(12544,)), (name+"_ok","i4",())])
    for suffix in ("0","25"):
        spec.extend([("Tu"+suffix,"f4",(12544,)), ("HJ"+suffix,"f4",(50176,)), ("ok"+suffix,"i4",())])
    spec.extend([("qrgb_hp","f4",(128,128,3)), ("qrgb_u8","u1",(128,128,3)),
                 ("qlab_u8","u1",(128,128,3)), ("direct","f4",(7,128,128))])
    layout = np.dtype([(name, dtype, (n,*shape)) for name,dtype,shape in spec])
    staging.context.bind()
    host = staging.stage(layout.itemsize)
    a = np.ndarray((),layout,buffer=(ctypes.c_ubyte*layout.itemsize).from_address(host))
    blurry = np.array([t[0] for t in q_tpls], bool)
    a["is_blurry"][:] = blurry

    def fill(start):
        sl = slice(start, start+16)
        for key, idx in (("qg",0), ("qhp",1), ("qrgb_hp",2), ("qrgb_u8",10), ("qlab_u8",11)):
            np.stack([q[idx] for q in q_photo[sl]], out=a[key][sl], casting="unsafe")
        direct = a["direct"][sl]
        direct[:,0] = a["qhp"][sl]
        direct[:,1:4] = a["qrgb_hp"][sl].transpose(0,3,1,2)
        direct[:,4:] = a["qrgb_u8"][sl].transpose(0,3,1,2)
        for idx, key in enumerate(("tpl_hp", "tpl_raw"), 1):
            t = np.array([[v[idx] for v in views] for _, views in q_tpls[sl]], np.float32)
            a[key][sl] = _normalize(t.reshape(-1,5,676))[0]
        for key, threshold in (("qg",2.), ("qhp",.35)):
            unit, norm = _normalize(a[key][sl,8:-8,8:-8].reshape(-1,12544))
            a[key+"_u"][sl] = unit
            a[key+"_ok"][sl] = norm / 112 >= threshold
        for suffix, sigma in (("0",0.), ("25",2.5)):
            _ecc_batch(a["qhp"][sl], sigma, a["Tu"+suffix][sl], a["HJ"+suffix][sl], a["ok"+suffix][sl])

    list(pool.map(fill, range(0,n,16)))
    return a, blurry, spec


def build_gpu_query_bank(device, prepared):
    a, blurry, spec = prepared
    n, layout = len(blurry), a.dtype
    buf = device.arena.alloc(layout.itemsize).upload_staged(a.ctypes.data)
    fields = {"d_"+name: buf.view(layout.fields[name][1], (n,*shape), dtype) for name,dtype,shape in spec}
    return GpuQueryBank(device, is_blurry_np=blurry, **fields)


def _pairs(inputs, bank, roi, qi, *vectors):
    rgb, offsets, w, h = inputs
    if (rgb.dtype != np.uint8 or offsets.dtype != np.int64 or w.dtype != np.int32
            or h.dtype != np.int32 or offsets.shape != w.shape or w.shape != h.shape
            or len(w.shape) != 1):
        raise ValueError("invalid ROI layout")
    if any(x.shape != (len(qi),) or not np.isfinite(x).all() for x in (roi, qi, *vectors)):
        raise ValueError("pair vectors must be finite and have equal lengths")
    for idx, bound in ((roi, w.shape[0]), (qi, len(bank.is_blurry_np))):
        if idx.dtype.kind not in 'iu' or np.any(idx < 0) or np.any(idx >= bound):
            raise ValueError("ROI or query index out of range")


def _launch(bank, name, grid, *args, block=256):
    ctx = bank.device
    ctx.modules["vision"].launch("al_align_" + name, grid, block, args, stream=ctx.stream)


def run_coarse_snap_gpu(
    d_out_rgbs: DeviceBuf,
    d_roi_rgb_off: DeviceBuf,
    d_roi_rw: DeviceBuf,
    d_roi_rh: DeviceBuf,
    qbank: GpuQueryBank,
    pair_roi_id: np.ndarray,
    pair_qi: np.ndarray,
    pair_cx_rel: np.ndarray,
    pair_cy_rel: np.ndarray,
    pair_sc: np.ndarray,
    pair_ang: np.ndarray,
    ecc_mode: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batch _coarse_scale_angle_snap on GPU-resident decoded ROIs.

    Returns (best_cc, cx_g_rel, cy_g_rel, sc_g, ccw_g) numpy float32 arrays of length P.
    """
    n_p = len(pair_qi)
    if not n_p:
        return tuple(np.empty(0, np.float32) for _ in range(5))
    inputs = d_out_rgbs, d_roi_rgb_off, d_roi_rw, d_roi_rh
    _pairs(inputs, qbank, pair_roi_id, pair_qi, pair_cx_rel, pair_cy_rel, pair_sc, pair_ang)
    a = qbank.device.arena
    roi, qi = (a.upload(x.astype(np.int32, copy=False)) for x in (pair_roi_id, pair_qi))
    cx, cy, scale, angle = (a.upload(x.astype(np.float32, copy=False))
                            for x in (pair_cx_rel, pair_cy_rel, pair_sc, pair_ang))
    rg = a.alloc((n_p, 96, 96), np.float32)
    valid, side = a.alloc(n_p, np.int32), a.alloc(n_p, np.int32)
    _launch(qbank, "coarse_prep_rg", n_p, *inputs, roi, cx, cy, scale, angle, rg, valid, side)
    # One transfer for all nine P x 6 float/int result arrays.
    data = a.alloc((9, n_p, 6), np.int32)
    outputs = [data.view(i*n_p*24, (n_p, 6)) for i in range(9)]
    _launch(qbank, "coarse_match_6scales", (6, n_p), rg, valid, side, qi, scale,
            qbank.d_tpl_hp, qbank.d_tpl_raw, qbank.d_is_blurry, *outputs)
    winners = a.alloc((5,n_p),np.float32)
    _launch(qbank, "winners", (n_p+255)//256, data, valid, side, cx, cy, scale, angle, winners, n_p, ecc_mode)
    return tuple(winners.to_numpy())


def _download(bank, qi, ws, warped, H, valid, alive, hp, zn, retry=None, initial=None, roi=None):
    n = qi.shape[0]
    fields = [("H",H), ("valid",valid), ("alive",alive), ("hp",hp), ("zn",zn)]
    if retry is not None:
        fields.append(("retry",retry))
    layout = np.dtype([(name,src.dtype,src.shape) for name,src in fields] +
                      [("metrics","f4",(n,10)), ("jobs","i4",(2*n+1,)), ("ids","i4",(n+1,))])
    arena = bank.device.arena
    buf = arena.alloc(layout.itemsize).memset_zero()
    def field(name):
        dt, offset = layout.fields[name]
        return buf.view(offset,dt.shape,dt.base)
    active = arena.alloc(n,np.int32)
    _launch(bank,"active",1,alive,bank.d_is_blurry,qi,retry,valid,hp,zn,active,n)
    _launch(bank,"score_warped_patch_batch",n,warped,valid,qi,active,bank.d_qg,bank.d_qhp,
            bank.d_qrgb_hp,bank.d_qrgb_u8,bank.d_qlab_u8,ws,field("metrics"))
    pixels = arena.alloc((n,128,128,3))
    _launch(bank,"patch",n,warped,active,valid,field("metrics"),field("ids"),pixels)
    seeds = None
    if retry is not None:
        seeds = [arena.alloc(2*n,np.int32),arena.alloc(2*n,np.int32),arena.alloc(2*n,np.float32),
                 arena.alloc((2*n,3,3),np.float64)]
        _launch(bank,"retries",1,retry,bank.d_is_blurry,qi,roi,hp,H,initial,field("jobs"),*seeds,n,block=1)
    for name,src in fields:
        field(name).copy_d2d(src)
    out = buf.to_numpy().view(layout)[0]
    count = int(out["ids"][0])
    patches = {}
    if count:
        host = pixels.view(0,(count,128,128,3)).to_numpy()
        patches = dict(zip(out["ids"][1:count+1],host))
    return out,patches,seeds


def run_snap_ecc_warp_gpu(
    d_out_rgbs: DeviceBuf,
    d_roi_rgb_off: DeviceBuf,
    d_roi_rw: DeviceBuf,
    d_roi_rh: DeviceBuf,
    qbank: GpuQueryBank,
    k_roi_id: np.ndarray,
    k_qi: np.ndarray,
    k_best_cc: np.ndarray,
    k_cx_g: np.ndarray,
    k_cy_g: np.ndarray,
    k_sc_g: np.ndarray,
    k_ccw_g: np.ndarray,
    k_has_direct: np.ndarray,
    ecc_mode: int = 0,
):
    """One main batch of at most 96 pairs, followed by both blur initializations."""
    n = len(k_qi)
    if not 1 <= n <= 96:
        raise ValueError("invalid ECC batch")
    inputs = d_out_rgbs, d_roi_rgb_off, d_roi_rw, d_roi_rh
    _pairs(inputs, qbank, k_roi_id, k_qi, k_best_cc, k_cx_g, k_cy_g, k_sc_g, k_ccw_g, k_has_direct)
    a = qbank.device.arena
    up, alloc = a.upload, a.alloc
    query = qbank.d_qg, qbank.d_qhp, qbank.d_Tu0, qbank.d_HJ0, qbank.d_ok0
    rads = np.deg2rad(k_ccw_g.astype(np.float64))
    c_a = np.cos(rads)
    s_a = np.sin(rads)
    inv_sc = 128.0 / np.maximum(16.0, k_sc_g.astype(np.float64))
    a00 = c_a * inv_sc
    a01 = -s_a * inv_sc
    a10 = s_a * inv_sc
    a11 = c_a * inv_sc
    cx_m = k_cx_g.astype(np.float64) - 0.5
    cy_m = k_cy_g.astype(np.float64) - 0.5
    tx = 63.5 - a00 * cx_m - a01 * cy_m
    ty = 63.5 - a10 * cx_m - a11 * cy_m
    H_all = np.zeros((n, 9), dtype=np.float64)
    H_all[:, 0] = a00
    H_all[:, 1] = a01
    H_all[:, 2] = tx
    H_all[:, 3] = a10
    H_all[:, 4] = a11
    H_all[:, 5] = ty
    H_all[:, 8] = 1.0

    roi, qi, direct = (up(x.astype(np.int32)) for x in (k_roi_id, k_qi, k_has_direct))
    cc = up(k_best_cc.astype(np.float32))
    H = up(H_all.reshape(n,3,3))
    initial = alloc((n, 3, 3), np.float64)
    pad, temp, hp = (alloc((n, 152, 152), np.float32) for _ in range(3))
    ok = alloc(n, np.int32)
    scores = alloc((n, 625), np.float32)
    snapped = alloc(n, np.int32).memset_zero()
    _launch(qbank, "warp_pad152_batch", n, *inputs, roi, H, None, pad, ok)
    _launch(qbank, "snap_trans_grid25", (25, n), pad, ok, qi, None, qbank.d_qg_u, qbank.d_qg_ok, scores)
    _launch(qbank, "apply_snap_trans", n, scores, ok, None, .25, H, snapped, block=1)
    skip, reuse = (alloc(n,np.int32) for _ in range(2))
    _launch(qbank, "snap_masks", 1, qbank.d_is_blurry, qi, snapped, skip, reuse, n)
    _launch(qbank, "warp_pad152_batch", n, *inputs, roi, H, reuse, pad, ok)
    _launch(qbank, "hp152_batch", n, pad, ok, temp, hp)
    _launch(qbank, "snap_trans_grid25", (25, n), hp, ok, qi, skip, qbank.d_qhp_u, qbank.d_qhp_ok, scores)
    _launch(qbank, "apply_snap_trans", n, scores, ok, skip, .22, H, None, block=1)
    del pad, temp, hp, scores
    ws = alloc((n, 128000), np.float32)
    warped = alloc((n, 144, 144, 3))
    valid, hp0, zn = (alloc(n, np.float32) for _ in range(3))
    alive, retry = (alloc(n, np.int32) for _ in range(2))
    _launch(qbank, "ecc_and_warp144_batch", n, *inputs, roi, qi, cc, direct, *query,
            qbank.d_Tu25, qbank.d_HJ25, qbank.d_ok25, int(ecc_mode), H, initial, ws, warped,
            valid, alive, hp0, zn, retry)
    out,patches,seeds = _download(qbank,qi,ws,warped,H,valid,alive,hp0,zn,retry,initial,roi)
    del ws, warped
    jobs = out["jobs"][1:1+out["jobs"][0]]
    best_hp, best_zn = out["hp"].copy(), out["zn"].copy()
    eligible = (out["valid"]>=.50) & (out["metrics"][:,3]<.90)
    for start in range(0, len(jobs), 128):
        ids = jobs[start:start+128]
        n = len(ids)
        qi,roi,sigma,H = [buf.view(start*stride,(n,*buf.shape[1:]))
                          for buf,stride in zip(seeds,(4,4,4,72))]
        ws = alloc((n, 128000), np.float32)
        warped = alloc((n, 144, 144, 3))
        valid, hp2, zn2 = (alloc(n, np.float32) for _ in range(3))
        ok = alloc(n, np.int32)
        _launch(qbank, "ecc_blur2_batch", n, *inputs, roi, qi, sigma, *query,
                int(ecc_mode), H, ws, warped, valid, ok, hp2, zn2)
        alt,alternates,_ = _download(qbank,qi,ws,warped,H,valid,ok,hp2,zn2)
        del ws, warped
        good, hp, zn = alt["alive"] != 0, alt["hp"], alt["zn"]
        np.maximum.at(best_hp, ids[good], hp[good])
        np.maximum.at(best_zn, ids[good], zn[good])
        viable = good & ((hp >= .14) | (zn >= .38)) & (hp >= out["hp"][ids] - .03)
        for j in np.flatnonzero(viable):
            i = ids[j]
            if eligible[i] and alt["metrics"][j,3] > out["metrics"][i,3] + 1.e-4:
                if j in alternates:
                    patches[i] = alternates[j]
                for name in ("H","valid","metrics"):
                    out[name][i] = alt[name][j]
    out["alive"][(out["retry"] != 0) & (best_hp < .14) & (best_zn < .38)] = 0
    for i in np.flatnonzero(out["alive"]):
        if i not in patches:
            out["alive"][i] = 0
    return out["alive"], out["H"], patches, out["valid"], out["metrics"]
