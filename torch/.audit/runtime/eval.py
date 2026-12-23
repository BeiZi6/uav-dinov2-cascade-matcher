import json, os, re, statistics, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
BASE = ROOT / ".audit" / "baseline"
OUT_ROOT = ROOT / ".audit" / "runtime" / "ab_eval"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
MODELS = str(ROOT / "v17" / "models")
NAT = str(ROOT / ".audit" / "runtime" / "native")

DATASETS_ALL = [
    ("cal_v2", str(ROOT / "fixtures" / "eval_online_cal_v2" / "input_path"), str(ROOT / "fixtures" / "eval_online_cal_v2" / "gt.json")),
    ("mirror", str(ROOT / "fixtures" / "eval_online_mirror" / "input_path"), str(ROOT / "fixtures" / "eval_online_mirror" / "gt.json")),
]

V67_FLAGS = {
    "ZM_SP_CONV1A_FAST": "1",
    "ZM_SP_WMMA_1B": "0",
    "ZM_SP_WMMA_HI": "0",
    "ZM_SP_WMMA_DEEP": "0",
    "ZM_SP_WMMA": "0",
    "ZM_SP_FUSED_NMS": "0",
    "ZM_LG_FUSED_CUDA": "0",
    "ZM_EL_DUAL_MNN_CUDA": "0",
    "ZM_DINO_FUSED_ADDLN": "0",
    "ZM_EL_FINE_WMMA": "1",
    "ZM_EL_COARSE_NHWC": "1",
    "ZM_EL_BB_WMMA": "1",
}

RUNTIME_BASE = {
    "ZM_SP_CONV1A_FAST": "1",
    "ZM_SP_FUSED_NMS": "1",
    "ZM_LG_FUSED_CUDA": "1",
    "ZM_EL_DUAL_MNN_CUDA": "1",
    "ZM_DINO_FUSED_ADDLN": "1",
    "ZM_EL_FINE_WMMA": "1",
    "ZM_EL_COARSE_NHWC": "1",
    "ZM_EL_BB_WMMA": "1",
}

RUNS = [
    ("V67_REF",       V67_FLAGS, DATASETS_ALL),
    ("RUNTIME_SAFE",      {**RUNTIME_BASE, "ZM_SP_WMMA_1B": "0", "ZM_SP_WMMA_DEEP": "0", "ZM_SP_WMMA": "0"}, DATASETS_ALL),
    ("RUNTIME_SP1B_DEEP", {**RUNTIME_BASE, "ZM_SP_WMMA_1B": "1", "ZM_SP_WMMA_DEEP": "1", "ZM_SP_WMMA": "0"}, DATASETS_ALL),
    ("RUNTIME_SP_ALL",    {**RUNTIME_BASE, "ZM_SP_WMMA_1B": "1", "ZM_SP_WMMA_DEEP": "1", "ZM_SP_WMMA": "1"}, DATASETS_ALL),
]


def iou_xywh(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    u = aw * ah + bw * bh - inter
    return inter / u if u > 0 else 0.0


def eval_gt(pred_path, gt_path):
    preds = json.loads(Path(pred_path).read_text(encoding="utf-8"))
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    ret = {str(x["query_id"]): x["ranking"] for x in preds if "ranking" in x}
    grd = {str(x["query_id"]): (x["image_id"], x["bbox"]) for x in preds if "bbox" in x}
    n = len(gt)
    r1 = r5 = a05 = a75 = 0
    ious = []
    for qid, g in gt.items():
        gi = g["image_id"]
        rk = ret[str(qid)]
        if rk and rk[0] == gi: r1 += 1
        if gi in rk[:5]: r5 += 1
        pi, pb = grd[str(qid)]
        iv = iou_xywh(pb, g["bbox"]) if pi == gi else 0.0
        ious.append(iv)
        if iv >= 0.5: a05 += 1
        if iv >= 0.75: a75 += 1
    return r1 / n, r5 / n, a05 / n, a75 / n, sum(ious) / n


def diff_preds(p_new, p_ref):
    a = json.loads(Path(p_new).read_text(encoding="utf-8"))
    b = json.loads(Path(p_ref).read_text(encoding="utf-8"))
    ra = {x["query_id"]: x for x in a if "ranking" in x}
    rb = {x["query_id"]: x for x in b if "ranking" in x}
    ga = {x["query_id"]: x for x in a if "bbox" in x}
    gb = {x["query_id"]: x for x in b if "bbox" in x}
    t1, t5f = [], []
    for q in sorted(rb):
        x, y = ra[q]["ranking"][:5], rb[q]["ranking"][:5]
        if x[0] != y[0]: t1.append((q, y[0], x[0]))
        if set(x) != set(y): t5f.append(q)
    max_b, max_q = 0.0, None
    for q in sorted(gb):
        d = max(abs(u - v) for u, v in zip(ga[q]["bbox"], gb[q]["bbox"]))
        if d > max_b: max_b, max_q = d, q
    return len(t1), len(t5f), max_b, max_q, t1[:3]


def parse_locks(log_text):
    out = {}
    for pat, key in [
        (r"\[tier0\] locked (\d+/\d+)", "tier0"),
        (r"\[tier0c\] dual-dino locked (\d+/\d+)", "tier0c"),
        (r"\[tier1-lgfast\] certified ([^\r\n]+)", "tier1_lgfast"),
        (r"\[tier1\] certified (\d+/\d+)", "tier1_cert"),
        (r"\[stage1\.5-fastlock\] locked (\d+/\d+)", "s15_lock"),
    ]:
        out[key] = re.findall(pat, log_text)
    return out


def sample_gpu(stop_ev, samples):
    while not stop_ev.is_set():
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=power.draw,clocks.sm", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
            )
            if r.returncode == 0:
                parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
                samples.append((float(parts[0]), float(parts[1])))
        except Exception:
            pass
        stop_ev.wait(0.5)


for cname, cenv, dlist in RUNS:
    for ds, ddir, gt in dlist:
        odir = OUT_ROOT / cname / ds
        odir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update({
            "ZM_PROFILE": "v60_sub30",
            "ZM_MODELS": MODELS,
            "ZM_IN": ddir,
            "ZM_OUT": str(odir),
            "ZM_POST_SLEEP_S": "0",
            "ZM_CUDNN": "0",
            "ZM_BOOT_MODE": "prerun",
            "ZM_PRE_WORKER": "1",
            "ZM_NVRTC_CACHE_DIR": NAT,
            "CUDA_DISABLE_PTX_JIT": "1",
            "CUDA_CACHE_DISABLE": "1",
            "ZM_DINO_CUDAGRAPH": "1",
            "ZM_SP_CUDAGRAPH": "1",
            "ZM_EL_CUDAGRAPH": "1",
            "ZM_LG_CUDAGRAPH": "1",
            "ZM_T0_P2_SKIP_GAP": "0",
            "PYTHONIOENCODING": "utf-8",
        })
        env.update(cenv)
        samples = []
        stop_ev = threading.Event()
        thr = threading.Thread(target=sample_gpu, args=(stop_ev, samples), daemon=True)
        thr.start()
        t0 = time.perf_counter()
        p = subprocess.run([PY, str(ROOT / "v17" / "run.py")], env=env, capture_output=True, text=True, check=True)
        dt = time.perf_counter() - t0
        stop_ev.set()
        thr.join(timeout=2)
        log_txt = p.stdout + "\n" + p.stderr
        (odir / "run.log").write_text(log_txt, encoding="utf-8")
        r1, r5, a05, a75, miou = eval_gt(odir / "pred.json", gt)
        t1, t5f, mb, mq, t1s = diff_preds(odir / "pred.json", BASE / ds / "pred.json")
        lock_eq = parse_locks(log_txt) == parse_locks((BASE / ds / "run.log").read_text(encoding="utf-8"))
        med_w = statistics.median([x[0] for x in samples]) if samples else 0.0
        med_mhz = statistics.median([x[1] for x in samples]) if samples else 0.0
        s2a = sum(float(m.group(1)) for m in re.finditer(r"stage2a_semantic\s+dt=([0-9.]+)s", log_txt))
        s2b = sum(float(m.group(1)) for m in re.finditer(r"stage2b_geo\s+dt=([0-9.]+)s", log_txt))
        t1lg = sum(float(m.group(1)) for m in re.finditer(r"tier1_lgfast\s+dt=([0-9.]+)s", log_txt))
        anom = sum(float(m.group(1)) for m in re.finditer(r"stage2c_anom_roma\s+dt=([0-9.]+)s", log_txt))
        print(
            f"{cname:14s} {ds:6s} wall={dt:5.2f}s ({med_w:4.1f}W {med_mhz:4.0f}MHz) "
            f"lgf={t1lg:4.1f} s2a={s2a:4.1f} s2b={s2b:4.1f} anom={anom:4.1f} | "
            f"R1={r1:.4f} R5={r5:.4f} A75={a75:.4f} mIoU={miou:.6f} t1={t1} t5f={t5f} mb={mb:.4f}px(Q{mq}) lk={lock_eq} {t1s}",
            flush=True,
        )
