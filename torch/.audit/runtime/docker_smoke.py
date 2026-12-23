import hashlib, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAR = ROOT / "torch.tar"
MAN = ROOT / "torch.manifest.json"
TAG = "lattice-pair:torch"
CAL_IN = str(ROOT / "fixtures" / "eval_online_cal_v2" / "input_path")
CAL_GT = ROOT / "fixtures" / "eval_online_cal_v2" / "gt.json"
BASE_PRED = ROOT / ".audit" / "baseline" / "cal_v2" / "pred.json"
OUT_DIR = ROOT / ".audit" / "runtime" / "docker_cal_v2_out"
if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run(cmd, check=True, timeout=300):
    return subprocess.run(cmd, capture_output=True, text=True, check=check, timeout=timeout)


def iou_xywh(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    u = aw * ah + bw * bh - inter
    return inter / u if u > 0 else 0.0


def validate_schema(pred_path, n_exp):
    rows = json.loads(Path(pred_path).read_text(encoding="utf-8"))
    assert len(rows) == 2 * n_exp, f"len={len(rows)} != {2*n_exp}"
    ret, grd = {}, {}
    for r in rows:
        q = str(r["query_id"])
        if "ranking" in r:
            assert q not in ret, f"dup ret {q}"
            rk = r["ranking"]
            assert isinstance(rk, list) and len(rk) >= 5 and len(rk) == len(set(rk))
            assert all(isinstance(x, int) and x > 0 for x in rk)
            ret[q] = rk
        elif "bbox" in r:
            assert q not in grd, f"dup grd {q}"
            bb = r["bbox"]
            assert isinstance(bb, list) and len(bb) == 4 and all(math.isfinite(float(v)) for v in bb)
            assert bb[2] > 0 and bb[3] > 0 and isinstance(r["image_id"], int) and r["image_id"] > 0
            grd[q] = (r["image_id"], bb)
        else:
            raise AssertionError(f"bad row {r}")
    assert len(ret) == n_exp and len(grd) == n_exp
    return ret, grd


results = {}

# 1. Validate the release archive before loading it.
man = json.loads(MAN.read_text(encoding="utf-8"))
artifact = man["artifacts"][0]
with TAR.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if digest != artifact["archive_sha256"] or artifact["repo_tags"] != [TAG]:
    raise ValueError("Release archive or tag does not match the manifest")
results["archive_sha256"] = digest
print("[1/6] Archive verified")

# 2. docker load
t0 = time.perf_counter()
r_load = run(["docker", "load", "-i", str(TAR)])
load_s = time.perf_counter() - t0
results["docker_load_s"] = round(load_s, 2)
print(f"[2/6] docker load in {load_s:.2f}s: {r_load.stdout.strip()}")

# 3. Cold import + 7/7 cubins under CUDA_DISABLE_PTX_JIT=1 + CUDA_CACHE_DISABLE=1
probe_code = """
import os, sys, time
t0 = time.perf_counter()
import cv2, numpy
t1 = time.perf_counter()
import torch
t2 = time.perf_counter()
sys.path.insert(0, '/workspace')
import zmatch.pipeline
t3 = time.perf_counter()
from zmatch.t0_native import nvrtc_loader
from zmatch.t0_native.conv3x3_nhwc_cuda import get_nhwc_kernels
from zmatch.t0_native.d384_cuda import get_d384_kernels
from zmatch.t0_native.eloftr_cuda import get_eloftr_kernels
from zmatch.t0_native.gjpeg_rgb_cuda import get_gjpeg_kernels
from zmatch.t0_native.lg_sp_cuda import get_lg_sp_kernels
from zmatch.t0_native.tier0b_gpu import get_tier0b_kernels
from zmatch.t0_native.zncc_cuda import get_zncc_kernels
dev = torch.device('cuda')
tc0 = time.perf_counter()
ks = [
    ('conv3x3_nhwc', get_nhwc_kernels(dev)),
    ('d384', get_d384_kernels(dev)),
    ('eloftr_nhwc_v1', get_eloftr_kernels(dev)),
    ('gjpeg_batch_420_v5', get_gjpeg_kernels(dev)),
    ('lg_sp_v1', get_lg_sp_kernels(dev)),
    ('tier0b_verify_v6', get_tier0b_kernels(dev)),
    ('zncc_fused_2d_v2', get_zncc_kernels(dev)),
]
torch.cuda.synchronize()
tc1 = time.perf_counter()
assert all(v is not None for _, v in ks), f"missing cubin: {[k for k,v in ks if v is None]}"
assert 'k_conv3x3_wmma_nhwc_fp16' in ks[0][1], "missing WMMA kernel"
assert 'k_el_row_max_dual_fp16' in ks[2][1], "missing dual_mnn kernel"
assert 'k_lg_rope_qk_fp16' in ks[4][1] and 'k_sp_nms_r4_iter_fp32' in ks[4][1], "missing lg_sp kernels"
print(f"IMPORT_MS cv2_np={(t1-t0)*1e3:.1f} torch={(t2-t1)*1e3:.1f} zmatch={(t3-t2)*1e3:.1f} total={(t3-t0)*1e3:.1f}")
print(f"CUBINS_OK 7/7 cold_ms={(tc1-tc0)*1e3:.1f} nvrtc={getattr(nvrtc_loader, '_nvrtc', None)}")
"""
r_probe = run([
    "docker", "run", "--rm", "--gpus", "all", "--network", "none",
    "-e", "CUDA_DISABLE_PTX_JIT=1", "-e", "CUDA_CACHE_DISABLE=1",
    TAG, "python3", "-c", probe_code,
])
assert "ZM_STUB_HIT" not in (r_probe.stdout + r_probe.stderr), f"STUB HIT: {r_probe.stdout} {r_probe.stderr}"
results["probe_out"] = r_probe.stdout.strip()
print("[3/6] Offline cubin + import probe:\n" + r_probe.stdout.strip())

# 4. Linux Layer 1 gzip -dc | sha256sum
l1_blob = man["artifacts"][0]["layers"][1]["blob"]
r_gz = run([
    "docker", "run", "--rm", "--network", "none",
    "-v", f"{ROOT}:/rel:ro",
    "--entrypoint", "/bin/bash", TAG, "-c",
    f"python3 -c \"import tarfile,time,subprocess; tf=tarfile.open('/rel/{TAR.name}','r:'); b=tf.extractfile('{l1_blob}').read(); open('/tmp/l1.gz','wb').write(b); t0=time.perf_counter(); subprocess.run('gzip -dc /tmp/l1.gz | sha256sum',shell=True,check=True); print(f'LINUX_L1_GUNZIP_SHA_S={{time.perf_counter()-t0:.2f}}')\"",
])
results["linux_l1_gunzip"] = r_gz.stdout.strip()
print("[4/6] Linux Layer 1 gunzip+sha256:\n" + r_gz.stdout.strip())

# 5. PID-1 prerun + docker exec + SIGTERM on cal_v2
cid = None
try:
    t_start = time.perf_counter()
    r_up = run([
        "docker", "run", "-d", "-i", "--gpus", "all", "--network", "none",
        "--shm-size=2g",
        "-e", "CUDA_DISABLE_PTX_JIT=1", "-e", "CUDA_CACHE_DISABLE=1",
        "-v", f"{CAL_IN}:/input_path:ro",
        "-v", f"{ROOT / 'fixtures' / 'images'}:/input_path/images:ro",
        "-v", f"{OUT_DIR}:/output_path",
        TAG, "/bin/bash", "-i",
    ])
    cid = r_up.stdout.strip()
    time.sleep(2.5)
    r_pre = run(["docker", "exec", cid, "sh", "-c", "ls -la /dev/shm/zmpre 2>&1 || true"])
    results["prerun_2p5s"] = r_pre.stdout.strip()
    t_ex0 = time.perf_counter()
    r_ex = run(["docker", "exec", cid, "python3", "/workspace/run.py"], timeout=240)
    ex_s = time.perf_counter() - t_ex0
    tot_s = time.perf_counter() - t_start
    assert "ZM_STUB_HIT" not in (r_ex.stdout + r_ex.stderr), f"STUB HIT in run: {r_ex.stdout} {r_ex.stderr}"
    r_shm = run(["docker", "exec", cid, "sh", "-c", "test ! -e /dev/shm/zmpre && echo CLEAN || echo DIRTY"])
    assert r_shm.stdout.strip() == "CLEAN", f"/dev/shm/zmpre not cleaned: {r_shm.stdout}"
    t_st0 = time.perf_counter()
    run(["docker", "stop", "-t", "10", cid])
    stop_s = time.perf_counter() - t_st0
    r_ec = run(["docker", "inspect", "-f", "{{.State.ExitCode}}", cid])
    ec = int(r_ec.stdout.strip())
    assert ec == 0, f"SIGTERM ExitCode={ec} != 0"
    results["exec_s"] = round(ex_s, 2)
    results["total_from_start_s"] = round(tot_s, 2)
    results["stop_s"] = round(stop_s, 3)
    results["exit_code"] = ec
    results["shm_clean"] = True
    print(f"[5/6] PID-1 prerun+exec PASS: exec={ex_s:.2f}s total={tot_s:.2f}s stop={stop_s:.3f}s exit={ec} shm=CLEAN")
finally:
    if cid:
        run(["docker", "rm", "-f", cid], check=False)

# 6. Output dir + schema + cal_v2 GT score + v65 base2 parity
out_files = [p.name for p in OUT_DIR.iterdir()]
assert out_files == ["pred.json"], f"Unexpected output files: {out_files}"
ret, grd = validate_schema(OUT_DIR / "pred.json", 152)
gt = json.loads(CAL_GT.read_text(encoding="utf-8"))
r1 = sum(1 for q, g in gt.items() if ret[q][0] == g["image_id"]) / len(gt)
r5 = sum(1 for q, g in gt.items() if g["image_id"] in ret[q][:5]) / len(gt)
ious = [iou_xywh(grd[q][1], g["bbox"]) if grd[q][0] == g["image_id"] else 0.0 for q, g in gt.items()]
a05 = sum(1 for v in ious if v >= 0.5) / len(gt)
a75 = sum(1 for v in ious if v >= 0.75) / len(gt)
base_rows = json.loads(BASE_PRED.read_text(encoding="utf-8"))
base_ret = {str(x["query_id"]): x["ranking"] for x in base_rows if "ranking" in x}
base_grd = {str(x["query_id"]): x["bbox"] for x in base_rows if "bbox" in x}
t1_diff = sum(1 for q in base_ret if ret[q][0] != base_ret[q][0])
max_box = max(max(abs(u - v) for u, v in zip(grd[q][1], base_grd[q])) for q in base_grd)
results["cal_v2_docker"] = {
    "R1": r1, "R5": r5, "Acc05": a05, "Acc75": a75, "mIoU": round(sum(ious)/len(ious), 6),
    "t1_diff_vs_v65": t1_diff, "max_box_px_vs_v65": round(max_box, 4),
}
print(f"[6/6] Schema & cal_v2 Docker PASS: {results['cal_v2_docker']}")
(ROOT / ".audit" / "runtime" / "docker_smoke_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
