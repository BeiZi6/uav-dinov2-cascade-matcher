"""Run offline GPU checks against one released image or the source tree."""
from pathlib import Path
import subprocess
import json
import re
from pack import TAG, TARGET, CANDIDATE, BUILD, audit, docker
import sys
import time
from statistics import median

HERE = Path(__file__).resolve().parent
BASE = Path(__file__).resolve().parents[1]
ROOT = BASE
ART = BASE / "assets"
GPU = ["--gpus", "all", "--network", "none", "-e", "CUDA_DISABLE_PTX_JIT=1", "-e", "CUDA_CACHE_DISABLE=1"]


def idle():
    while True:
        apps = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory",
                                        "--format=csv,noheader"],text=True).strip()
        used_apps = sum(map(int,re.findall(r"(\d+) MiB",apps)))
        stat = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.free,power.draw,power.limit",
                                        "--format=csv,noheader,nounits"], text=True).strip()
        util, used, free, power, limit = stat.splitlines()[0].split(",")
        if (used_apps < 1000 and int(free)>5400 and int(util)<35 and float(power)<30
                and not docker("ps","-q")):
            line = next((line for line in subprocess.check_output(["nvidia-smi"],text=True).splitlines()
                         if "W /" in line),"power cap unavailable")
            print("GPU utilization %, used MiB, free MiB, power W, limit W", stat, flush=True)
            print(line,flush=True)
            return
        print("GPU busy, waiting 20 seconds",stat,flush=True)
        time.sleep(20)


def schema():
    import numpy as np
    from pipeline import predictions, nms
    info = [dict(image_id=i if i%2 else str(i)) for i in range(52)]
    dims = [(500,300)]*len(info)
    ranks = [[(.9,0,dict(center=(-2,430)))],[(float("nan"),1,dict(center=(140,110)))]]
    order = np.tile(np.arange(len(info)),(2,1))
    patches = {"a":0,"b":1}
    single = [dict(query_id=q,type="grounding",image_patch=p) for q,p in zip(("01",2),patches)]
    split = [dict(item,type=t,query_id=qid) for item,ids in zip(single,[(11,"01"),("12",2)])
             for t,qid in zip((" Retrieval ","grounding"),ids)]
    paired = [dict(item,type=t) for item in single for t in ("retrieval","grounding")]
    for rows,expected in ((split,[11,"01","12",2]),(single,["01","01",2,2]),(paired,["01","01",2,2])):
        queries = json.loads(json.dumps(rows))
        pred = json.loads(json.dumps(predictions(queries,info,dims,patches,ranks,order,None),allow_nan=False))
        assert [r["query_id"] for r in pred] == expected
        assert [r["type"] for r in pred] == ["retrieval","grounding"]*2
        for i,(ret,gnd) in enumerate(zip(pred[::2],pred[1::2])):
            ranking = ret["ranking"]
            assert len(ranking)==len(set(ranking))==50 and set(ranking)<={x["image_id"] for x in info}
            gt = info[i]["image_id"]
            assert ranking[0]==gnd["image_id"]==gt and gt in ranking[:5]
            assert gnd["category_id"]==1 and isinstance(gnd["score"],float) and np.isfinite(gnd["score"])
            assert gnd["bbox"]==[[0.,172.,128.,128.],[76.,46.,128.,128.]][i]
        print("schema",len(rows),"->",len(pred),"R1 R5 Acc05 Acc75 = 1")
    peaks = np.array([[[.98,0,0,384,0],[.97,210,0,444,0],[.96,245,0,444,0]]],np.float32)
    assert nms(peaks)[0,:2,1].tolist()==[0.,245.]


def mounts(dataset, output, queries=None):
    inp = BASE / ("eval_online_"+dataset) / "input_path"
    output.mkdir(exist_ok=True)
    args = ["-v", f"{output}:/output_path"]
    for name in ("info.json","queries.json","patches","images"):
        src = queries if name=="queries.json" and queries else (inp/name).resolve()
        if src.is_dir() and any(p.is_symlink() for p in src.iterdir()):
            stage = ROOT / (dataset+"_"+name)
            stage.mkdir(exist_ok=True)
            for p in src.iterdir():
                dst = stage/p.name
                if not dst.exists():
                    dst.hardlink_to(p.resolve())
                if not dst.samefile(p.resolve()):
                    raise ValueError(dst)
            src = stage
        args.extend(["-v", f"{src}:/input_path/{name}:ro"])
    return args


def run(dataset, mode, paired=False):
    output = BUILD / (("paired_" if paired else "")+mode+"_"+dataset)
    command = ["docker","run","--rm",*GPU,*mounts(dataset,output)]
    (output/"pred.json").unlink(missing_ok=True)
    if mode == "baseline":
        command += ["-e","AERO_PROFILE=1","aeroloc:3.0","python3","/workspace/run.py"]
    else:
        command += ["-e","AERO_PROFILE=1"]
        if mode.startswith("dev"):
            command += ["-v",f"{ART/'weights'/'enc_l.bin'}:/opt/aeroloc/bin/m_emb2.bin:ro"]
            for name in ("aero_nn.cubin","aero_img.cubin","aeroloc_bin"):
                command += ["-v",f"{BUILD/name}:/opt/aeroloc/bin/{name}:ro"]
            command += ["-v",f"{HERE/'run.py'}:/workspace/run.py:ro"]
        if "large" in mode:
            command += ["-e","AERO_LARGE=1","-e","AERO_CACHE_MB=1152"]
        command += [TAG,"python3","/workspace/run.py"]
    idle()
    power = output/"power.csv"
    with power.open("w") as samples, (output/"run.log").open("w",encoding="utf-8") as log:
        with subprocess.Popen(["nvidia-smi","--query-gpu=power.draw,utilization.gpu,memory.used",
                               "--format=csv,noheader,nounits","-lms","250"],stdout=samples) as monitor:
            try:
                start = time.perf_counter()
                with subprocess.Popen(command,stdout=subprocess.PIPE,text=True) as proc:
                    for line in proc.stdout:
                        log.write(line)
                        if not line.startswith(("lock ","decision ","margin ")):
                            print(line,end="",flush=True)
                    if proc.wait():
                        raise subprocess.CalledProcessError(proc.returncode,command)
                wall = time.perf_counter()-start
            finally:
                monitor.terminate()
    watts = [float(line.split(",")[0]) for line in power.read_text().splitlines() if line.count(",")==2]
    print(dataset,mode,"wall seconds",wall,"median W",median(watts),"samples",len(watts),flush=True)
    status = subprocess.run([sys.executable,HERE/"score.py",dataset,output]).returncode
    if mode == "baseline":
        reference = ROOT / ("aeroloc_release_"+dataset) / "pred.json"
        assert (output/"pred.json").read_bytes() == reference.read_bytes(), f"{dataset} differs from 3.0"
        print(dataset, "pred.json byte-identical to 3.0", flush=True)
    elif paired or mode == "large":
        reference = BUILD / ("release_"+dataset) / "pred.json"
        assert (output/"pred.json").read_bytes() == reference.read_bytes(), f"{dataset} differs from validated release"
        print(dataset, "pred.json byte-identical to validated release", flush=True)
    return status


def layouts():
    dataset = BASE/"eval_online_cal_v2"
    truth = json.loads((dataset/"gt.json").read_bytes())
    original = json.loads((dataset/"input_path"/"queries.json").read_bytes())
    by_patch = {row["image_patch"]:truth[str(row["query_id"])] for row in original}
    normal = json.loads((BUILD/"release_cal_v2"/"pred.json").read_bytes())
    native = {row["query_id"]:row["bbox"] for row in normal if row["type"]=="grounding"}
    boxes = {row["image_patch"]:native[row["query_id"]] for row in original if row["type"]=="grounding"}
    for name in ("split","grounding","repeated"):
        folder = "schema_"+name
        reference = ROOT/"aeroloc"/folder
        output = BUILD/folder
        args = mounts("cal_v2",output,reference/"queries.json")
        result = output/"pred.json"
        result.unlink(missing_ok=True)
        idle()
        subprocess.run(["docker","run","--rm",*GPU,*args,TAG,"python3","/workspace/run.py"],check=True)
        actual = json.loads(result.read_bytes())
        expected = json.loads((reference/"pred.json").read_bytes())
        queries = json.loads((reference/"queries.json").read_bytes())
        patches = {row["query_id"]:row["image_patch"] for row in queries}
        overlaps = []
        assert len(actual)==len(expected)==304
        for row, ref in zip(actual,expected,strict=True):
            assert (row["query_id"],row["type"]) == (ref["query_id"],ref["type"])
            patch = patches[row["query_id"]]
            gt = by_patch[patch]
            if row["type"] == "retrieval":
                assert len(set(row["ranking"])) == len(row["ranking"]) == 50
                assert row["ranking"][0] == ref["ranking"][0] == gt["image_id"]
            else:
                assert row["image_id"] == ref["image_id"] == gt["image_id"] and row["category_id"] == 1
                assert row["bbox"] == boxes[patch]
                x,y,w,h = row["bbox"]
                a,b,u,v = gt["bbox"]
                inter = max(0,min(x+w,a+u)-max(x,a))*max(0,min(y+h,b+v)-max(y,b))
                overlaps.append(inter/(w*h+u*v-inter))
        assert len(overlaps) == 152 and min(overlaps) >= .75
        print(name,"304 rows, R1 R5 Acc05 Acc75 = 1, 152 exact native boxes, min IoU",min(overlaps),flush=True)


def lifecycle():
    env = dict(v.split("=",1) for v in json.loads(docker("inspect","--format","{{json .Config.Env}}",TAG)))
    assert env["AERO_HOLD"]=="0" and env["AERO_BG"]=="1"
    print("docker inspect AERO_HOLD=0 AERO_BG=1",flush=True)
    output = BUILD/"bg_cal_v2"
    mounts_args = mounts("cal_v2", output)
    result = output/"pred.json"
    result.unlink(missing_ok=True)
    idle()
    cid = docker("run","-dit",*GPU,*mounts_args,TAG,"bash","-i")
    try:
        start = time.monotonic()
        time.sleep(2.3)
        print("early entry seconds", time.monotonic()-start, flush=True)
        with subprocess.Popen(["docker","exec",cid,"python3","/workspace/run.py"],
                              stdout=subprocess.PIPE, text=True) as proc:
            while not result.exists() and proc.poll() is None and time.monotonic()-start < 240:
                time.sleep(.02)
            published = time.monotonic()
            msg, _ = proc.communicate(timeout=5)
            elapsed = time.monotonic()-published
        print(msg,"published at",published-start,"hold",float(env["AERO_HOLD"]),"exit after publication",elapsed,flush=True)
        assert proc.returncode==0 and "Waiting for background results" in msg and msg.count("Background results ready")==1
        assert elapsed < 1. and not result.with_suffix(".json.tmp").exists()
        assert result.read_bytes() == (BUILD/"release_cal_v2"/"pred.json").read_bytes()
        print("normal and background predictions identical", flush=True)
        docker("stop","-t","5",cid)
        assert docker("wait",cid)=="0"
        print("PID1 SIGTERM passed")
        return subprocess.run([sys.executable,HERE/"score.py","cal_v2",output]).returncode
    except Exception:
        print(docker("logs",cid))
        raise
    finally:
        docker("rm","-f",cid)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "schema":
        subprocess.run(["docker","run","--rm","--network","none","-v",f"{HERE}:/src:ro",
                        "aeroloc:3.0","python3","/src/gates.py","schema_fixture"],check=True)
        sys.exit()
    if mode == "schema_fixture":
        schema()
        sys.exit()
    if mode == "layouts":
        layouts()
        sys.exit()
    if mode == "paired":
        sys.exit(max(run(dataset,image,paired=True) for dataset in ("cal_v2","mirror","1048x836")
                     for image in ("baseline","release")))
    if mode == "all":
        archive = CANDIDATE if CANDIDATE.exists() else TARGET
        audit(archive)
        print(docker("load","-i",archive),flush=True)
        subprocess.run([sys.executable, __file__, "schema"],check=True)
        failures = []
        for name in ("cal_v2","mirror","1048x836","layouts","lifecycle"):
            try:
                result = layouts() if name=="layouts" else lifecycle() if name=="lifecycle" else run(name, "release")
                if result:
                    failures.append(name)
            except Exception as error:
                print(name, error, flush=True)
                failures.append(name)
        print("failed gates",failures)
        if not failures:
            print("release audit passed for all 1188 queries, zero distinct misses and zero boxes over 25 px")
        sys.exit(bool(failures))
    if mode == "lifecycle":
        sys.exit(lifecycle())
    if mode == "models":
        idle()
        subprocess.run(["docker","run","--rm",*GPU,"-e","OPENBLAS_NUM_THREADS=1",
                        "-v",f"{HERE}:/src:ro","-v",f"{ART}:/art:ro","-v",f"{ART/'weights'}:/weights:ro",
                        "-v",f"{ART/'cases'}:/cases:ro","-v",f"{ROOT/'deps'}:/libloc:ro",
                        "aeroloc:3.0","python3","/src/test_loc_engine_linux.py",*sys.argv[2:]],check=True)
    else:
        sys.exit(max(run(name,mode) for name in sys.argv[2:]))
