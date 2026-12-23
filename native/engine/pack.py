"""Build and verify a local native Docker/OCI archive, no registry writes."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import ast
import re
import tokenize
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "native"
ART = ROOT / "assets"
TAG = "lattice-pair:native"
APP = "opt/aeroloc/"
TARGET = ROOT / "native.tar"
CANDIDATE = BUILD / "candidate.tar"
REFERENCE = ROOT / "references" / "baseline.tar"
WEIGHTS = {"enc_b":"m_emb", "enc_l":"m_emb2", "kp_net":"m_kp", "match_sparse":"m_sp", "match_dense":"m_dn"}
OCI = "application/vnd.oci.image."
RC = b"""if [[ $$ == 1 && $- == *i* ]]; then
    trap 'exit 0' TERM
    set +o emacs +o vi
    if [[ $AERO_BG == 1 && -r $AERO_IN/queries.json ]]; then
        "$AERO_BIN/aeroloc_bin" --bg </dev/null &
    fi
fi
"""


def docker(*cmd):
    return subprocess.check_output(["docker", *cmd], text=True).strip()


def put(tar, name, data, mode=0o644):
    info = tarfile.TarInfo(name)
    info.mode = mode
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def base(tar):
    with tarfile.open(ROOT / "geo" / "noble.tar") as src:
        for item in src:
            item.mtime = 0
            tar.addfile(item, src.extractfile(item) if item.isfile() else None)


def deps(tar):
    for name in ("libcublas.so.12", "libcublasLt.so.12"):
        put(tar, APP + "bin/" + name, (ART / "runtime" / name).read_bytes())


def executable(tar, binary):
    put(tar, APP+"bin/aeroloc_bin", (BUILD/binary).read_bytes(), 0o755)


def app(tar, cutlass=False, static=False):
    put(tar, "workspace/run.py", (HERE/"run.py").read_bytes().replace(b"\r\n", b"\n"))
    put(tar, "etc/bash.bashrc", RC)
    for name, dest in WEIGHTS.items():
        put(tar, APP+"bin/"+dest+".bin", (ART / "weights" / (name+".bin")).read_bytes())
    for name in ("nn","img"):
        for suffix in ("ptx","cubin"):
            key = f"aero_{name}.{suffix}"
            data = (BUILD / key).read_bytes()
            if suffix == "ptx":
                data = re.sub(rb"//[^\n]*", b"", data)
            put(tar,APP+"bin/"+key,data)
    if not static:
        executable(tar, "aeroloc_cut" if cutlass else "aeroloc_bin")


def build(archive, level, raw=False, cutlass=False, static=False):
    layers, ids, paths = [], [], []
    counts = dict.fromkeys(("torch", "cudnn", "nvrtc"), 0)
    with tarfile.open(archive, "w") as outer:
        def blob(data, kind):
            digest = hashlib.sha256(data).hexdigest()
            path = "blobs/sha256/" + digest
            put(outer, path, data)
            return dict(mediaType=OCI + kind, size=len(data), digest="sha256:" + digest), path

        def flat(tar):
            base(tar)
            if not cutlass:
                deps(tar)
            app(tar, cutlass)
        emitters = (flat,) if raw or cutlass else (base, deps, app)
        if static:
            emitters = (base, lambda t: executable(t, "aeroloc_static"), lambda t: app(t, static=True))
        for i, emit in enumerate(emitters):
            f = io.BytesIO()
            with tarfile.open(fileobj=f, mode="w") as tar:
                emit(tar)
                for member in tar.getmembers():
                    if member.isfile() or member.issym():
                        for word in counts:
                            counts[word] += int(word in member.name.lower())
            data = f.getvalue()
            ids.append("sha256:" + hashlib.sha256(data).hexdigest())
            if i == 2 or raw or cutlass:
                desc, path = blob(data, "layer.v1.tar")
            else:
                desc, path = blob(gzip.compress(data, compresslevel=level, mtime=0), "layer.v1.tar+gzip")
            print(f"L{i} raw={len(data)} stored={desc['size']} {ids[-1]}", flush=True)
            layers.append(desc)
            paths.append(path)
        print(counts)
        if any(counts.values()):
            raise ValueError("Unexpected runtime dependencies")
        env = ["PATH=/usr/local/bin:/usr/bin:/bin",
               "LD_LIBRARY_PATH=/opt/aeroloc/bin", "PYTHONDONTWRITEBYTECODE=1",
               "AERO_HOLD=0","AERO_BG=1","AERO_BIN=/opt/aeroloc/bin",
               "AERO_IN=/input_path","AERO_OUT=/output_path"]
        cfg = dict(architecture="amd64", os="linux", rootfs=dict(type="layers", diff_ids=ids),
                   config=dict(WorkingDir="/workspace", Cmd=["python3", "/workspace/run.py"], Env=env))
        config, path = blob(json.dumps(cfg).encode(), "config.v1+json")
        manifest = dict(schemaVersion=2, mediaType=OCI+"manifest.v1+json", config=config, layers=layers)
        desc, _ = blob(json.dumps(manifest).encode(), "manifest.v1+json")
        desc["annotations"] = {"io.containerd.image.name": "docker.io/library/" + TAG,
                               "org.opencontainers.image.ref.name": TAG.split(":")[1]}
        put(outer, "index.json", json.dumps(dict(schemaVersion=2, manifests=[desc])).encode())
        put(outer, "oci-layout", b'{"imageLayoutVersion":"1.0.0"}')
        put(outer, "manifest.json", json.dumps([dict(Config=path, Layers=paths, RepoTags=[TAG])]).encode())
    print("tar bytes", archive.stat().st_size, flush=True)
    return ids


BANNED = b"""zmatch zmpre t0_native uav_loc dino eloftr lightglue
superpoint prewarm warmstart pre_rc geo_nn geo_jpg geo-match stage2a stage2b stage2c pass2_zoom
tier0 tier1 tier2 hitxy worktree loc_engine ponytail warpverifyresult denseresult alignedresult
localgeoresult fuse_and_decide _compute_burst_consensus_diff compute_robust_z unresolved_0b
0c_dual /srv/geo geo_net geo_vision geo_wait_sec geo_assets geo_timing geo_in= geo_out=""".split()
SHORT = b"zy_ zm_ v53 v56 v63 v65 v66 v70 t3-".split()
LEGACY = re.compile(rb"(?<![a-z0-9_])(?:zy|zm)(?![a-z0-9])|v(?:5[3-9]|6[0-9]|70)(?!\d)", re.I)
LIB = re.compile(r"torch|tensorrt|nvinfer|cudnn|nvrtc|numpy|openblas|/cv2", re.I)


def inventory(archive, release):
    files, base_files, app_files, bodies, names = {}, {}, {}, set(), set()
    hits, prohibited, modules = [], [], []
    binary_matches = {}

    def check(name, data, binary=False):
        low = data.lower()
        for word in BANNED:
            if word in low:
                hits.append((name, word))
        if not binary and (match := LEGACY.search(data)):
            hits.append((name, match.group()))
        for word in SHORT:
            start = 0
            while (pos := low.find(word, start)) >= 0:
                start = pos + len(word)
                # Distinguish identifiers from three incidental bytes in tensors or machine code.
                if binary:
                    left = low.rfind(b"\0", max(0, pos-256), pos)
                    right = low.find(b"\0", start, start+256)
                    binary_matches[name] = binary_matches.get(name, 0) + 1
                    if left < 0 or right < 0 or not re.fullmatch(rb"[a-z0-9_./-]+", low[left+1:right]):
                        continue
                    if word.startswith(b"v") and low[start:start+1].isdigit():
                        continue
                if word in (b"zy_",b"zm_") and pos and low[pos-1:pos].isalnum():
                    continue
                hits.append((name, word))

    with tarfile.open(archive) as tar:
        manifest, = json.load(tar.extractfile("manifest.json"))
        config = json.load(tar.extractfile(manifest["Config"]))
        if release:
            assert manifest["RepoTags"] == [TAG] and config["architecture"] == "amd64"
            index, = json.load(tar.extractfile("index.json"))["manifests"]
            def oci_blob(desc):
                raw = tar.extractfile("blobs/"+desc["digest"].replace(":", "/")).read()
                assert len(raw) == desc["size"] and "sha256:"+hashlib.sha256(raw).hexdigest() == desc["digest"]
                return json.loads(raw)
            oci = oci_blob(index)
            assert oci_blob(oci["config"]) == config and len(oci["layers"]) == len(manifest["Layers"]) in (1, 3)
            for item in tar:
                check(item.name, item.name.encode())
                if item.isfile() and item.name not in manifest["Layers"]:
                    check(item.name, tar.extractfile(item).read())
        ids = config["rootfs"]["diff_ids"]
        for i, (path, digest) in enumerate(zip(manifest["Layers"], ids, strict=True)):
            blob = tar.extractfile(path)
            with tarfile.open(fileobj=blob, mode="r|*") as layer:
                for item in layer:
                    name = item.name.removeprefix("./")
                    if release:
                        check(name, (name+" "+item.linkname).encode())
                        if LIB.search(name):
                            prohibited.append(name)
                    if not item.isfile():
                        continue
                    data = layer.extractfile(item).read()
                    files[name] = hashlib.sha256(data).digest()
                    application = name.startswith(APP) or name in ("workspace/run.py", "etc/bash.bashrc")
                    if i == 0 and not (release and application):
                        base_files[name] = files[name]
                    if release:
                        if application:
                            app_files[name] = files[name]
                        check(name, data, not name.endswith((".py",".pyc",".sh",".ptx")) and b"\0" in data[:4096])
                        if application and name.endswith(".py"):
                            assert not any(t.type == tokenize.COMMENT for t in tokenize.tokenize(io.BytesIO(data).readline))
                            assert all(ast.get_docstring(n) is None for n in ast.walk(ast.parse(data))
                                       if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)))
                        if name.endswith(".zip"):
                            with zipfile.ZipFile(io.BytesIO(data)) as z:
                                for key in z.namelist():
                                    check(key, key.encode() + b"\n" + z.read(key))
                        if name == "etc/bash.bashrc":
                            assert b"\r" not in data and data == RC
                    if name.endswith(".ptx"):
                        modules.append(name)
                        if release:
                            assert re.search(rb"(?m)^\.version 8\.4\s", data)
                            assert re.search(rb"(?m)^\.target sm_89\s", data)
                        code = re.sub(rb"//[^\n]*|/\*.*?\*/", b"", data, flags=re.S)
                        bodies.add(hashlib.sha256(re.sub(rb"\s+", b"", code)).digest())
                        entries = re.findall(rb"\.entry\s+([^\s(]+)", code)
                        assert entries
                        names.update(entries)
            if release:
                desc = oci["layers"][i]
                raw_layer = i == len(ids)-1
                assert desc["mediaType"] == OCI + ("layer.v1.tar" if raw_layer else "layer.v1.tar+gzip")
                assert path == "blobs/"+desc["digest"].replace(":", "/")
                assert desc["size"] == tar.getmember(path).size
                assert desc["digest"] == "sha256:"+hashlib.file_digest(tar.extractfile(path),"sha256").hexdigest()
                stream = tar.extractfile(path)
                with (stream if raw_layer else gzip.GzipFile(fileobj=stream)) as f:
                    assert digest == "sha256:"+hashlib.file_digest(f,"sha256").hexdigest()
    print(archive.name, "layers",len(ids),"base",len(base_files),"modules",len(modules),"symbols",len(names),flush=True)
    if release:
        print("fingerprints",len(hits),hits[:10],"prohibited",len(prohibited),prohibited[:10],flush=True)
        assert not hits and not prohibited and len(modules)==2
        assert len(names) >= 72 and b"al_align_compact" in names and all(n.startswith(b"al_") for n in names)
        assert b"al_nn_enc_post_fp16" in names and APP+"bin/m_emb2.bin" in files
        assert [k for k in app_files if k.endswith((".py",".pyc"))] == ["workspace/run.py"]
        dynamic = APP+"bin/libcublas.so.12" in files
        assert dynamic == (APP+"bin/libcublasLt.so.12" in files)
        binary = "aeroloc_bin" if dynamic else "aeroloc_static" if len(ids)==3 else "aeroloc_cut"
        assert files[APP+"bin/aeroloc_bin"] == hashlib.sha256((BUILD/binary).read_bytes()).digest()
        for name in ("nn", "img"):
            cubin = (BUILD/f"aero_{name}.cubin").read_bytes()
            assert cubin[:4] == b"\x7fELF" and cubin[48] == 89
            assert files[APP+f"bin/aero_{name}.cubin"] == hashlib.sha256(cubin).digest()
        with tarfile.open(ROOT/"geo-match-2.5-sm89.tar") as src:
            with (ROOT/"geo-match-2.5-sm89.tar").open("rb") as original:
                assert hashlib.file_digest(original, "sha256").hexdigest() == "0f210efac5e358a517fde4ff5758be0f1fc78428519d11a4673c0227b41ccc39"
            old, = json.load(src.extractfile("manifest.json"))
            unchanged = {name.replace(APP, "srv/geo/"):name for name in binary_matches
                         if not name.endswith((".bin", ".cubin", "/aeroloc_bin"))}
            unchanged.update({"srv/geo/bin/"+k+".bin":APP+"bin/"+v+".bin" for k,v in WEIGHTS.items()})
            for path in old["Layers"]:
                with tarfile.open(fileobj=src.extractfile(path),mode="r|*") as layer:
                    for item in layer:
                        if item.name in unchanged:
                            dest = unchanged.pop(item.name)
                            assert files[dest] == hashlib.file_digest(layer.extractfile(item), "sha256").digest(), dest
            assert not unchanged
        print("Short binary byte matches",sum(binary_matches.values()),binary_matches,flush=True)
        print("5/5 model files byte-identical to 2.5", flush=True)
    else:
        assert len(modules) >= 4
    return set(ids), base_files, set((app_files if release else files).values()), bodies, names


def audit(archive):
    a = inventory(REFERENCE, False)
    b = inventory(archive, True)
    common = {k:len(x & y) for k,x,y in zip(("DiffIDs","app_model_ptx","stripped_ptx","symbols"),
              (a[0],*a[2:]),(b[0],*b[2:]))}
    base = a[1].items() & b[1].items()
    print("shared", common, "OS same path+hash",len(base),sorted(k for k,v in base)[:15], "OS unique shared hashes",len(set(a[1].values()) & set(b[1].values())),flush=True)
    assert not any(common.values()) and not set(a[1].values()).intersection(b[1].values())
    for path in (REFERENCE, archive):
        with path.open("rb") as f:
            print(path.name, path.stat().st_size, "SHA256",hashlib.file_digest(f,"sha256").hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compress-level",type=int,default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--raw",action="store_true")
    mode.add_argument("--cutlass",action="store_true")
    mode.add_argument("--static",action="store_true")
    args = parser.parse_args()
    target = BUILD/"cut.tar" if args.cutlass else BUILD/"raw.tar" if args.raw else CANDIDATE
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        archive = Path(tmp) / target.name
        ids = build(archive,args.compress_level,args.raw,args.cutlass,args.static)
        audit(archive)
        if not args.raw or args.cutlass:
            print(docker("load","-i",archive))
            assert json.loads(docker("inspect","--format","{{json .RootFS.Layers}}",TAG)) == ids
        archive.replace(target)
