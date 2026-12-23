"""Score a completed local run. Never mounted in the inference container."""
import json
import math
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
dataset, output = sys.argv[1:3]
source = root / ("eval_online_" + dataset)
truth = json.loads((source/"gt.json").read_bytes())
rows = json.loads((Path(output)/"pred.json").read_bytes())
images = {x["image_id"]: source/"input_path"/"images"/x["file_name"]
          for x in json.loads((source/"input_path"/"info.json").read_bytes())}
dims = {x["image_id"]:(x["width"],x["height"]) for x in json.loads((source/"input_path"/"info.json").read_bytes())}
queries = json.loads((source/"input_path"/"queries.json").read_bytes())
qids = {q["query_id"] for q in queries}
assert {r["query_id"] for r in rows}==qids
pred = {str(x["query_id"]): x for x in rows if x["type"] == "grounding"}
ranking = {str(x["query_id"]): x["ranking"] for x in rows if x["type"] == "retrieval"}
assert pred.keys() == ranking.keys() == truth.keys() and len(rows) == 2*len(truth)
assert all(len(r)==len(set(r))==min(50,len(images)) and set(r)<=images.keys() and r[0]==pred[q]["image_id"] for q,r in ranking.items())
reference = root / "references" / "base2" / dataset / "pred.json"
saved = json.loads(reference.read_bytes())
v65 = {str(r["query_id"]): r for r in saved if r["type"] == "grounding"}
top1 = {str(r["query_id"]): r["ranking"][0] for r in saved if r["type"] == "retrieval"}
assert v65.keys() == top1.keys() == truth.keys() and len(saved) == 2*len(truth)
assert all(top1[q] == v65[q]["image_id"] for q in top1)
previous = root / ("aeroloc_release_"+dataset) / "pred.json"
v30 = {str(r["query_id"]):r for r in json.loads(previous.read_bytes()) if r["type"]=="grounding"}
assert v30.keys() == truth.keys()


def center(box):
    x,y,w,h = box
    return x+w/2,y+h/2


def iou(a, b, side=None):
    def box(r):
        x,y,w,h = r
        if side:
            size = 3*w if side == "3x" else side
            height = 3*h if side == "3x" else side
            x,y,w,h = x+(w-size)/2, y+(h-height)/2, size,height
        return x,y,w,h
    x,y,w,h = box(a)
    u,v,r,s = box(b)
    area = max(0,min(x+w,u+r)-max(x,u))*max(0,min(y+h,v+s)-max(y,v))
    return area/(w*h+r*s-area)


totals = {None:0., "3x":0., 384:0.}
misses, regressions = [], []
assert len(truth) == {"cal_v2":152, "mirror":200, "1048x836":836}[dataset]
for p in pred.values():
    assert all(math.isfinite(t) for t in [p["score"], *p["bbox"]])
    x,y,w,h = p["bbox"]
    width,height = dims[p["image_id"]]
    assert 0<=x<=width-128 and 0<=y<=height-128 and w==h==128. and p["category_id"]==1
    assert isinstance(p["score"],float)
log = Path(output)/"run.log"
margins = {}
stages = {}
if log.exists():
    locks = [json.loads(line[5:]) for line in log.read_text().splitlines() if line.startswith("lock ")]
    stages = {str(q):stage for q,stage,j,*_ in locks}
    patches = list(dict.fromkeys(q["image_patch"] for q in queries))
    image_ids = list(images)
    for line in log.read_text().splitlines():
        if line.startswith("margin "):
            _,idx,final,first,second,delta = line.split()
            margins[patches[int(idx)]] = (image_ids[int(first)],image_ids[int(second)],float(delta))
    margins = {str(q["query_id"]):margins[q["image_patch"]] for q in queries if q["image_patch"] in margins}
    false = [(q,stage,j) for q,stage,j,*_ in locks if j!=truth[str(q)]["image_id"]]
    print("locks",len(locks),"strict mismatches",false)
if dataset == "1048x836":
    correct = set()
    for folder in ("prof_v63_g1_eval_online_1048x836", "prof_1048_v63_gput0"):
        baseline = json.loads((root/folder/"pred.json").read_bytes())
        old = {str(x["query_id"]): x["ranking"][0] for x in baseline if x["type"]=="retrieval"}
        assert old.keys() == truth.keys()
        correct.update(q for q in old if old[q] == truth[q]["image_id"])
audit = {}
for q, p in pred.items():
    g = truth[q]
    a,b = p["image_id"],g["image_id"]
    box,ref = p["bbox"],v65[q]["bbox"]
    audit[q] = dict(top1=a,bbox=box,gt_top1=b,gt_bbox=g["bbox"],
                    v30_top1=v30[q]["image_id"],v30_bbox=v30[q]["bbox"],
                    same_v30_top1=a==v30[q]["image_id"],same_v30_bbox=box==v30[q]["bbox"],
                    center_px=math.dist(center(box),center(g["bbox"])),
                    v65_top1=top1[q],v65_bbox=ref,v65_center_px=math.dist(center(ref),center(g["bbox"])),
                    same_top1=a==top1[q],same_bbox=box==ref,v65_iou=iou(box,ref))
    audit[q].update(lock_stage=stages.get(q),top5=ranking[q][:5],
                    v65_rank=ranking[q].index(top1[q])+1 if top1[q] in ranking[q] else None)
    if q in margins and margins[q][:2] == tuple(ranking[q][:2]):
        audit[q]["top1_minus_top2"] = margins[q][2]
    if a != b:
        misses.append((q,a,b,g.get("cat")))
        if images[a].read_bytes()!=images[b].read_bytes():
            regressions.append(q)
    else:
        for side in totals:
            totals[side] += iou(p["bbox"],g["bbox"],side)
original, triple, fixed = (value/len(truth) for value in totals.values())
(Path(output)/"audit.json").write_text(json.dumps(audit,allow_nan=False,indent=2),encoding="utf-8")
errors = {q:r["center_px"] for q,r in audit.items()}
bad = {q:d for q,d in errors.items() if d>25.}
print(dataset,"max center px",max(errors.values()),"bad boxes",bad)
print("3.0 exact Top-1",sum(r["same_v30_top1"] for r in audit.values()),
      "exact bbox",sum(r["same_v30_bbox"] for r in audit.values()),
      "different IDs or boxes",[q for q,r in audit.items() if not (r["same_v30_top1"] and r["same_v30_bbox"])])
print("v65 exact Top-1",sum(r["same_top1"] for r in audit.values()),
      "differences",[q for q,r in audit.items() if not r["same_top1"]],
      "exact bbox",sum(r["same_bbox"] for r in audit.values()),
      "exact both",sum(r["same_top1"] and r["same_bbox"] for r in audit.values()),
      "min bbox IoU",min(r["v65_iou"] for r in audit.values()))
hits = len(truth)-len(misses)
print(dataset, f"{hits}/{len(truth)} = {hits/len(truth):.6f}", "original_bbox_iou",original,
      "score_v2_3x_iou",triple,"diagnostic_384_iou",fixed,
      "misses",misses[:25],"distinct misses",regressions,"equivalent",len(truth)-len(regressions))
if dataset == "1048x836":
    print("center px",{q:errors[q] for q in ("48","171","201","203")})
    print("Q7",ranking["7"][0],"Q81",ranking["81"][0],"v63 regressions",correct.intersection(regressions))
    assert hits >= 828 and ranking["7"][0] == 42 and ranking["81"][0]==27
    if "--baseline" not in sys.argv[3:]:
        assert max(errors[q] for q in ("48","201","203")) < 1 and errors["171"] == 0
elif dataset == "mirror":
    print("Q6",ranking["6"][0])
    assert not misses and ranking["6"][0] == 3
else:
    assert not misses and original >= .982 and triple >= .9939
assert not regressions, regressions
if "--baseline" not in sys.argv[3:]:
    assert max(errors.values()) <= 10.15, max(errors.items(), key=lambda item:item[1])
if log.exists():
    assert locks and not false
