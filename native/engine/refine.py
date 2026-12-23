"""Native image encoders, sparse and dense matching on contiguous device views."""
import cv2
import numpy as np
from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace
from dataclasses import replace

import photo
import ranker as rk


def crop(ctx, src, matrix, side, rgb=None, gray=None):
    mat = ctx.arena.upload(np.asarray(matrix, np.float32))
    ctx.modules["nn"].launch("al_nn_warp_crop_fp16", (side*side+255)//256, 256,
        (src, rgb, gray, mat, src.shape[1], src.shape[0], side, side*side), stream=ctx.stream)


def part(buf, i):
    return buf.view(i*(buf.nbytes//buf.shape[0]),buf.shape[1:])


def encode(ctx, src):
    b, side = src.shape[:2]
    dim = 768
    n = (side//14)**2
    g = ctx.arena.alloc((b,2*dim),np.float32)
    d = ctx.arena.alloc((b,n,dim),np.float16)
    clean = ctx.arena.alloc((b,n),np.float32)
    ctx.call("run_enc_b",src,b,side,side,g,d,clean,ctx.stream.handle)
    return g,d,clean


def matches(ctx, left, right, scale):
    b,n,c = left.shape
    alloc = ctx.arena.alloc
    sim = alloc((b,n,n),np.float16)
    ctx.call("match_batch",left,right,b,n,c,sim,ctx.stream.handle)
    z = [alloc((b,n),np.float32) for _ in range(2)]
    module = ctx.modules["nn"]
    for tr, buf in enumerate(z):
        module.launch("al_nn_dual_norm",b*n,256,(sim,buf,n,tr,scale),stream=ctx.stream)
    out = alloc((b,n,2),np.float32)
    module.launch("al_nn_dual_max",b*n,256,(sim,*z,out,n,scale),stream=ctx.stream)
    return out.to_numpy()


def keypoints(ctx, gray, count=256):
    b,h,w = gray.shape
    alloc = ctx.arena.alloc
    logits = alloc((b,h//8,w//8,65),np.float16)
    desc = alloc((b,h//8,w//8,256),np.float16)
    ctx.call("run_kp",gray,b,h,w,logits,desc,ctx.stream.handle)
    raw, kept = (alloc((b,h*w),np.float32) for _ in range(2))
    module = ctx.modules["nn"]
    for name,src,dst in (("prob",logits,raw),("nms",raw,kept)):
        module.launch("al_nn_"+name,(b*h*w+255)//256,256,(src,dst,w,b*h*w),stream=ctx.stream)
    scores = kept.to_numpy()
    ids = np.argpartition(-scores,count,axis=1)[:,:count].astype(np.int32)
    ids[np.take_along_axis(scores,ids,axis=1)<=0] = -1
    xy = alloc((b,count,2),np.float16)
    features = alloc((b,count,256),np.float16)
    valid = alloc((b,count))
    module.launch("al_nn_sample",b*count,256,(desc,ctx.arena.upload(ids),xy,features,valid,w,count),stream=ctx.stream)
    return (xy,features,valid), np.stack([ids%w,ids//w],-1).astype(np.float32)


def stack_device(ctx, rows):
    first = rows[0]
    buf = ctx.arena.alloc((len(rows),*first.shape),first.dtype)
    for i,row in enumerate(rows):
        part(buf,i).copy_d2d(row)
    return buf


def download(ctx, images):
    if not images:
        return {}
    buf = ctx.arena.alloc(sum(src.nbytes for src in images.values()))
    offset = 0
    for src in images.values():
        buf.view(offset,src.shape).copy_d2d(src)
        offset += src.nbytes
    packed = buf.to_numpy()
    offset = 0
    result = {}
    for key,src in images.items():
        result[key] = packed[offset:offset+src.nbytes].reshape(src.shape)
        offset += src.nbytes
    return result


def sparse(ctx, queries, features, b):
    x = [stack_device(ctx,[features[q][0][i] for q in queries]) for i in range(3)]
    px = np.stack([features[q][1] for q in queries])
    y,py = keypoints(ctx,b)
    size,n = px.shape[:2]
    out = ctx.arena.alloc((size,n,n),np.float32)
    ctx.call("run_lg",*x,*y,size,n,n,out,ctx.stream.handle)
    indices = ctx.arena.alloc((size,n+1),np.int32)
    ctx.modules["nn"].launch("al_nn_mutual",size,n,(out,indices,n),stream=ctx.stream)
    pairs = []
    for i,row in enumerate(indices.to_numpy()):
        left,right = np.divmod(row[1:row[0]+1],n)
        pairs.append(np.column_stack((px[i,left],py[i,right])))
    return pairs


def backbone(ctx, gray):
    batch,side,_ = gray.shape
    levels = [ctx.arena.alloc((batch,side//s,side//s,s*32),np.float16) for s in (8,4,2)]
    ctx.call("run_dense_bb",gray,batch,side,side,*levels,ctx.stream.handle)
    return levels


def dense(ctx,queries,gray,cache,b):
    batch,side,_ = b.shape
    if not 1 <= batch <= 64 or side!=192 or b.shape[2]!=192 or b.dtype!=np.float16:
        raise ValueError("invalid dense batch")
    w = side//8
    alloc = ctx.arena.alloc
    missing = list(dict.fromkeys(q for q in queries if q not in cache))
    if missing:
        levels = backbone(ctx,stack_device(ctx,[gray[q] for q in missing]))
        for i,q in enumerate(missing):
            cache[q] = [part(src,i) for src in levels]
    # Coarse attention overwrites level zero. Keep every cached feature immutable.
    maps = [[stack_device(ctx,[cache[q][k] for q in queries]) for k in range(3)],backbone(ctx,b)]
    x,y = [levels[0] for levels in maps]
    ctx.call("run_dense_coarse",x,y,batch,w,w,w,w,x,y,ctx.stream.handle)
    corr = matches(ctx,x.view(0,(batch,w*w,256)),y.view(0,(batch,w*w,256)),10./256)
    rows = []
    for i,vals in enumerate(corr):
        for j in np.argsort(-vals[:,0])[:128]:
            if not np.isfinite(vals[j]).all():
                continue
            k = int(vals[j,1])
            if vals[j,0]>.20 and all(2<=p<w-2 for p in (j%w,j//w,k%w,k//w)):
                rows.append((i,j,k,0))
    if not rows:
        return [np.empty((0,4),np.float32) for _ in range(batch)]
    fine = []
    for levels in maps:
        dst = alloc((batch,side//2,side//2,64),np.float16)
        ctx.call("run_dense_fpn",*levels,batch,side,side,dst,ctx.stream.handle)
        fine.append(dst)
    rows = np.array(rows,np.int32)
    out = alloc((len(rows),4),np.float32)
    pairs = ctx.arena.upload(rows)
    ctx.modules["nn"].launch("al_nn_fine",len(rows),256,(*fine,pairs,out,side,batch),stream=ctx.stream)
    pts = out.to_numpy()
    if not np.isfinite(pts).all():
        raise RuntimeError("invalid fine match")
    return [pts[rows[:,0]==i] for i in range(batch)]


def dual(ctx, ims, records, cache):
    keys = list(records)
    cap = 16
    scores = np.zeros((len(keys),2),np.float32)
    def resized(xs):
        return ctx.arena.upload(np.stack([cv2.resize(x,(196,196),interpolation=cv2.INTER_CUBIC) for x in xs]))
    missing = list(dict.fromkeys(q for q,_ in keys if q not in cache))
    for start in range(0,len(missing),cap):
        qs = missing[start:start+cap]
        feats = encode(ctx,resized(ims[q] for q in qs))
        for i,q in enumerate(qs):
            cache[q] = tuple(part(f,i) for f in feats)
    for start in range(0,len(keys),cap):
        chunk = keys[start:start+cap]
        qs = list(dict.fromkeys(q for q,j in chunk))
        feats = encode(ctx,resized(records[k]["w128"] for k in chunk))
        combined = []
        for k,f in enumerate(feats):
            buf = ctx.arena.alloc((len(qs)+len(chunk),*f.shape[1:]),f.dtype)
            for i,q in enumerate(qs):
                part(buf,i).copy_d2d(cache[q][k])
            buf.view(len(qs)*cache[qs[0]][k].nbytes,f.shape).copy_d2d(f)
            combined.append(buf)
        ids = ctx.arena.upload(np.array([qs.index(q) for q,j in chunk],np.int32))
        out = ctx.arena.alloc((len(chunk),2),np.float32)
        ctx.modules["nn"].launch("al_nn_similarity",len(chunk),256,
            (*combined,ids,out,len(qs),*feats[1].shape[1:]),stream=ctx.stream)
        scores[start:start+len(chunk)] = out.to_numpy()
    result = {}
    for i in range(len(keys)):
        key,(g,d) = keys[i],scores[i]
        if not np.isfinite([g,d]).all():
            continue
        r = records[key]
        hp = r["ecc_hp"]
        upper = scores[i,1] + 1e-6
        if not r.get("joint_inl") and not ((hp>=.45 and upper>=.40) or (upper>=.50 and (hp>=.28 or r["zncc"]>=.55))):
            continue
        fields = {k:v for k,v in r.items() if k in rk.PatchMetrics.__dataclass_fields__}
        result[key] = replace(rk.PatchMetrics.empty(), **dict(
            dict(joint_inl=12,joint_sim_inl=12,tight_1px=8,gauss_score=10.,med_err_q=1.5,
                 coverage=r["valid_mask"],scale=384.,hp_zncc=hp,grad_cos=r["loc_hp"],
                 emb_glob=float(g),emb_diag=float(d)), **fields))
    return result


def solve(points, matrix, roi, offset, query):
    if not np.isfinite(matrix).all() or (points is not None and not np.isfinite(points).all()):
        return None
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            return _solve(points, matrix, roi, offset, query)
    except (cv2.error, np.linalg.LinAlgError, FloatingPointError, OverflowError):
        return None


def _solve(points, matrix, roi, offset, query):
    if points is None:
        return refine_warp(matrix, roi, offset, query, np.empty(0), 0.)
    if len(points)<5:
        return None
    x,y = points[:,:2].copy(),points[:,2:].copy()
    affine, mask = cv2.estimateAffinePartial2D(x,y,ransacReprojThreshold=3.)
    if affine is None or not np.isfinite(affine).all() or mask.sum()<5 or not .55<np.linalg.norm(affine[:,0])<1.7:
        return None
    h = np.vstack((affine,[0,0,1]))
    if len(x)>=8:
        projective, good = cv2.findHomography(x,y,cv2.RANSAC,3.)
        if projective is not None and np.isfinite(projective).all() and good.sum()>=max(8,mask.sum()*.9):
            corners = np.float32([[[0,0],[191,0],[191,191],[0,191]]])
            quad = cv2.perspectiveTransform(corners,projective)[0]
            if np.isfinite(quad).all() and cv2.isContourConvex(quad) and 12000 < cv2.contourArea(quad) < 85000:
                h, mask = projective, good
    use = mask.ravel().astype(bool)
    err = np.linalg.norm(cv2.perspectiveTransform(x[None],h)[0]-y,axis=1)[use]*2/3
    coverage = cv2.contourArea(cv2.convexHull(x[use]))/(192*192)
    if not .025 <= coverage or not np.isfinite(err).all():
        return None
    return refine_warp(matrix @ h, roi, offset, query, err, coverage)


def refine_warp(matrix, roi, offset, query, err, coverage):
    forward = matrix @ np.array([[1.5,0,.25],[0,1.5,.25],[0,0,1]])
    if not np.isfinite(forward).all() or abs(np.linalg.det(forward))<1.e-9:
        return None
    inv = np.linalg.inv(forward)
    best = photo._refine_ecc_from_h(roi,inv,query)
    if best is None:
        return None
    inv, patch, valid, m = best
    if not .45 <= valid <= 1 or not np.isfinite(inv).all() or not np.isfinite(m).all():
        return None
    center = np.linalg.solve(inv,[63.5,63.5,1])
    if not np.isfinite(center).all() or abs(center[2])<1.e-8:
        return None
    center = center[:2]/center[2]+offset+.5
    if not np.isfinite(center).all():
        return None
    count = len(err)
    if not count:
        if m[3]<.15:
            return None
        return dict(center=tuple(center),scale=128*np.linalg.norm(forward[:2,0]),
            w128=patch,valid_mask=valid,zncc=m[0],hp_zncc=m[1],grad_cos=m[2],ecc_hp=m[3],
            rgb_hp=m[4],lab_sim=m[5],loc_hp=m[6],ctr_hp=m[7],raw_l1=m[8],min_blk_hp=m[9])
    return dict(center=tuple(center),joint_inl=count,joint_sim_inl=count,coverage=coverage,
        scale=128*np.linalg.norm(forward[:2,0]),tight_1px=int((err<1).sum()),
        gauss_score=float(np.exp(-.5*err**2).sum()),med_err_q=float(np.median(err)),
        w128=patch,valid_mask=valid,zncc=m[0],hp_zncc=m[1],grad_cos=m[2],ecc_hp=m[3],
        rgb_hp=m[4],lab_sim=m[5],loc_hp=m[6],ctr_hp=m[7],raw_l1=m[8],min_blk_hp=m[9])


def exact_crop(roi, offset, query):
    # A 3x area resize has nine possible sampling origins.
    if min(roi.shape[:2])<384:
        return None
    for dy in range(3):
        for dx in range(3):
            h,w = (roi.shape[0]-dy)//3,(roi.shape[1]-dx)//3
            if min(h,w)<128:
                continue
            src = roi[dy:dy+3*h,dx:dx+3*w]
            for reduced in (cv2.resize(src,(w,h),interpolation=cv2.INTER_AREA),src[1::3,1::3]):
                _,_,(x,y),_ = cv2.minMaxLoc(cv2.matchTemplate(reduced,query,cv2.TM_SQDIFF))
                if np.array_equal(reduced[y:y+128,x:x+128],query):
                    return tuple(offset+[dx+3*x+192,dy+3*y+192])


def template_peaks(gray, tpl, scale, count=2):
    h,w = tpl.shape
    if h>gray.shape[0] or w>gray.shape[1]:
        return []
    sim = cv2.matchTemplate(gray,tpl,cv2.TM_CCOEFF_NORMED)
    out = []
    for _ in range(count):
        _,score,_,(x,y) = cv2.minMaxLoc(sim)
        out.append((score,(x+w/2)*scale,(y+h/2)*scale,w*scale,0.))
        sim[max(0,y-h//2):y+h//2,max(0,x-w//2):x+w//2] = -2
    return out


def highpass(rgb):
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
    return gray-cv2.GaussianBlur(gray,(0,0),2.)


def texture_templates(im):
    for width in (41,44,48,53,56):
        base = highpass(cv2.resize(im,(width,width),interpolation=cv2.INTER_AREA))
        for angle in (-7,0,7):
            mat = cv2.getRotationMatrix2D(((width-1)/2,)*2,angle,1)
            yield cv2.warpAffine(base,mat,base.shape),angle


def texture_peaks(ctx,images,templates,count):
    def plane(im,angle):
        if im.dtype!=np.float32 or im.ndim!=2 or not im.flags.c_contiguous:
            raise ValueError("expected contiguous float32 grayscale image")
        return im.ctypes.data,*im.shape,angle
    src = np.array([plane(im,0) for im in images],np.intp)
    bank = np.array([plane(t,a) for t,a in templates],np.intp)
    out = np.full((len(src),len(bank)*count,5),-np.inf)
    if len(src) and len(bank):
        ctx.call("search",src.ctypes,len(src),bank.ctypes,len(bank),count,out.ctypes)
    return out


def refine(ctx, ims, small, paths, cache, peaks, order, pending, ranks, mark, pool, dims, cal, runner, photos, trace, original):
    from pipeline import rois, decode_rgb, rgb
    # Larger GEMMs changed close registrations. Keep the validated shapes on all GPUs.
    cap, dense_cap = 16, 8
    records = {(q,j):r for q in pending for _,j,r in ranks[q][:12]
               if r["valid_mask"]>=.50 and (r["ecc_hp"]>=.35 or (r["ecc_hp"]>=.20 and r["zncc"]>=.55))}
    encoded = {}
    warps = dual(ctx,ims,records,encoded)
    mark("embed_pass")
    def repetitive(q,j):
        return peaks[q,j,0]-runner[q,j,0,0] < .08
    remaining = []
    for q in pending:
        if ranks[q]:
            _,j,r = ranks[q][0]
            w = warps.get((q,j))
            if w and not repetitive(q,j) and w.valid_mask>=.8:
                peers = [v for (i,k),v in warps.items() if i==q and k!=j]
                hp = max((v["ecc_hp"] for _,_,v in ranks[q][1:]),default=0.)
                diag = max((v.emb_diag for v in peers),default=0.)
                l1 = min((v["raw_l1"] for _,_,v in ranks[q][1:]),default=999.)
                margin = ranks[q][0][0] - (ranks[q][1][0] if len(ranks[q])>1 else -1.)
                dh,dd = w.ecc_hp-hp,w.emb_diag-diag
                single = (w.ecc_hp>=.85 and w.emb_diag>=.86 and w.min_blk_hp>=.60
                          and dh>=.15 and dd>=.10 and peaks[q,j,0]>=peaks[q,:,0].max()-.04)
                burst = w.min_blk_hp>=.65 and (
                    (w.ecc_hp>=.992 and w.raw_l1<=min(1.2,l1-.8) and w.emb_diag>=.990 and dh>=.010 and dd>=.008)
                    or (w.direct_valid and w.direct_hp>=.995 and w.raw_l1<=min(1.,l1-.5) and w.emb_diag>=.990
                        and w.min_blk_hp>=.90 and dh>=.005 and dd>=.012)
                    or (w.ecc_hp>=.86 and w.emb_diag>=.88 and w.raw_l1<=min(5.5,l1+.5)
                        and margin>=2.2 and dh>=.045 and dd>=.025)
                    or (w.ecc_hp>=.92 and w.emb_diag>=.88 and margin>=3.5 and dh>=.048 and dd>=.035))
                verified = {k for _,k,_ in ranks[q]}
                gap = peaks[q,:,0].max()-max((peaks[q,k,0] for k in order[q] if k not in verified),default=-1.)
                if (single or burst) and gap>=.18:
                    trace[q] = ("embed_pass",j,float(w.ecc_hp),float(w.emb_diag),float(margin))
                    continue
        remaining.append(q)
    aligned, local, deep, dense_map = {}, {}, {}, {}
    candidates = {q:list(dict.fromkeys([j for _,j,_ in ranks[q]]+order[q].tolist()))[:rk.Config.top_k] for q in remaining}
    gray, features, dense_cache = {}, {}, {}
    for start in range(0,len(remaining),cap):
        batch = remaining[start:start+cap]
        a = ctx.arena.alloc((len(batch),192,192),np.float16)
        for i,q in enumerate(batch):
            crop(ctx,ctx.arena.upload(ims[q]),[[2/3,0,-1/6],[0,2/3,-1/6]],192,gray=part(a,i))
            gray[q] = part(a,i)
        f,xy = keypoints(ctx,a)
        for i,q in enumerate(batch):
            features[q] = ([part(src,i) for src in f],xy[i])

    def verify(selected, zoom=1., flip=False, template=False):
        updates = {}
        def drain(batch):
            for key,is_dense,future in batch:
                r = future.result()
                if r is None:
                    continue
                old = updates.get(key) or records.get(key)
                if old is None or r["ecc_hp"]>old["ecc_hp"]:
                    if old and old.get("direct_valid"):
                        r.update({k:v for k,v in old.items() if k.startswith("direct_")})
                    r["dense"] = is_dense
                    updates[key] = r
        previous = []
        def batches():
            chunk = []
            for mb,jobs in rois(ctx,cache,paths,selected,pool):
                for q,j,rid,peak in jobs:
                    chunk.append((q,j,rid,peak,mb))
                    if len(chunk)==cap:
                        yield chunk
                        chunk = []
            if chunk:
                yield chunk
        for chunk in batches():
            size = len(chunk)
            if not template:
                b = ctx.arena.alloc((size,192,192),np.float16)
            meta = []
            for i,(q,j,rid,peak,mb) in enumerate(chunk):
                _,cx,cy,scale,ang = peak
                theta = np.radians(ang if ang%90==0 else -ang)
                linear = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])*scale*zoom/192
                if flip:
                    linear[:,0] *= -1
                offset = np.array([mb.roi_rx0_np[rid],mb.roi_ry0_np[rid]])
                roi = mb.get_gpu_hwc(rid)
                mat = np.column_stack((linear,[cx-.5,cy-.5]-offset-linear.sum(1)*95.5))
                if not template:
                    crop(ctx,roi,mat,192,gray=part(b,i))
                meta.append((np.vstack((mat,[0,0,1])),roi,offset))
            queries = [job[0] for job in chunk]
            pairs = [] if template else sparse(ctx,queries,features,b)
            retry = [i for i,p in enumerate(pairs) if len(p)<16]
            neural = {}
            for k in range(0,len(retry),dense_cap):
                sub = retry[k:k+dense_cap]
                neural.update(zip(sub,dense(ctx,[queries[i] for i in sub],gray,dense_cache,
                                            stack_device(ctx,[part(b,i) for i in sub]))))
            keep = []
            for i,(q,j,rid,_,mb) in enumerate(chunk):
                pts = None if template else (np.concatenate((pairs[i],neural[i])) if i in neural else pairs[i])
                if template or len(pts)>=5:
                    keep.append((i,q,j,(id(mb),rid),pts))
            host = download(ctx,{rid:meta[i][1] for i,q,j,rid,pts in keep})
            futures = []
            for i,q,j,rid,pts in keep:
                mat,_,off = meta[i]
                futures.append(((q,j),i in neural,pool.submit(solve,pts,mat,host[rid],off,photos[q])))
            drain(previous)
            previous = futures
        drain(previous)
        for key,w in dual(ctx,ims,updates,encoded).items():
            warps[key] = w
            r = records[key] = updates[key]
            if not r.get("joint_inl"):
                continue
            local.pop(key,None)
            deep.pop(key,None)
            dest = deep if r["dense"] else local
            dest[key] = rk.SparseMatch(r["joint_inl"],r["gauss_score"],r["coverage"],
                r["med_err_q"],r["center"],r["scale"],r["tight_1px"],r["gauss_score"],r["med_err_q"])

    selected = defaultdict(list)
    for q in remaining:
        best = max((w.ecc_hp for (i,j),w in warps.items() if i==q),default=0.)
        for j in candidates[q]:
            if (best>=.60 and j not in order[q,:3] and (best>=.95 or
                    (j not in order[q,:12] and peaks[q,j,0]<peaks[q,:,0].max()-.08))
                    and ((q,j) not in warps or warps[q,j].ecc_hp < best-.15)):
                continue
            selected[j].append((q,peaks[q,j]))
    verify(selected)
    # Recheck competing registrations from the original scale before discarding a burst sibling.
    recheck = defaultdict(list)
    exact_scale = defaultdict(list)
    for q in remaining:
        group = [(j,warps[q,j]) for j in candidates[q] if (q,j) in warps and warps[q,j].emb_diag>=.60]
        if len(group)<2 or max(w.ecc_hp for _,w in group)>=.985:
            continue
        for j,w in group:
            if w.ecc_hp>=.75 or w.emb_diag>=.75:
                if not np.array_equal(peaks[q,j],original[q,j]):
                    recheck[j].append((q,original[q,j]))
                if w.ecc_hp>=.80 and w.raw_l1<=6.:
                    exact_scale[j].append((q,(1.,*w.center,384.,0.)))
    verify(recheck)
    def check_crop(j,roi,offset,q):
        center = exact_crop(roi,offset,ims[q])
        if center is None and paths[j].suffix.lower()==".png":
            return exact_crop(rgb(paths[j]),np.zeros(2),ims[q])
        return center
    for mb,jobs in rois(ctx,cache,paths,exact_scale,pool):
        host = download(ctx,{rid:mb.get_gpu_hwc(rid) for _,_,rid,_ in jobs})
        futures = []
        for q,j,rid,_ in jobs:
            offset = np.array([mb.roi_rx0_np[rid],mb.roi_ry0_np[rid]])
            futures.append((q,j,pool.submit(check_crop,j,host[rid],offset,q)))
        for q,j,future in futures:
            center = future.result()
            if center is None:
                continue
            w = warps[q,j] = replace(warps[q,j],center=center,scale=384.,valid_mask=1.,ecc_hp=1.,
                emb_glob=1.,emb_diag=1.,loc_hp=1.,ctr_hp=1.,rgb_hp=1.,lab_sim=1.,zncc=1.,raw_l1=0.,
                min_blk_hp=1.,direct_valid=True,direct_hp=1.,direct_raw_l1=0.,direct_min_blk=1.)
            records[q,j] = dict(center=center,w128=ims[q],ecc_hp=w.ecc_hp,direct_valid=True)
    mark("match_pass")
    def weak(q):
        group = sorted(((w.ecc_hp,j,w) for (i,j),w in warps.items() if i==q),reverse=True)
        if not group:
            return True
        hp,j,w = group[0]
        d = w.emb_diag
        if w.valid_mask<.45 or (hp<.78 and len(group)>1 and group[1][0]>=hp-.025 and d<.62):
            return True
        n = records[q,j].get("joint_inl",0)
        return not ((hp>=.68 and d>=.44 and n>=8) or (hp>=.52 and d>=.52 and n>=10)
                    or (d>=.58 and n>=14) or (d>=.70 and n>=10) or (hp>=.80 and d>=.36 and n>=6)
                    or (hp>=.55 and d>=.45))
    tail = [q for q in remaining if weak(q)]
    if tail:
        query = ctx.arena.upload(np.stack([cv2.resize(ims[q],(196,196)) for q in tail]))
        g,tokens,_ = encode(ctx,query)
        gv = g.to_numpy()
        proposals = np.empty((len(tail),len(paths)),np.float32)
        for start in range(0,len(small),cap):
            group = small[start:start+cap]
            imgs = ctx.arena.alloc((len(group),196,196,3))
            for i,src in enumerate(group):
                h,w,_ = src.shape
                crop(ctx,src,[[w/196,0,0],[0,h/196,0]],196,rgb=part(imgs,i))
            gg,_,_ = encode(ctx,imgs)
            proposals[:,start:start+len(group)] = gv @ gg.to_numpy().T
        mark("global_pass")
        selected = defaultdict(list)
        for row,q in enumerate(tail):
            ids = list(dict.fromkeys(candidates[q]+np.argsort(-proposals[row],kind="stable")[:100].tolist()))
            scores = []
            for start in range(0,len(ids),cap):
                js = ids[start:start+cap]
                img = ctx.arena.alloc((len(js),196,196,3))
                repeated = ctx.arena.alloc((len(js),196,768),np.float16)
                for i,j in enumerate(js):
                    _,x,y,scale,angle = peaks[q,j]
                    u = scale/(196*8)
                    crop(ctx,small[j],[[u,0,x/8-98*u],[0,u,y/8-98*u]],196,rgb=part(img,i))
                    part(repeated,i).copy_d2d(part(tokens,row))
                _,d,_ = encode(ctx,img)
                for j,corr in zip(js,matches(ctx,repeated,d,20.)):
                    score = float(np.partition(corr[:,0],-26)[-26:].mean())
                    scores.append((score,j))
                    if score>.05:
                        dense_map[q,j] = rk.CoarseScore(score,int((corr[:,0]>.2).sum()),float((corr[:,0]>.2).mean()),None,0)
            scores.sort(key=lambda x:-x[0])
            candidates[q] = list(dict.fromkeys(candidates[q][:6]+[j for _,j in scores]))[:rk.Config.top_k]
            for j in candidates[q]:
                peak = peaks[q,j].copy()
                if (q,j) in warps:
                    peak[1:3] = warps[q,j].center
                selected[j].append((q,peak))
        mark("refine_pass")
        verify(selected,1.25)
        mark("zoom_pass")
    unresolved = [q for q in remaining if weak(q)]
    gallery = {}
    def prepare_gallery(js):
        missing = sorted(set(js).difference(gallery))
        for start in range(0,len(missing),32):
            group = missing[start:start+32]
            host = download(ctx,{j:small[j] for j in group})
            gallery.update(zip(group,pool.map(highpass,host.values())))

    @lru_cache(None)
    def templates(q):
        return list(texture_templates(ims[q]))

    def search(js,tpls):
        found = texture_peaks(ctx,[gallery[j] for j in js],tpls,1)
        hits = [(tuple(row[0]),j) for j,row in zip(js,found) if np.isfinite(row[0,0])]
        return sorted(hits,key=lambda item:-item[0][0])

    def verify_templates(shortlists):
        selected = defaultdict(list)
        for q,js in shortlists.items():
            found = search(js,templates(q))[:rk.Config.top_k]
            for peak,j in found:
                selected[j].append((q,peak))
                if (q,j) not in warps:
                    peaks[q,j,1:] = peak[1:]
            candidates[q] = list(dict.fromkeys([j for _,j in found]+candidates[q]))
        verify(selected,template=True)

    if unresolved:
        initial = {q:list(dict.fromkeys(candidates[q]+order[q,:128].tolist())) for q in unresolved}
        prepare_gallery(j for js in initial.values() for j in js)
        verify_templates(initial)
        mark("fallback_pass")
        extra = {}
        for q,js in initial.items():
            if not weak(q):
                continue
            others = sorted(set(range(len(small))).difference(js))
            prepare_gallery(others)
            zero = [(tpl,a) for tpl,a in templates(q) if not a and len(tpl) in (41,48,56)]
            extra[q] = [j for _,j in search(others,zero)[:24]]
        if extra:
            verify_templates(extra)
            mark("full_gallery_rescue")

    hard = [q for q in unresolved if weak(q)]
    if hard:
        # Match pooled query grids under the eight dihedral transforms against every gallery token map.
        qimg = ctx.arena.upload(np.stack([cv2.resize(ims[q],(224,224),interpolation=cv2.INTER_CUBIC) for q in hard]))
        grid = encode(ctx,qimg)[1].to_numpy().reshape(len(hard),16,16,768).astype(np.float32)
        banks = {}
        for k in range(2,7):
            pooled = np.stack([grid[:,i*16//k:((i+1)*16+k-1)//k,j*16//k:((j+1)*16+k-1)//k].mean((1,2))
                               for i in range(k) for j in range(k)],1).reshape(len(hard),k,k,768)
            pooled /= np.maximum(np.linalg.norm(pooled,axis=-1,keepdims=True),1.e-6)
            banks[k] = ctx.arena.upload(np.stack([np.rot90(base,-r,(1,2))
                for base in (pooled,pooled[:,:,::-1]) for r in range(4)],1).astype(np.float16))
        found = defaultdict(list)
        for start in range(0,len(small),min(cap,32)):
            group = small[start:start+min(cap,32)]
            imgs = ctx.arena.alloc((len(group),364,364,3))
            for i,src in enumerate(group):
                h,w,_ = src.shape
                crop(ctx,src,[[w/364,0,0],[0,h/364,0]],364,rgb=part(imgs,i))
            _,tokens,clean = encode(ctx,imgs)
            winners = ctx.arena.alloc((len(banks),len(hard),len(group),2),np.float32)
            for i,(k,bank) in enumerate(banks.items()):
                ctx.modules["nn"].launch("al_nn_gallery", (len(group),len(hard)),256,
                    (bank,tokens,clean,part(winners,i),k),stream=ctx.stream)
            rows = winners.to_numpy()
            for row,q in enumerate(hard):
                for i in range(len(group)):
                    j = start+i
                    k = int(rows[:,row,i,0].argmax())+2
                    score,loc = rows[k-2,row,i]
                    view,pos = divmod(int(loc),(27-k)**2)
                    y,x = divmod(pos,27-k)
                    w,h = dims[j]
                    found[q].append((float(score),j,view,((x+k/2)*w/26,(y+k/2)*h/26,k*np.sqrt(w*h)/26)))
        for flip in (False,True):
            selected = defaultdict(list)
            for q,hits in found.items():
                top = sorted(hits,key=lambda v:-v[0])[:24]
                for score,j,view,(x,y,side) in top:
                    if (view>=4)==flip:
                        selected[j].append((q,(score,x,y,side,90*(view%4))))
                        if j not in candidates[q]:
                            candidates[q].append(j)
            verify(selected,flip=flip)
        mark("gallery_pass")

    hard = [q for q in hard if weak(q)]
    third_jobs = defaultdict(list)
    for q in hard:
        for j in candidates[q][:5]:
            third_jobs[j].append(q)
    def third_scale(j):
        full = decode_rgb(cache.raw[j]) if j in cache.raw else rgb(paths[j])
        third = highpass(cv2.resize(full,None,fx=1/3,fy=1/3,interpolation=cv2.INTER_AREA))
        del full
        out = []
        for q in third_jobs[j]:
            query = highpass(ims[q])
            for flip,base in enumerate((query,np.fliplr(query))):
                views = [(p[0],k) for k in range(4) if (p:=template_peaks(third,np.rot90(base,-k),3,1))]
                if views:
                    peak,k = max(views,key=lambda item:item[0][0])
                    out.append((flip,q,(*peak[:4],90*k)))
        return out
    views = [defaultdict(list),defaultdict(list)]
    js = list(third_jobs)
    for start in range(0,len(js),6):
        group = js[start:start+6]
        for j,hits in zip(group,pool.map(third_scale,group)):
            for flip,q,peak in hits:
                views[flip][j].append((q,peak))
    for flip,selected in enumerate(views):
        verify(selected,flip=flip)
    mark("template_pass")
    for q in remaining:
        group = [k for k in warps if k[0]==q]
        diff = photo.burst_variance(ims[q],[records[k]["w128"] for k in group])
        for k,bd in zip(group,diff):
            w = warps[k] = replace(warps[k],burst_diff=bd)
            aligned[k] = rk.AlignedView(w.emb_glob,w.emb_diag,w.emb_diag,w.valid_mask,w.center)
        verified = sorted(group,key=lambda k:-warps[k].ecc_hp)
        order[q] = list(dict.fromkeys([j for i,j in verified]+candidates[q]+order[q].tolist()))
    dataset = SimpleNamespace(num_patches=len(ims),num_images=len(paths),patches=remaining,
        images=[SimpleNamespace(image_id=j,width=w,height=h) for j,(w,h) in enumerate(dims)])
    raw = peaks[:,:,0]
    scan = SimpleNamespace(cal_score=cal,z_score=rk.norm_z(cal),
        image_snr=np.maximum(0,raw-np.median(raw,axis=1,keepdims=True)),peaks_xy_s=peaks[:,:,None,1:4])
    decisions = rk.select_candidates(dataset,scan,order,dense_map,aligned,{},rk.Config,local,deep,warp_map=warps)
    for q in remaining:
        d = decisions[q]
        ranks[q] = [(d.score,j,dict(center=d.center)) for j in d.ranking]
    mark("rank")
    selected = defaultdict(list)
    repeat = []
    for q in pending:
        rows = ranks[q]
        if not rows:
            continue
        _,j,r = rows[0]
        best = records.get((q,j),{})
        if "transform" in best and best["ecc_hp"] < .992:
            selected[j].append((q,(1.,*best["center"],peaks[q,j,3],0.)))
        ambiguous = repetitive(q,j)
        if not best.get("direct_valid") and best.get("ecc_hp",0.) < (.97 if ambiguous else .72):
            repeat.append((q,j,r["center"],6 if ambiguous else 3))
    prepare_gallery(j for _,j,_,_ in repeat)
    def repeat_peaks(job):
        q,j,_,count = job
        return texture_peaks(ctx,[gallery[j]],templates(q),count)[0]
    for (q,j,center,count),found in zip(repeat,pool.map(repeat_peaks,repeat)):
        centers = [center]
        for peak in found:
            if peak[0]<max(50.,found[0][0]*.70) or len(centers)>8:
                break
            if all(np.linalg.norm(np.subtract(peak[1:3],c))>40 for c in centers):
                selected[j].append((q,peak))
                centers.append(peak[1:3])
    for mb,jobs in rois(ctx,cache,paths,selected,pool):
        futures = []
        host = download(ctx,{rid:mb.get_gpu_hwc(rid) for q,j,rid,_ in jobs})
        for q,j,rid,(_,cx,cy,side,ang) in jobs:
            off = np.array([mb.roi_rx0_np[rid],mb.roi_ry0_np[rid]])
            best = records.get((q,j),{})
            if "transform" in best and (cx,cy)==best["center"]:
                shift = np.eye(3)
                shift[:2,2] = off-np.array(best["origin"])
                inv = best["transform"] @ shift
                try:
                    mat = np.linalg.inv(inv) @ np.array([[2/3,0,-1/6],[0,2/3,-1/6],[0,0,1]])
                except np.linalg.LinAlgError:
                    continue
                futures.append((q,j,pool.submit(solve,None,mat,host[rid],off,photos[q])))
                continue
            mat = cv2.getRotationMatrix2D((95.5,95.5),ang,side/192)
            mat[:,2] += np.array([cx,cy])-off-96
            futures.append((q,j,pool.submit(solve,None,np.vstack((mat,[0,0,1])),
                                           host[rid],off,photos[q])))
            if ang==0 and side==384 and best.get("ecc_hp",0.)>=.90 and repetitive(q,j):
                # Recheck the nominal scale at finer spacing before ECC settles on a nearby tile.
                roi = cv2.resize(host[rid],None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
                tpl = cv2.resize(ims[q],(96,96),interpolation=cv2.INTER_AREA)
                for _,x,y,_,_ in template_peaks(highpass(roi),highpass(tpl),4,1):
                    mat[:,2] += np.array([x,y])+off-[cx,cy]
                    futures.append((q,j,pool.submit(solve,None,np.vstack((mat,[0,0,1])),
                                                   host[rid],off,photos[q])))
        for q,j,future in futures:
            alt = future.result()
            r = ranks[q][0][2]
            old = r.get("ecc_hp",records.get((q,j),{}).get("ecc_hp",0.))
            if alt and alt["ecc_hp"]>max(.55,old+1e-5):
                r.update(center=alt["center"],ecc_hp=alt["ecc_hp"])
    mark("repeat")
