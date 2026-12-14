"""Iteration 3: does quality hold as the audience grows with K fixed? Clustered audience of N viewers (N in NS), anchors placed from
the reported positions, receiver warps its NEAREST anchor only (iteration 2: same receiver as per-viewer + reprojection, half the
rate of 2 anchors, -0.3 dB). Uncoded (coding costs about the same for anchors and per-viewer streams, iteration 2).
  kmeans   k-means of the reported positions (mean distance)
  kcenter  greedy farthest-point on the reported positions (worst-case distance; the standard 2-approximation)
  pvr      every viewer gets its own view rendered at its reported pose (= K = N)
Scored on 16 random viewers per N (same RNG for all methods), drift 2 % of the rig span, 4 frames.
  cd realvideo; MVDS=n3dv/<scene> OUT=<dir> python -I <this> <stream>"""
import os, sys, json
import numpy as np, torch
sys.argv = sys.argv[:2] + ["16", "4"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import anchor_eval as A
NS, KS_, DRIFT, NE = (64, 256, 1024), (8, 16, 32, 64), 0.02, 16
frames = np.linspace(20, A.T - 21, 4).round().astype(int).tolist(); res = {}
def kcenter(x, k):
    idx = [0]
    for _ in range(k - 1): idx.append(int(torch.cdist(x, x[idx]).amin(1).argmax()))
    return x[idx]
with torch.no_grad():
    for N in NS:
        pos, tgt = A.audience("clustered", N); g = torch.Generator(device=A.DEV).manual_seed(N)
        ev = torch.randperm(N, device=A.DEV, generator=g)[:NE]
        pnow = pos[ev] + DRIFT * A.span * torch.randn(NE, 3, device=A.DEV, generator=g)
        vmv = A.look(pnow, tgt[ev] + DRIFT * 2.5 * torch.randn(NE, 3, device=A.DEV, generator=g))
        sets = {"pvr": (pos[ev], A.look(pos[ev], tgt[ev]))}       # own view at the reported pose
        for K in KS_:
            if K >= N: continue
            for nm, fn in (("kmeans", A.kmeans), ("kcenter", kcenter)):
                ca = fn(pos, K); sets[f"{nm}{K}"] = (ca, A.look(ca, A.TGT.expand(K, 3)))
        out = {k: [] for k in sets}; dist = {}
        for k, (ca, _) in sets.items():
            near = torch.arange(NE, device=A.DEV) if k == "pvr" else torch.cdist(pos[ev], ca).argmin(1)
            dist[k] = float((ca[near] - pnow).norm(dim=-1).mean() / A.span)
        for t in frames:
            ref = A.render_views(t, vmv, A.K0, A.H, A.W)[..., :3].clamp(0, 1)
            for k, (ca, vma) in sets.items():
                img, ez, sig = A.anchors(t, vma)
                for i in range(NE):
                    j = i if k == "pvr" else int(torch.cdist(pos[ev[i]][None], ca).argmin())
                    o, _ = A.synth(img[j:j + 1], ez[j:j + 1], sig[j:j + 1], ca[j:j + 1], vma[j:j + 1], pnow[i], vmv[i])
                    out[k].append(A.psnr(o["none"], ref[i]))
        for k in sets:
            res[f"N{N}/{k}"] = dict(psnr=float(np.mean(out[k])), p10=float(np.percentile(out[k], 10)), dist=dist[k], renders=N if k == "pvr" else int(k.lstrip("kmeanscetr")))
            print(f"  N={N:5d} {k:10s} renders {res[f'N{N}/{k}']['renders']:5d}  PSNR {np.mean(out[k]):.2f}  p10 {np.percentile(out[k], 10):.2f}  mean viewer-anchor distance {dist[k]:.3f} span", flush=True)
json.dump(res, open(f"{os.environ['OUT']}/scale_{A.TAG}.json", "w"), indent=1)
