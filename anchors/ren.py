"""Iteration 4: compare with the closest prior placement, Ren et al. (IEEE TMM 2015), adapted to 3D: anchors must be a subset of the
CAPTURE cameras (as in camera-rig free-viewpoint video), chosen from the users' positions to minimise the users' total distance to
their nearest anchor (their DIBR-distance distortion proxy; solved here by greedy + swap k-medoids over the 20 training cameras).
Ours (aud): k-means of the users' positions, anchors anywhere (GS renders any pose). Also grid (k-means of the rig box) and
rig (farthest-point capture cameras, audience-agnostic).
Audiences (N = 256): seats-at-cams = 3 seats at capture-camera positions (favours camera-restricted placement);
seats-free = 3 seats uniform in the rig box. Receiver: nearest anchor only, uncoded, drift 2 % of the rig span, 16 scored viewers, 4 frames.
  cd realvideo; MVDS=n3dv/<scene> OUT=<dir> python -I <this> <stream>"""
import os, sys, json
import numpy as np, torch
sys.argv = sys.argv[:2] + ["16", "4"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import anchor_eval as A
N, KS_, DRIFT, NE = 256, (4, 8, 16), 0.02, 16
frames = np.linspace(20, A.T - 21, 4).round().astype(int).tolist(); res = {}
def kmedoids(x, cand, k):                                       # greedy then best-improvement swaps; objective = sum of nearest distances
    D = torch.cdist(x, cand); sel = []
    cost = lambda s: float(D[:, s].amin(1).sum())
    for _ in range(k): sel.append(min((c for c in range(len(cand)) if c not in sel), key=lambda c: cost(sel + [c])))
    while True:
        best = (cost(sel), None)
        for i in range(k):
            for c in range(len(cand)):
                if c in sel: continue
                s2 = sel[:i] + [c] + sel[i + 1:]; v = cost(s2)
                if v < best[0] - 1e-9: best = (v, s2)
        if best[1] is None: return cand[sel]
        sel = best[1]
# check: on points that sit exactly on two candidates, k-medoids picks those two
_c = torch.tensor([[0., 0, 0], [1, 0, 0], [5, 0, 0], [9, 0, 0]], device=A.DEV); _x = _c[[2, 2, 3, 3]]
assert sorted(kmedoids(_x, _c, 2)[:, 0].tolist()) == [5., 9.]
def audience(kind, n, g):
    if kind == "seats-at-cams": seats = A.C_rig[torch.randperm(len(A.C_rig), generator=torch.Generator().manual_seed(1))[:3].to(A.DEV)]
    else: seats = A.lo + (A.hi - A.lo) * torch.rand(3, 3, device=A.DEV, generator=g); seats[:, 2] = A.zc
    idx = torch.multinomial(torch.tensor([.6, .3, .1], device=A.DEV), n, replacement=True, generator=g)
    return seats[idx] + 0.03 * A.span * torch.randn(n, 3, device=A.DEV, generator=g), A.TGT + 0.05 * 2.5 * torch.randn(n, 3, device=A.DEV, generator=g)
with torch.no_grad():
    for kind in ("seats-at-cams", "seats-free"):
        g = torch.Generator(device=A.DEV).manual_seed(7); pos, tgt = audience(kind, N, g)
        ev = torch.randperm(N, device=A.DEV, generator=g)[:NE]
        pnow = pos[ev] + DRIFT * A.span * torch.randn(NE, 3, device=A.DEV, generator=g)
        vmv = A.look(pnow, tgt[ev] + DRIFT * 2.5 * torch.randn(NE, 3, device=A.DEV, generator=g))
        sets = {"pvr": pos[ev]}
        for K in KS_:
            sets[f"aud{K}"] = A.kmeans(pos, K); sets[f"ren{K}"] = kmedoids(pos, A.C_rig, K)
            sets[f"grid{K}"] = A.kmeans(A.uni(4096), K)
            idx = [int((A.C_rig - A.C_rig.mean(0)).norm(dim=-1).argmin())]
            for _ in range(K - 1): idx.append(int(torch.cdist(A.C_rig, A.C_rig[idx]).amin(1).argmax()))
            sets[f"rig{K}"] = A.C_rig[idx]
        out = {k: [] for k in sets}
        for t in frames:
            ref = A.render_views(t, vmv, A.K0, A.H, A.W)[..., :3].clamp(0, 1)
            for k, ca in sets.items():
                vma = A.look(pos[ev], tgt[ev]) if k == "pvr" else A.look(ca, A.TGT.expand(len(ca), 3)); img, ez, sig = A.anchors(t, vma)
                for i in range(NE):
                    j = i if k == "pvr" else int(torch.cdist(pos[ev[i]][None], ca).argmin())
                    o, _ = A.synth(img[j:j + 1], ez[j:j + 1], sig[j:j + 1], ca[j:j + 1], vma[j:j + 1], pnow[i], vmv[i]); out[k].append(A.psnr(o["none"], ref[i]))
        for k in sets:
            res[f"{kind}/{k}"] = dict(psnr=float(np.mean(out[k])), p10=float(np.percentile(out[k], 10)), raw=out[k])
            print(f"  {kind:14s} {k:7s} PSNR {np.mean(out[k]):.2f}  p10 {np.percentile(out[k], 10):.2f}", flush=True)
        for K in KS_:
            d = np.array(out[f"aud{K}"]) - np.array(out[f"ren{K}"])
            print(f"  {kind} K{K} aud - ren: {d.mean():+.3f} +- {1.96 * d.std(ddof=1) / np.sqrt(len(d)):.3f}", flush=True)
json.dump(res, open(f"{os.environ['OUT']}/ren_{A.TAG}.json", "w"))
