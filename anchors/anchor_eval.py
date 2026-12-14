"""Follow-up (2): many viewers. The sender renders K shared ANCHOR views (colour + depth + depth spread) instead of one view per
viewer; each receiver warps its 2 nearest anchors to its own pose and blends them. Sender cost is K renders per frame, not N.
Reference per viewer = the GS rendered at that viewer's own pose (= per-viewer server rendering, cost N).
  audiences  uniform: positions uniform over the rig's box;  clustered: 3 seats (weights .6/.3/.1) + head jitter
  placement  grid: k-means of uniform samples of the rig box;  rig: farthest-point subset of the capture cameras' positions (MIV-like);
             aud: k-means of the positions the viewers reported. Viewers are then evaluated after a further head move (2 % of the rig span)
  blending   none: depth-consistent pixels, weighted by 1/baseline;  rx: x receiver heuristic (local depth range of the anchor's
             depth map);  tx: x sender-computed per-pixel depth spread sqrt(E[z^2]-E[z]^2) of the Gaussians.  Both: w = 1/(1+(shift/2px)^4),
             shift = f * baseline * sigma / z^2.  Holes left by both anchors: push-pull fill.
Anchors are rendered with the viewers' intrinsics plus a 64 px margin on every side (same for grid and aud).
  cd realvideo; MVDS=n3dv/<scene> OUT=<dir> python -I <this> <stream> [N viewers=64] [frames=8]"""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.getcwd()); import mvdata
from gsplat import rasterization
DEV = "cuda"; NAME = sys.argv[1]; NV = int(sys.argv[2]) if len(sys.argv) > 2 else 64; NF = int(sys.argv[3]) if len(sys.argv) > 3 else 8
DS = mvdata.open_ds(os.environ["MVDS"]); TAG = DS.name.split("/")[-1].split("@")[0]; H, W, T = DS.H, DS.W, DS.T
S = torch.load(f"{mvdata.RUNS}/{NAME}.pt", weights_only=True, mmap=True); keep = DS.keep(S["means"])
P, Q = S["means"][:, keep], S["quats"][:, keep]; sc, op, rgb = S["scales"][keep].to(DEV), S["opac"][keep].to(DEV), S["rgb"]
rgb = rgb[:, keep] if rgb.dim() == 3 else rgb[keep]
G = lambda x: x.to(DEV).float(); col = (lambda t: G(rgb[t])) if rgb.dim() == 3 else (lambda t: G(rgb))
K0 = DS.KS[0].clone(); FX = float(K0[0, 0]); MG = int(os.environ.get("MG", 64)); KA = K0.clone(); KA[0, 2] += MG; KA[1, 2] += MG; HA, WA = H + 2 * MG, W + 2 * MG
FISH = float(os.environ.get("FISH", 0))          # > 0: anchors are equidistant fisheye views, FISH deg wide, FISHV deg tall, centre resolution FX
if FISH:
    import math; FF_ = FX * float(os.environ.get("FISHS", 1))   # centre resolution of the fisheye, x the viewer's
    WA = 2 * round(FF_ * math.radians(FISH / 2)); HA = 2 * round(FF_ * math.radians(float(os.environ.get("FISHV", 120)) / 2))
    KA = K0.clone(); KA[0, 0] = KA[1, 1] = FF_; KA[0, 2], KA[1, 2] = WA / 2, HA / 2
TAU = 2.0

# ---------- cameras: look at the scene centre from a position; OpenCV axes (x right, y down, z forward)
C_rig = DS.c2w[DS.TR, :3, 3]; DOWN = F.normalize(DS.c2w[DS.TR, :3, 1].mean(0), dim=0)
TGT = C_rig.mean(0) + 2.5 * F.normalize(DS.c2w[DS.TR, :3, 2].mean(0), dim=0)
def look(pos, tgt):                                            # -> world-to-camera [n,4,4]
    f = F.normalize(tgt - pos, dim=-1); r = F.normalize(torch.cross(DOWN.expand_as(f), f, dim=-1), dim=-1); d = torch.cross(f, r, dim=-1)
    c2w = torch.eye(4, device=DEV).repeat(len(pos), 1, 1); c2w[:, :3, 0], c2w[:, :3, 1], c2w[:, :3, 2], c2w[:, :3, 3] = r, d, f, pos
    return torch.linalg.inv(c2w)
lo, hi = C_rig.min(0).values, C_rig.max(0).values; zc = C_rig[:, 2].mean(); span = float((hi - lo)[:2].norm())
gen = torch.Generator(device=DEV).manual_seed(0)
def rnd(*s): return torch.rand(*s, device=DEV, generator=gen)
def uni(n):
    p = lo + (hi - lo) * rnd(n, 3); p[:, 2] = zc; return p
def audience(kind, n):
    if kind == "uniform": pos = uni(n)
    else:                                                      # 3 seats at random training-camera positions, head jitter 3 % of the rig span
        seats = C_rig[torch.randperm(len(C_rig), generator=torch.Generator().manual_seed(1))[:3].to(DEV)]
        idx = torch.multinomial(torch.tensor([.6, .3, .1], device=DEV), n, replacement=True, generator=gen)
        pos = seats[idx] + 0.03 * span * torch.randn(n, 3, device=DEV, generator=gen)
    tgt = TGT + 0.05 * 2.5 * torch.randn(n, 3, device=DEV, generator=gen)   # gaze jitter about 3 degrees
    return pos, tgt
def kmeans(x, k, it=50):
    c = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(2))[:k].to(DEV)].clone()
    for _ in range(it):
        a = torch.cdist(x, c).argmin(1)
        for j in range(k):
            if (a == j).any(): c[j] = x[a == j].mean(0)
    return c

# ---------- sender: anchors with colour, E[z], depth spread
def render_views(t, vm, Kmat, h, w, extra=False, cam="pinhole"):
    p, q, c = G(P[t]), F.normalize(G(Q[t]), dim=-1), col(t); out = []
    for i in range(0, len(vm), 8):
        v = vm[i:i + 8]
        if extra:
            z = (p @ v[:, 2, :3].T + v[:, 2, 3])                 # [N, nv]
            cc = torch.cat([c[None].expand(len(v), -1, -1), z.T[..., None], z.T[..., None] ** 2], -1)
        else: cc = c
        o, a, _ = rasterization(p, q, sc, op, cc, v, Kmat.expand(len(v), 3, 3), w, h, sh_degree=None, packed=False, camera_model=cam)
        out.append(torch.cat([o, a], -1))
    return torch.cat(out)
BGZ = float(os.environ.get("BGZ", 0)) or (float(DS.bounds[:, 1].max()) * 2 if FISH else 0)
def anchors(t, vm):
    o = render_views(t, vm, KA, HA, WA, extra=True, cam="fisheye" if FISH else "pinhole"); a = o[..., 5].clamp_min(1e-4)
    ez, ez2 = o[..., 3] / a, o[..., 4] / a
    if BGZ: ez = torch.where(o[..., 5] < 0.5, ez.new_tensor(BGZ), ez)   # empty sky: a constant far depth, not E[z] of a near-transparent pixel (noise that costs bits)
    return o[..., :3].clamp(0, 1), ez, (ez2 - ez ** 2).clamp_min(0).sqrt()

# ---------- receiver: warp one anchor to one viewer
ys, xs = torch.meshgrid(torch.arange(H, device=DEV) + .5, torch.arange(W, device=DEV) + .5, indexing="ij")
ya, xa = torch.meshgrid(torch.arange(HA, device=DEV) + .5, torch.arange(WA, device=DEV) + .5, indexing="ij")
def unproj(z, x, y, K, vm):
    pc = torch.stack([(x - K[0, 2]) / K[0, 0] * z, (y - K[1, 2]) / K[1, 1] * z, z], -1)
    c2w = torch.linalg.inv(vm); return pc @ c2w[:3, :3].T + c2w[:3, 3]
def proj(X, K, vm):
    Xc = X @ vm[:3, :3].T + vm[:3, 3]; z = Xc[..., 2].clamp_min(1e-3)
    return Xc[..., 0] / z * K[0, 0] + K[0, 2], Xc[..., 1] / z * K[1, 1] + K[1, 2], Xc[..., 2]
def unproj_a(z, x, y, K, vm):                                   # anchor pixels -> world (z = camera z)
    if not FISH: return unproj(z, x, y, K, vm)
    dx, dy = (x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1]; th = (dx * dx + dy * dy).sqrt().clamp_min(1e-8)
    s = th.tan() / th; pc = torch.stack([dx * s * z, dy * s * z, z], -1)      # equidistant: r = f theta; x/z = tan(theta) dx/theta
    c2w = torch.linalg.inv(vm); return pc @ c2w[:3, :3].T + c2w[:3, 3]
def proj_a(X, K, vm):
    if not FISH: return proj(X, K, vm)
    Xc = X @ vm[:3, :3].T + vm[:3, 3]; rho = Xc[..., :2].norm(dim=-1).clamp_min(1e-8); th = torch.atan2(rho, Xc[..., 2])
    return Xc[..., 0] / rho * th * K[0, 0] + K[0, 2], Xc[..., 1] / rho * th * K[1, 1] + K[1, 2], Xc[..., 2]
CR = int(os.environ.get("CRACK", 3)); SS = 2 if FISH else 1   # a fisheye pixel covers up to ~2.3 viewer pixels at the diagonal: splat its depth at 2x density
ya2, xa2 = torch.meshgrid((torch.arange(HA * SS, device=DEV) + .5) / SS, (torch.arange(WA * SS, device=DEV) + .5) / SS, indexing="ij")
EDGE_TOL = float(os.environ.get("EDGE_TOL", 0))   # > 0: also accept depths within the anchor's local depth spread (resampling at edges)
def warp(img, ez, sig, vma, vmt):
    ezs = F.interpolate(ez[None, None], scale_factor=SS, mode="bilinear", align_corners=False)[0, 0] if SS > 1 else ez
    u, v, z = proj(unproj_a(ezs, xa2, ya2, KA, vma), K0, vmt)        # 1) forward-splat the anchor's depth into the viewer (z-buffer)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0.05)
    D = torch.full((H * W,), float("inf"), device=DEV)
    D.scatter_reduce_(0, (v[ok].long() * W + u[ok].long()), z[ok], "amin"); D = D.view(H, W)
    fill = -F.max_pool2d(-D.nan_to_num(posinf=1e9)[None, None], CR, 1, CR // 2)[0, 0]; D = torch.where(D.isinf(), fill, D)   # close 1-px cracks
    ua, va, za = proj_a(unproj(D, xs, ys, K0, vmt), KA, vma)       # 2) back-project with that depth, sample the anchor
    g = torch.stack([ua / WA * 2 - 1, va / HA * 2 - 1], -1)[None]
    c = F.grid_sample(img.permute(2, 0, 1)[None], g, align_corners=False)[0].permute(1, 2, 0)
    zs = F.grid_sample(ez[None, None], g, mode="nearest", align_corners=False)[0, 0]
    ss = F.grid_sample(sig[None, None], g, mode="nearest", align_corners=False)[0, 0]
    rng = (F.max_pool2d(ez[None, None], 3, 1, 1) + F.max_pool2d(-ez[None, None], 3, 1, 1))[0, 0] / 2   # receiver heuristic
    rs = F.grid_sample(rng[None, None], g, mode="nearest", align_corners=False)[0, 0]
    valid = (D < 1e8) & (ua >= 0) & (ua < WA) & (va >= 0) & (va < HA) & ((zs - za).abs() < 0.01 * za + 0.01 + EDGE_TOL * rs)
    return c, valid.float(), ss, rs, D
def pushpull(c, w):                                          # fill w == 0 pixels from coarser levels
    cs, ws = [c * w[..., None]], [w]
    while min(ws[-1].shape) > 1:
        cs.append(F.avg_pool2d(cs[-1].permute(2, 0, 1)[None], 2, ceil_mode=True)[0].permute(1, 2, 0)); ws.append(F.avg_pool2d(ws[-1][None, None], 2, ceil_mode=True)[0, 0])
    val = cs[-1] / ws[-1].clamp_min(1e-8)[..., None]
    for l in range(len(cs) - 2, -1, -1):
        up = F.interpolate(val.permute(2, 0, 1)[None], size=ws[l].shape, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        val = torch.where(ws[l][..., None] > 1e-6, cs[l] / ws[l].clamp_min(1e-8)[..., None], up)
    return val
def psnr(x, y): return 10 * torch.log10(1 / ((x - y) ** 2).mean()).item()
# check: warping an anchor to its own pose returns it (interior)
_vm = look(TGT.new_tensor([[0., 0., float(zc)]]), TGT[None])[0]
_o = render_views(T // 2, _vm[None], KA, HA, WA, extra=True)[0]; _a = _o[..., 5].clamp_min(1e-4)
_c, _v, *_ = warp(_o[..., :3].clamp(0, 1), _o[..., 3] / _a, torch.zeros(HA, WA, device=DEV), _vm, _vm)
if FISH:   # fisheye: warping to its own pose must reproduce a pinhole render of that pose (resampling only)
    _img, _ez, _sg = anchors(T // 2, _vm[None]); _c, _v, *_ = warp(_img[0], _ez[0], _sg[0], _vm, _vm)
    _r = render_views(T // 2, _vm[None], K0, H, W)[0, ..., :3].clamp(0, 1); FISH_SELF = psnr(_c[_v > 0], _r[_v > 0]); print(f"fisheye self-check: valid {float(_v.mean()) * 100:.1f} %, PSNR {FISH_SELF:.2f}", flush=True)
    if os.environ.get("FISHDIAG"):
        D_ = warp(_img[0], _ez[0], _sg[0], _vm, _vm)[4]; ua_, va_, za_ = proj_a(unproj(D_, xs, ys, K0, _vm), KA, _vm)
        g_ = torch.stack([ua_ / WA * 2 - 1, va_ / HA * 2 - 1], -1)[None]; zs_ = F.grid_sample(_ez[0][None, None], g_, mode="nearest", align_corners=False)[0, 0]
        bad = _v == 0; rr = ((xs - W / 2) ** 2 + (ys - H / 2) ** 2).sqrt()
        for lo_, hi_ in ((0, 100), (100, 200), (200, 300), (300, 500)): m_ = (rr >= lo_) & (rr < hi_); print(f"  radius {lo_}-{hi_}px: invalid {float(bad[m_].float().mean()) * 100:.1f} %")
        print("  D inf:", float((D_ > 1e8).float().mean()), " rel depth err (invalid):", float(((zs_ - za_).abs() / za_)[bad & (D_ < 1e8)].median()), " valid:", float(((zs_ - za_).abs() / za_)[~bad].median()))
        print("  D at invalid median", float(D_[bad].median()), " zs median", float(zs_[bad].median()), " ez range", float(_ez.min()), float(_ez.max()))
    assert _v.mean() > 0.97 and FISH_SELF > 30, (float(_v.mean()), FISH_SELF)
else: assert _v.mean() > 0.97 and psnr(_c[_v > 0], _o[MG:-MG, MG:-MG, :3].clamp(0, 1)[_v > 0]) > 40, (_v.mean(), psnr(_c[_v > 0], _o[MG:-MG, MG:-MG, :3].clamp(0, 1)[_v > 0]))

KSET = [k for k in (2, 4, 8, 16) if k <= NV]; frames = np.linspace(20, T - 21, NF).round().astype(int).tolist(); res = {}
PLS = ("grid", "rig", "aud"); BL = ("none", "rx", "tx")
def fps(x, k):                                                 # farthest-point sampling, from the point nearest the centre
    idx = [int((x - x.mean(0)).norm(dim=-1).argmin())]
    for _ in range(k - 1): idx.append(int(torch.cdist(x, x[idx]).amin(1).argmax()))
    return x[idx]
def synth(img, ez, sig, ca, vma, p_i, vm_i):                   # receiver: 2 nearest anchors -> {blend: image}, hole fraction
    near = (ca - p_i).norm(dim=-1).topk(min(2, len(ca)), largest=False).indices
    ws = {b: [] for b in BL}; cs = []
    for a in near.tolist():
        c, val, ss, rs, D = warp(img[a], ez[a], sig[a], vma[a], vm_i); cs.append(c)
        base = (p_i - ca[a]).norm().item(); wd = val / (base + 1e-3); z2 = D.clamp_min(0.1) ** 2
        ws["none"].append(wd); ws["rx"].append(wd / (1 + (FX * base * rs / z2 / TAU) ** 4)); ws["tx"].append(wd / (1 + (FX * base * ss / z2 / TAU) ** 4))
    cov = (sum(ws["none"]) > 0).float(); out = {}
    for b in BL:   # pixels no anchor covers: the same push-pull fill for every blend (blends only re-weight where an anchor is valid)
        wsum = sum(ws[b]); o = sum(w_[..., None] * c_ for w_, c_ in zip(ws[b], cs)) / wsum.clamp_min(1e-8)[..., None]; out[b] = pushpull(o, cov)
    return out, float(1 - cov.mean())
if __name__ == "__main__":
    vm00 = DS.VM[DS.TE[0]]; p00 = DS.c2w[DS.TE[0], :3, 3]; GT = DS.gt(slice(None))
    with torch.no_grad():
        for kind in ("uniform", "clustered"):
            pos, tgt = audience(kind, NV)                           # positions the viewers REPORTED (anchors are placed from these)
            pnow = pos + 0.02 * span * torch.randn(NV, 3, device=DEV, generator=gen)   # where they are when the frame is shown (head moved)
            vmv = look(pnow, tgt + 0.02 * 2.5 * torch.randn(NV, 3, device=DEV, generator=gen))
            AN = {}                                                  # anchor sets, fixed over the frames
            for k in KSET:
                for pl in PLS:
                    ca = {"grid": lambda: kmeans(uni(4096), k), "rig": lambda: fps(C_rig, k), "aud": lambda: kmeans(pos, k)}[pl]()
                    AN[k, pl] = (ca, look(ca, TGT.expand(k, 3)))
                    res[f"{kind}/K{k}/{pl}"] = {b: [] for b in BL + ("hole", "cam00_" + "tx")}
            res.setdefault("cam00_full", [])
            for t in frames:
                ref = render_views(t, vmv, K0, H, W)[..., :3].clamp(0, 1); g00 = GT[0, t].float() / 255
                if kind == "uniform": res["cam00_full"].append(psnr(render_views(t, vm00[None], K0, H, W)[0, ..., :3].clamp(0, 1), g00))
                for k in KSET:
                    for pl in PLS:
                        ca, vma = AN[k, pl]; img, ez, sig = anchors(t, vma); r = res[f"{kind}/K{k}/{pl}"]
                        for i in range(NV):
                            out, hole = synth(img, ez, sig, ca, vma, pnow[i], vmv[i]); r["hole"].append(hole)
                            for b in BL: r[b].append(psnr(out[b], ref[i]))
                        out, _ = synth(img, ez, sig, ca, vma, p00, vm00); r["cam00_tx"].append(psnr(out["tx"], g00))   # held-out real camera, not in the audience
                print(f"{kind} t={t} done", flush=True)
    print(f"{TAG}: N={NV} viewers, frames {frames}; PSNR vs per-viewer render (mean / worst-10% viewer-frames); holes %; cam00 = vs real held-out video")
    print(f"  cam00 per-viewer GS render vs real: {np.mean(res['cam00_full']):.2f}")
    summ = {"cam00_full": float(np.mean(res["cam00_full"]))}
    ci = lambda d: 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    for key, r in res.items():
        if key == "cam00_full": continue
        s = {b: (float(np.mean(r[b])), float(np.percentile(r[b], 10))) for b in BL}; s["hole"] = float(np.mean(r["hole"])) * 100; s["cam00_tx"] = float(np.mean(r["cam00_tx"]))
        d = np.array(r["tx"]) - np.array(r["none"]); e = np.array(r["tx"]) - np.array(r["rx"]); s["tx-none"] = (float(d.mean()), float(ci(d))); s["tx-rx"] = (float(e.mean()), float(ci(e)))
        summ[key] = s
        print(f"  {key:20s} none {s['none'][0]:6.2f}/{s['none'][1]:6.2f}  rx {s['rx'][0]:6.2f}  tx {s['tx'][0]:6.2f}/{s['tx'][1]:6.2f}"
              f"  hole {s['hole']:5.2f}%  tx-none {d.mean():+.3f}+-{ci(d):.3f}  tx-rx {e.mean():+.3f}+-{ci(e):.3f}  cam00 {s['cam00_tx']:.2f}")
    for kind in ("uniform", "clustered"):
        for k in KSET:
            for o in ("grid", "rig"):
                d = np.array(res[f"{kind}/K{k}/aud"]["tx"]) - np.array(res[f"{kind}/K{k}/{o}"]["tx"])
                print(f"  {kind} K{k} aud-{o} (tx): {d.mean():+.3f}+-{ci(d):.3f}")
    json.dump(dict(scene=TAG, N=NV, frames=frames, summary=summ, raw=res), open(f"{os.environ['OUT']}/anchors_{TAG}_N{NV}.json", "w"))
