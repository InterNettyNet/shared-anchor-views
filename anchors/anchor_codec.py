"""Follow-up (2), with real coding (x265). Clustered audience, anchors placed from the viewers' reports (aud), 1 s segment.
  per-viewer   the server renders and encodes one 676x507 stream per viewer (cost N; unicast)
  anchors K    K shared anchors (+64 px margin): colour yuv420p; inverse depth in the luma of yuv420p10le (Main10, so phone
               hardware can decode it), crf - 6; depth spread sigma/z (sqrt, 8 bit luma), same crf. Receiver downloads its 2 nearest.
PSNR vs the uncoded per-viewer render, on every 3rd frame of the segment. Mbps per stream = bytes * 8 / 1 s.
  cd realvideo; MVDS=n3dv/<scene> OUT=<dir> python -I <this> <stream> [N=64]"""
import os, subprocess, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import anchor_eval as A
FF = os.environ.get("FFMPEG", "ffmpeg"); TMP = f"{os.environ['OUT']}/tmp"; os.makedirs(TMP, exist_ok=True)
L, T0, CRFS, KS_ = 30, 100, (22, 28, 34), (4, 8)

def x265(x, pix, crf, name):                                  # x: [L,h,w,3] uint8 (rgb24) or [L,h,w] luma (chroma neutral) -> (Mbps, decoded, same shape)
    f = f"{TMP}/{name}.mp4"; h0, w0 = x.shape[1:3]; x = np.pad(x, ((0, 0), (0, h0 % 2), (0, w0 % 2)) + ((0, 0),) * (x.ndim - 3), mode="edge")   # 4:2:0 needs even sizes
    h, w = x.shape[1:3]
    if pix == "rgb24": raw = x.tobytes(); out_pix = "yuv420p"
    else:
        c = np.full((L, h * w // 2), 512 if "10" in pix else 128, x.dtype); raw = np.concatenate([x.reshape(L, -1), c], 1).tobytes(); out_pix = pix
    subprocess.run([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-c:v", "libx265",
                    "-preset", "fast", "-crf", str(crf), "-pix_fmt", out_pix, "-x265-params", "log-level=error", f], input=raw, check=True)
    mb = os.path.getsize(f) * 8 / (L / 30) / 1e6
    dec = subprocess.run([FF, "-loglevel", "error", "-i", f, "-f", "rawvideo", "-pix_fmt", pix, "-"], capture_output=True, check=True).stdout
    if pix == "rgb24": return mb, np.frombuffer(dec, np.uint8).reshape(L, h, w, 3)[:, :h0, :w0]
    return mb, np.frombuffer(dec, x.dtype).reshape(L, h * w * 3 // 2)[:, :h * w].reshape(L, h, w)[:, :h0, :w0]
zn, zf = float(A.DS.bounds[:, 0].min()) * 0.5, float(A.DS.bounds[:, 1].max()) * 2
q_d = lambda z: ((1 / z.clamp(zn, zf) - 1 / zf) / (1 / zn - 1 / zf) * 1023).round()
dq_d = lambda q: 1 / (q / 1023 * (1 / zn - 1 / zf) + 1 / zf)
# check: depth quantisation round trip within half a step of inverse depth
_z = torch.linspace(zn, zf, 1000, device=A.DEV); assert ((1 / dq_d(q_d(_z)) - 1 / _z).abs() <= 0.5 / 1023 * (1 / zn - 1 / zf) + 1e-6).all()

NV = A.NV; res = {}
with torch.no_grad():
    pos, tgt = A.audience("clustered", NV); pnow = pos + 0.02 * A.span * torch.randn(NV, 3, device=A.DEV, generator=A.gen)
    vmv = A.look(pnow, tgt + 0.02 * 2.5 * torch.randn(NV, 3, device=A.DEV, generator=A.gen))
    ts = list(range(T0, T0 + L))
    evf = list(range(0, L, 3)); NPV = min(16, NV)                 # per-viewer coding measured on 16 viewers (RAM); synthesis on all N
    ref8 = np.zeros((L, NPV, A.H, A.W, 3), np.uint8); refe = np.zeros((len(evf), NV, A.H, A.W, 3), np.uint8)   # 8-bit references
    for j, t in enumerate(ts):
        r = (A.render_views(t, vmv, A.K0, A.H, A.W)[..., :3].clamp(0, 1) * 255).round().byte().cpu().numpy(); ref8[j] = r[:NPV]
        if j in evf: refe[evf.index(j)] = r
    G = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(A.DEV)
    RF = lambda e, i: G(refe[e, i]).float() / 255
    for crf in CRFS:                                           # per-viewer streams
        mbs, ps = [], []
        for i in range(NPV):
            mb, d = x265(ref8[:, i], "rgb24", crf, "pv"); mbs.append(mb)
            ps += [A.psnr(G(d[f]).float() / 255, RF(e, i)) for e, f in enumerate(evf)]
        res[f"pv/crf{crf}"] = dict(mbps_rx=float(np.mean(mbs)), egress=float(np.mean(mbs) * NV), renders=NV, psnr=float(np.mean(ps)), p10=float(np.percentile(ps, 10)))
        print(f"per-viewer crf{crf}: {np.mean(mbs):.3f} Mbps/viewer, egress for N={NV}: {np.mean(mbs) * NV:.1f}, PSNR {np.mean(ps):.2f}", flush=True)
    # per-viewer + reprojection (fair, practical): the server renders at the pose the viewer REPORTED (with depth, + margin);
    # the receiver warps that single view to where the head is now (same warp as the anchors, 1 view)
    vmr = A.look(pos[:NPV], tgt[:NPV]); col_, dep_ = np.zeros((L, NPV, A.HA, A.WA, 3), np.uint8), np.zeros((L, NPV, A.HA, A.WA), np.uint16)
    for j, t in enumerate(ts):
        img, ez, _ = A.anchors(t, vmr); col_[j] = (img * 255).round().byte().cpu().numpy(); dep_[j] = q_d(ez).cpu().numpy()
    for crf in ("raw",) + CRFS:
        ps, mbs = [], []
        for i in range(NPV):
            if crf == "raw": dc, dd, mb = col_[:, i], dep_[:, i], 0.0
            else:
                m1, dc = x265(col_[:, i], "rgb24", crf, "rc"); m2, dd = x265(dep_[:, i], "yuv420p10le", max(crf - 6, 0), "rd"); mb = m1 + m2
            mbs.append(mb)
            for e, f in enumerate(evf):
                z = dq_d(G(dd[f]).float()); o, _ = A.synth((G(dc[f]).float() / 255)[None], z[None], torch.zeros_like(z)[None], pos[i:i + 1], vmr[i:i + 1], pnow[i], vmv[i])
                ps.append(A.psnr(o["none"], RF(e, i)))
        res[f"pvr/crf{crf}"] = dict(mbps_rx=float(np.mean(mbs)), egress=float(np.mean(mbs) * NV), renders=NV, psnr=float(np.mean(ps)), p10=float(np.percentile(ps, 10)))
        print(f"per-viewer+reproj crf{crf}: {np.mean(mbs):.3f} Mbps/viewer, egress for N={NV}: {np.mean(mbs) * NV:.1f}, PSNR {np.mean(ps):.2f}", flush=True)
    if os.environ.get("MODE") == "pvr": KS_ = ()
    for K in KS_:
        ca = A.kmeans(pos, K); vma = A.look(ca, A.TGT.expand(K, 3))
        HA, WA = A.HA, A.WA; c8 = np.zeros((L, K, HA, WA, 3), np.uint8); dq = np.zeros((L, K, HA, WA), np.uint16); sq = np.zeros((L, K, HA, WA), np.uint8)
        unc = []
        for j, t in enumerate(ts):
            img, ez, sig = A.anchors(t, vma); c8[j] = (img * 255).round().byte().cpu().numpy(); dq[j] = q_d(ez).cpu().numpy()
            sq[j] = ((sig / ez.clamp_min(1e-3)).clamp(0, 0.25).sqrt() / 0.5 * 255).round().byte().cpu().numpy()
            if j in evf: unc.append((ez.cpu(), sig.cpu()))
        near = [(ca - pnow[i]).norm(dim=-1).topk(2, largest=False).indices.tolist() for i in range(NV)]
        def evaluate(frame):                                      # frame(e) -> (img, ez, sig) on the GPU; receiver synthesis -> {blend: [psnr]}
            out = {b: [] for b in A.BL}
            for e in range(len(evf)):
                im, z, s_ = frame(e)
                for i in range(NV):
                    o, _ = A.synth(im, z, s_, ca, vma, pnow[i], vmv[i])
                    for b in A.BL: out[b].append(A.psnr(o[b], RF(e, i)))
            return out
        unc = evaluate(lambda e: (G(c8[evf[e]]).float() / 255, unc[e][0].to(A.DEV), unc[e][1].to(A.DEV)))
        res[f"K{K}/uncoded"] = {b: float(np.mean(v)) for b, v in unc.items()}
        print(f"K{K} uncoded (8-bit colour, float depth): " + "  ".join(f"{b} {np.mean(v):.2f}" for b, v in unc.items()), flush=True)
        for crf in CRFS:
            rc, rd, rs, di, dz, ds = [], [], [], [], [], []
            for k in range(K):
                m1, d1 = x265(c8[:, k], "rgb24", crf, f"c{k}"); m2, d2 = x265(dq[:, k], "yuv420p10le", max(crf - 6, 0), f"d{k}")
                m3, d3 = x265(sq[:, k], "yuv420p", crf, f"s{k}"); rc.append(m1); rd.append(m2); rs.append(m3)
                di.append(d1[evf]); dz.append(d2[evf]); ds.append(d3[evf])
            di, dz, ds = np.stack(di, 1), np.stack(dz, 1), np.stack(ds, 1)
            def dec(e):
                z = dq_d(G(dz[e]).float()); return G(di[e]).float() / 255, z, (G(ds[e]).float() / 255 * 0.5) ** 2 * z
            out = evaluate(dec); rate = np.array(rc) + np.array(rd); rate_s = rate + np.array(rs)
            rx = float(np.mean([rate_s[n].sum() for n in near])); rx0 = float(np.mean([rate[n].sum() for n in near]))
            res[f"K{K}/crf{crf}"] = dict(mbps_rx=rx, mbps_rx_nosig=rx0, egress=float(rate_s.sum()), renders=K, colour=float(np.mean(rc)), depth=float(np.mean(rd)),
                                         sigma=float(np.mean(rs)), **{b: float(np.mean(v)) for b, v in out.items()}, p10_tx=float(np.percentile(out["tx"], 10)))
            d = np.array(out["tx"]) - np.array(out["none"])
            print(f"K{K} crf{crf}: rx {rx:.3f} Mbps (no sigma {rx0:.3f}; per anchor colour {np.mean(rc):.3f} depth {np.mean(rd):.3f} sigma {np.mean(rs):.3f}),"
                  f" egress {rate_s.sum():.1f}; PSNR none {np.mean(out['none']):.2f} tx {np.mean(out['tx']):.2f} (tx-none {d.mean():+.3f}+-{1.96 * d.std(ddof=1) / np.sqrt(len(d)):.3f})", flush=True)
json.dump(res, open(f"{os.environ['OUT']}/codec_{A.TAG}_N{NV}{os.environ.get('MODE', '')}.json", "w"), indent=1)
