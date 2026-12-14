"""Iteration 2, real coding (x265 fast). Clustered audience, N viewers, 1 s segment (frames 100..129), PSNR (on the first 16 viewers) vs the uncoded render at the
viewer's CURRENT pose on every 3rd frame. Viewers report a pose; by the time a frame is shown the head has moved by `drift`
(fraction of the rig span; a proxy for latency x head speed), swept over DRIFTS.
  pv    per-viewer render at the CURRENT pose, no latency (unrealisable upper bound)
  pvr   per-viewer render at the REPORTED pose (+64 px margin, colour + 10-bit inverse depth), warped by the receiver to its current
        pose: what per-viewer streaming must do in practice (cost N renders + N encodes, unicast)
  aK    K shared anchors placed by k-means of the reported positions; receiver downloads its 2 nearest, warps, blends (no sigma map:
        iteration 1 showed it costs more bits than colour for +0.05 dB)
Depth crf = colour crf - 6. Mbps = bytes * 8 / 1 s.
  cd realvideo; MVDS=n3dv/<scene> OUT=<dir> python -I <this> <stream> [N=64]"""
import os, subprocess, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import anchor_eval as A
FF = os.environ.get("FFMPEG", "ffmpeg"); TMP = f"{os.environ['OUT']}/tmp_{A.TAG}"; os.makedirs(TMP, exist_ok=True)
L, T0, CRFS, DRIFTS = 30, 100, (22, 28, 34), (0.01, 0.02, 0.04, 0.08)
KS_ = tuple(int(k) for k in os.environ.get("KS", "4,8,16").split(",")); NVIEW = int(os.environ.get("NVIEW", 2))   # anchors a receiver downloads
SKIP_PV = os.environ.get("SKIP_PV") == "1"   # reuse pv/pvr numbers from the default run

def x265(x, pix, crf, name):                                  # x: [L,h,w,3] uint8 (rgb24) or [L,h,w] luma (chroma neutral) -> (Mbps, decoded)
    f = f"{TMP}/{name}.mp4"; h0, w0 = x.shape[1:3]; x = np.pad(x, ((0, 0), (0, h0 % 2), (0, w0 % 2)) + ((0, 0),) * (x.ndim - 3), mode="edge")
    h, w = x.shape[1:3]
    if pix == "rgb24": raw = x.tobytes(); out_pix = "yuv420p"
    else: raw = np.concatenate([x.reshape(L, -1), np.full((L, h * w // 2), 512 if "10" in pix else 128, x.dtype)], 1).tobytes(); out_pix = pix
    subprocess.run([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-c:v", "libx265",
                    "-preset", "fast", "-crf", str(crf), "-pix_fmt", out_pix, "-x265-params", "log-level=error", f], input=raw, check=True)
    mb = os.path.getsize(f) * 8 / (L / 30) / 1e6
    dec = subprocess.run([FF, "-loglevel", "error", "-i", f, "-f", "rawvideo", "-pix_fmt", pix, "-"], capture_output=True, check=True).stdout
    if pix == "rgb24": return mb, np.frombuffer(dec, np.uint8).reshape(L, h, w, 3)[:, :h0, :w0]
    return mb, np.frombuffer(dec, x.dtype).reshape(L, h * w * 3 // 2)[:, :h * w].reshape(L, h, w)[:, :h0, :w0]
zn, zf = float(A.DS.bounds[:, 0].min()) * 0.5, float(A.DS.bounds[:, 1].max()) * 2
DB = int(os.environ.get("DEPTHBITS", 10)); QM = 2 ** DB - 1; DPIX = "yuv420p10le" if DB == 10 else "yuv420p"   # 8 bit: what a browser <video> -> WebGL path gives
q_d = lambda z: ((1 / z.clamp(zn, zf) - 1 / zf) / (1 / zn - 1 / zf) * QM).round()
dq_d = lambda q: 1 / (q / QM * (1 / zn - 1 / zf) + 1 / zf)
_z = torch.linspace(zn, zf, 1000, device=A.DEV); assert ((1 / dq_d(q_d(_z)) - 1 / _z).abs() <= 0.5 / QM * (1 / zn - 1 / zf) + 1e-6).all()
G = lambda x: torch.from_numpy(np.array(x)).to(A.DEV)

NV = A.NV; NPV = min(16, NV); ts = list(range(T0, T0 + L)); evf = list(range(0, L, 3)); res = {}
with torch.no_grad():
    pos, tgt = A.audience("clustered", NV); dirn = torch.randn(NV, 3, device=A.DEV, generator=A.gen); dirt = torch.randn(NV, 3, device=A.DEV, generator=A.gen)
    VMV = {d: A.look(pos + d * A.span * dirn, tgt + d * 2.5 * dirt) for d in DRIFTS}   # current poses (same directions, scaled)
    PNOW = {d: pos + d * A.span * dirn for d in DRIFTS}
    REF = {}                                                   # 8-bit references at the current poses, eval frames only
    for d in DRIFTS:
        REF[d] = np.stack([(A.render_views(ts[f], VMV[d], A.K0, A.H, A.W)[..., :3].clamp(0, 1) * 255).round().byte().cpu().numpy() for f in evf])
    RF = lambda d, e, i: G(REF[d][e, i]).float() / 255
    def run(name, rate_rx, egress, renders, frame, sel):        # frame(e) -> (img, ez) [n,HA,WA(,3)] on GPU; sel(i) -> (centres, vms) of the views viewer i uses
        for d in DRIFTS:
            ps = []
            for e in range(len(evf)):
                im, ez = frame(e)
                for i in range(NPV):                    # every method is scored on the same NPV viewers (anchors are placed from all NV)
                    idx, ca, vma = sel(i); o, _ = A.synth(im[idx], ez[idx], torch.zeros_like(ez[idx]), ca, vma, PNOW[d][i], VMV[d][i])
                    ps.append(A.psnr(o["none"], RF(d, e, i)))
            res[f"{name}/d{d}"] = dict(mbps_rx=rate_rx, egress_per_viewer=egress, renders=renders, psnr=float(np.mean(ps)), p10=float(np.percentile(ps, 10)))
            print(f"  {name:12s} drift {d:.2f}: rx {rate_rx:.3f} Mbps  sender egress {egress} renders {renders}  PSNR {np.mean(ps):.2f} (p10 {np.percentile(ps, 10):.2f})", flush=True)
    # pv: exact current pose, no latency (upper bound), coded
    for d in (DRIFTS[1:2] if not SKIP_PV else ()):
        for crf in CRFS:
            mbs, ps = [], []
            for i in range(NPV):
                fr = np.stack([(A.render_views(t, VMV[d][i:i + 1], A.K0, A.H, A.W)[0, ..., :3].clamp(0, 1) * 255).round().byte().cpu().numpy() for t in ts])
                mb, dd = x265(fr, "rgb24", crf, "pv"); mbs.append(mb); ps += [A.psnr(G(dd[f]).float() / 255, RF(d, e, i)) for e, f in enumerate(evf)]
            res[f"pv/crf{crf}"] = dict(mbps_rx=float(np.mean(mbs)), psnr=float(np.mean(ps)))
            print(f"  pv crf{crf} (drift-free): rx {np.mean(mbs):.3f} Mbps  PSNR {np.mean(ps):.2f}", flush=True)
    def views(vm):                                              # render colour + E[z] for views vm over the segment -> uint8 colour, uint16 depth code
        c = np.zeros((L, len(vm), A.HA, A.WA, 3), np.uint8); q = np.zeros((L, len(vm), A.HA, A.WA), np.uint16 if DB == 10 else np.uint8); zf_ = []
        for j, t in enumerate(ts):
            img, ez, _ = A.anchors(t, vm); c[j] = (img * 255).round().byte().cpu().numpy(); q[j] = q_d(ez).cpu().numpy()
            if j in evf: zf_.append(ez.cpu())
        return c, q, zf_
    def coded(c, q, crf, tag):                                  # encode every view -> rates, decoded eval frames
        rc, rd, dc, dz = [], [], [], []
        for k in range(c.shape[1]):
            m1, d1 = x265(c[:, k], "rgb24", crf, f"{tag}c{k}"); m2, d2 = x265(q[:, k], DPIX, max(crf - 6, 0), f"{tag}d{k}")
            rc.append(m1); rd.append(m2); dc.append(d1[evf]); dz.append(d2[evf])
        return np.array(rc), np.array(rd), np.stack(dc, 1), np.stack(dz, 1)
    # pvr: per viewer, rendered at the reported pose, receiver warps its own single view
    vmr = A.look(pos[:NPV], tgt[:NPV]); selr = lambda i: ([i], pos[i:i + 1], vmr[i:i + 1])
    if not SKIP_PV:
      c, q, zf_ = views(vmr)
      run("pvr/raw", 0.0, 0.0, NV, lambda e: (G(c[evf[e]]).float() / 255, zf_[e].to(A.DEV)), selr)
      for crf in CRFS:
        rc, rd, dc, dz = coded(c, q, crf, "r"); r = float((rc + rd).mean())
        run(f"pvr/crf{crf}", r, r, NV, lambda e: (G(dc[e]).float() / 255, dq_d(G(dz[e]).float())), selr)
      del c, q
    for K in KS_:
        ca = A.kmeans(pos, K); vma = A.look(ca, A.TGT.expand(K, 3)); c, q, zf_ = views(vma)
        near = [(ca - pos[i]).norm(dim=-1).topk(NVIEW, largest=False).indices.tolist() for i in range(NV)]   # chosen from the reported pose
        sela = lambda i: (near[i], ca[near[i]], vma[near[i]])
        run(f"a{K}/raw", 0.0, 0.0, K, lambda e: (G(c[evf[e]]).float() / 255, zf_[e].to(A.DEV)), sela)
        for crf in CRFS:
            rc, rd, dc, dz = coded(c, q, crf, "a"); per = rc + rd; rx = float(np.mean([per[n].sum() for n in near]))
            run(f"a{K}/crf{crf}", rx, f"{per.sum():.2f} total", K, lambda e: (G(dc[e]).float() / 255, dq_d(G(dz[e]).float())), sela)
        del c, q
json.dump(res, open(f"{os.environ['OUT']}/codec2_{A.TAG}_N{NV}{os.environ.get('SUF', '')}.json", "w"), indent=1)
