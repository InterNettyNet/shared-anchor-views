"""Real head motion. Every EyeNavGS trace (264 = 22 users x 12 scenes, traces.py) becomes one viewer of this scene:
it starts at one of 3 seats (uniform in the rig box, weights .6/.3/.1) facing the scene, and then moves and turns its head exactly as
recorded (metres -> scene units by assuming the capture rig is RIG_M metres wide; positions kept within the rig box widened by
CLIP of the span, the fraction clipped is reported). At clock time tc a viewer is shown a frame; it reported its pose at tc - RTT.
  pvr       own view rendered at the reported pose, warped to the pose at tc
  kmeansK   K anchors from k-means of the positions reported at tc - RTT - STALE (the paper's runs use STALE = 0), each
            looking at the scene centre; the viewer takes the anchor nearest its reported position and warps it to the pose at tc
Scored on viewers whose current view is within LOOK degrees of the scene centre (EyeNavGS users explore 360-degree scenes and
often face away; a viewer looking away from the stage is not served by either method). Uncoded unless CODE is set.
"ids" in the output: [clock time, viewer index] of every scored viewer-frame (viewer index mod 264 = trace), for clustered CIs.
  cd realvideo; MVDS=n3dv/<scene> OUT=<dir> TRACES=<EyeNavGS_Rutgers_Dataset> python -I <this> <stream>"""
import os, sys, json
import numpy as np, torch
sys.argv = sys.argv[:2] + ["16", "4"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import anchor_eval as A, traces as TR
RIG_M = float(os.environ.get("RIG_M", 1.5)); SEAT_R = float(os.environ.get("SEAT_R", 0));   # > 0: seated, head kept within SEAT_R metres of the seat
RTT = float(os.environ.get("RTT", 0.15)); STALE = float(os.environ.get("STALE", 0.5)); CLIP, LOOK, NE = 0.25, 30, 24; PLACE = float(os.environ.get("PLACE", 60))   # anchors placed only from viewers facing within PLACE deg of the stage
KS_ = tuple(int(x) for x in os.environ.get("KS", "8,16,32").split(",")); LAMS = [float(x) for x in os.environ.get("LAMS", "").split(",") if x]; CLOCK = (15.0, 30.0, 45.0, 60.0)
frames = np.linspace(20, A.T - 21, len(CLOCK)).round().astype(int).tolist()
T = TR.load(os.environ["TRACES"]); REUSE = int(os.environ.get("REUSE", 1))   # > 1: each trace used REUSE times with time offsets of 17 s (more viewers)
VIEW = [(tr, 17.0 * r_) for r_ in range(REUSE) for tr in T]; N = len(VIEW); m2u = A.span / RIG_M
CODE = int(os.environ.get("CODE", 0)); DHALF = os.environ.get("DHALF") == "1"   # CODE = colour crf (depth crf - 6, 8-bit inverse depth); DHALF: depth at half resolution
if CODE:
    import subprocess; FF = os.environ.get("FFMPEG", "ffmpeg"); TMP = f"{os.environ['OUT']}/tmp_real_{A.TAG}"; os.makedirs(TMP, exist_ok=True); LS = 8
    zn, zf = float(A.DS.bounds[:, 0].min()) * 0.5, float(A.DS.bounds[:, 1].max()) * 2
    def enc(x, gray, crf, name):                                  # x [LS,h,w(,3)] uint8 -> (Mbps over the segment, last decoded frame)
        f = f"{TMP}/{name}.mp4"; h0, w0 = x.shape[1:3]; x = np.pad(x, ((0, 0), (0, h0 % 2), (0, w0 % 2)) + ((0, 0),) * (x.ndim - 3), mode="edge"); h, w = x.shape[1:3]
        raw = x.tobytes() if not gray else np.concatenate([x.reshape(LS, -1), np.full((LS, h * w // 2), 128, np.uint8)], 1).tobytes()
        subprocess.run([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p" if gray else "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
                        "-c:v", "libx265", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-x265-params", "log-level=error", f], input=raw, check=True)
        d = subprocess.run([FF, "-loglevel", "error", "-i", f, "-f", "rawvideo", "-pix_fmt", "gray" if gray else "rgb24", "-"], capture_output=True, check=True).stdout
        d = np.frombuffer(d, np.uint8).reshape((LS, h, w) if gray else (LS, h, w, 3))[-1, :h0, :w0]
        return os.path.getsize(f) * 8 / (LS / 30) / 1e6, d
    RATES = {}
    def coded_anchors(t, vma, tag):                               # render frames t-LS+1..t, encode, return decoded frame t
        C, Q = [], []                                                 # per frame to the CPU as uint8 (GPU memory)
        for tt in range(t - LS + 1, t + 1):
            for i0 in range(0, len(vma), 8):
                im, ez, _ = A.anchors(tt, vma[i0:i0 + 8]); C.append((im * 255).round().byte().cpu())
                if DHALF: ez = -torch.nn.functional.max_pool2d(-ez[:, None], 2)[:, 0]   # nearest surface of each 2x2 block
                Q.append(((1 / ez.clamp(zn, zf) - 1 / zf) / (1 / zn - 1 / zf) * 255).round().byte().cpu())
        nb = (len(vma) + 7) // 8; C = torch.stack([torch.cat(C[f * nb:(f + 1) * nb]) for f in range(LS)], 1).numpy(); Q = torch.stack([torch.cat(Q[f * nb:(f + 1) * nb]) for f in range(LS)], 1).numpy()
        oc, oz = [], []
        for k in range(len(vma)):
            m1, c1 = enc(C[k], False, CODE, f"c{k}"); m2, q1 = enc(Q[k], True, max(CODE - 6, 0), f"d{k}")
            RATES.setdefault(tag, []).append((m1, m2)); oc.append(c1); oz.append(q1)
        z = 1 / (torch.from_numpy(np.stack(oz)).to(A.DEV).float() / 255 * (1 / zn - 1 / zf) + 1 / zf)
        if DHALF: z = torch.nn.functional.interpolate(z[:, None], size=(A.HA, A.WA), mode="nearest")[:, 0]
        return torch.from_numpy(np.stack(oc)).to(A.DEV).float() / 255, z, torch.zeros_like(z)
g = torch.Generator(device=A.DEV).manual_seed(11); D = dict(device=A.DEV)
seats = A.lo + (A.hi - A.lo) * torch.rand(3, 3, generator=g, **D); seats[:, 2] = A.zc
seat_of = torch.multinomial(torch.tensor([.6, .3, .1], **D), N, replacement=True, generator=g)
Rs = torch.linalg.inv(A.look(seats, A.TGT.expand(3, 3)))[:, :3, :3]          # seat camera axes (cv) in world
lo_c, hi_c = A.lo - CLIP * A.span, A.hi + CLIP * A.span; lo_c[2], hi_c[2] = A.zc - 2 * CLIP * A.span, A.zc + 2 * CLIP * A.span
def poses(tq):                                                    # all viewers at trace time tq -> positions [N,3], world-to-cam [N,4,4], clipped mask
    d, R = zip(*(TR.at(tr, (tq + o_) % (tr["t"][-1] - 1)) for tr, o_ in VIEW))
    d = torch.tensor(np.array(d), dtype=torch.float32, **D)
    if SEAT_R > 0: d = d * (SEAT_R / d.norm(dim=-1, keepdim=True).clamp_min(SEAT_R))
    R = torch.tensor(np.array(R), dtype=torch.float32, **D)
    Rw = Rs[seat_of]; p = seats[seat_of] + (Rw @ (d * m2u)[..., None])[..., 0]
    pc = torch.maximum(torch.minimum(p, hi_c), lo_c); c2w = torch.eye(4, **D).repeat(N, 1, 1)
    c2w[:, :3, :3], c2w[:, :3, 3] = Rw @ R, pc
    return pc, torch.linalg.inv(c2w), (pc - p).norm(dim=-1) > 1e-6
def facing(vm, p):                                               # angle (deg) between view direction and the direction to the scene centre
    f = torch.linalg.inv(vm)[:, :3, 2]; return torch.rad2deg(torch.acos((f * torch.nn.functional.normalize(A.TGT - p, dim=-1)).sum(-1).clamp(-1, 1)))
# check: viewers that have not moved yet sit at their seats and (median; some really start looking down) face the scene centre
_p, _vm, _ = poses(0.0); n0 = len(T); assert torch.allclose(_p[:n0], seats[seat_of][:n0], atol=1e-4) and float(facing(_vm[:n0], _p[:n0]).median()) < 20, float(facing(_vm[:n0], _p[:n0]).median())
ids = []; diag = {}; res = {k: [] for k in ["pvr"] + [f"kmeans{K}" for K in KS_] + [f"pose{K}_l{l:g}" for K in KS_ for l in LAMS]}; stats = dict(placing=[], clipped=[], eligible=[], move_cm=[], turn_deg=[])
with torch.no_grad():
    for tc, t in zip(CLOCK, frames):
        pnow, vmnow, cl = poses(tc); prep, vmrep, _ = poses(tc - RTT); pst, vmst, _ = poses(tc - RTT - STALE)
        fst, frep = (torch.linalg.inv(v)[:, :3, 2] for v in (vmst, vmrep)); sel = facing(vmst, pst) < PLACE; pst, fst = pst[sel], fst[sel]; stats["placing"].append(int(sel.sum()))
        ok = (facing(vmnow, pnow) < LOOK).nonzero()[:, 0]; ev = ok[torch.randperm(len(ok), generator=g, device=A.DEV)[:NE]]
        stats["clipped"].append(float(cl.float().mean())); stats["eligible"].append(len(ok) / N); ids += [[tc, int(v)] for v in ev.tolist()]
        stats["move_cm"] += ((pnow - prep)[ev].norm(dim=-1) / m2u * 100).tolist()
        Rr = torch.linalg.inv(vmrep)[ev, :3, :3]; Rn = torch.linalg.inv(vmnow)[ev, :3, :3]
        stats["turn_deg"] += torch.rad2deg(torch.acos(((torch.diagonal(Rr.transpose(1, 2) @ Rn, dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1))).tolist()
        ref = A.render_views(t, vmnow[ev], A.K0, A.H, A.W)[..., :3].clamp(0, 1)
        sets = {"pvr": (prep[ev], vmrep[ev], None)}
        for K in KS_:
            Ke = min(K, len(pst)); ca = A.kmeans(pst, Ke); sets[f"kmeans{K}"] = (ca, A.look(ca, A.TGT.expand(Ke, 3)), None)   # K above the placing viewers: one anchor each
            for l in LAMS:   # cluster poses: position (span units) + l x facing direction; anchor faces its cluster's mean direction
                x = torch.cat([pst / A.span, l * fst], 1); c = A.kmeans(x, Ke); ca = c[:, :3] * A.span
                sets[f"pose{K}_l{l:g}"] = (ca, A.look(ca, ca + torch.nn.functional.normalize(c[:, 3:], dim=-1)), c)
        for k, (ca, vma, c) in sets.items():
            img, ez, sig = coded_anchors(t, vma, k) if CODE else A.anchors(t, vma)
            for i in range(len(ev)):
                if k == "pvr": j = i
                elif c is None: j = int(torch.cdist(prep[ev[i]][None], ca).argmin())
                else: j = int(torch.cdist(torch.cat([prep[ev[i]] / A.span, float(k.split("_l")[1]) * frep[ev[i]]])[None], c).argmin())
                cv = torch.linalg.inv(vma[j:j + 1])[0]; cn = torch.linalg.inv(vmnow[ev[i]][None])[0]
                o, hole = A.synth(img[j:j + 1], ez[j:j + 1], sig[j:j + 1], ca[j:j + 1], vma[j:j + 1], pnow[ev[i]], vmnow[ev[i]])
                res[k].append(A.psnr(o["none"], ref[i]))
                diag.setdefault(k, []).append([float((cv[:3, 3] - cn[:3, 3]).norm() / A.span), float(torch.rad2deg(torch.acos((cv[:3, 2] * cn[:3, 2]).sum().clamp(-1, 1)))), hole])
        print(f"  tc {tc:.0f}s: eligible {len(ok)}/{N}, clipped {stats['clipped'][-1] * 100:.0f} %, " + "  ".join(f"{k} {np.mean(v[-len(ev):]):.2f}" for k, v in res.items()), flush=True)
out = {k: dict(psnr=float(np.mean(v)), p10=float(np.percentile(v, 10)), raw=v) for k, v in res.items()}
out["ids"] = ids; out["stats"] = dict(placing=float(np.mean(stats["placing"])), WA=A.WA, HA=A.HA, FISH=A.FISH, clipped=float(np.mean(stats["clipped"])), eligible=float(np.mean(stats["eligible"])),
                    move_cm_p50=float(np.median(stats["move_cm"])), move_cm_p90=float(np.percentile(stats["move_cm"], 90)),
                    turn_deg_p50=float(np.median(stats["turn_deg"])), turn_deg_p90=float(np.percentile(stats["turn_deg"], 90)), N=N, CODE=CODE, DHALF=DHALF, RIG_M=RIG_M, RTT=RTT)
for k in res:
    d = np.array(res["pvr"]) - np.array(res[k]); print(f"  {k:9s} PSNR {out[k]['psnr']:.2f}  p10 {out[k]['p10']:.2f}  pvr - this {d.mean():+.2f} +- {1.96 * d.std(ddof=1) / np.sqrt(len(d)):.2f}" if k != "pvr" else f"  pvr       PSNR {out[k]['psnr']:.2f}  p10 {out[k]['p10']:.2f}")
if CODE: out["rates"] = {k: [float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v]))] for k, v in RATES.items()}; print("  rates (colour, depth Mb/s, 8-frame segments):", out["rates"])
print("  " + json.dumps(out["stats"]))
for k, v in diag.items(): v = np.array(v); print(f"  diag {k:12s} dist {v[:, 0].mean():.3f} span  angle {v[:, 1].mean():5.1f} deg (p90 {np.percentile(v[:, 1], 90):5.1f})  holes {v[:, 2].mean() * 100:5.1f} %")
json.dump(out, open(f"{os.environ['OUT']}/real_{A.TAG}{os.environ.get('SUF', '')}.json", "w"))
