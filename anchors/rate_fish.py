"""Bitrate of one anchor stream (colour + 8-bit inverse depth, x265 fast, depth crf = crf - 6, 1 s = frames 100..129) for the
anchor type set by the environment (DHALF=1: depth at half resolution) (FISH=0 MG=64: pinhole with margin; FISH=170 FISHV=140: fisheye). 8 views from the clustered
audience; also the PSNR of the decoded colour against the uncoded render (coding loss of the stream itself).
  cd realvideo; MVDS=n3dv/<scene> OUT=<dir> [FISH=..] python -I <this> <stream>"""
import os, subprocess, sys, json
import numpy as np, torch
sys.argv = sys.argv[:2] + ["16", "4"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import anchor_eval as A
FF = os.environ.get("FFMPEG", "ffmpeg"); TMP = f"{os.environ['OUT']}/tmp_rate_{A.TAG}"; os.makedirs(TMP, exist_ok=True); L = 30
zn, zf = float(A.DS.bounds[:, 0].min()) * 0.5, float(A.DS.bounds[:, 1].max()) * 2
q_d = lambda z: ((1 / z.clamp(zn, zf) - 1 / zf) / (1 / zn - 1 / zf) * 255).round()
def enc(x, gray, crf, name):
    f = f"{TMP}/{name}.mp4"; h0, w0 = x.shape[1:3]; x = np.pad(x, ((0, 0), (0, x.shape[1] % 2), (0, x.shape[2] % 2)) + ((0, 0),) * (x.ndim - 3), mode="edge"); h, w = x.shape[1:3]
    raw = x.tobytes() if not gray else np.concatenate([x.reshape(L, -1), np.full((L, h * w // 2), 128, np.uint8)], 1).tobytes()
    subprocess.run([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p" if gray else "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
                    "-c:v", "libx265", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-x265-params", "log-level=error", f], input=raw, check=True)
    mb = os.path.getsize(f) * 8 / (L / 30) / 1e6
    if gray: return mb, None
    d = subprocess.run([FF, "-loglevel", "error", "-i", f, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return mb, np.frombuffer(d, np.uint8).reshape(L, h, w, 3)[:, :h0, :w0]
res = {}; DH = int(os.environ.get("DHALF", 0))   # 1: depth coded at half resolution (nearest surface of each 2x2 block)
with torch.no_grad():
    pos, tgt = A.audience("clustered", 64); vm = A.look(pos[:8], A.TGT.expand(8, 3))
    c = np.zeros((L, 8, A.HA, A.WA, 3), np.uint8); q = np.zeros((L, 8, A.HA, A.WA), np.uint8)
    for j, t in enumerate(range(100, 100 + L)):
        img, ez, _ = A.anchors(t, vm)
        if DH: ez = torch.nn.functional.interpolate(-torch.nn.functional.max_pool2d(-ez[:, None], 2), size=ez.shape[-2:], mode="nearest")[:, 0]  # half-res depth, as decoded
        c[j] = (img * 255).round().byte().cpu().numpy(); q[j] = q_d(ez).cpu().numpy().astype(np.uint8)
for crf in (22, 28, 34):
    mc, md, ps = [], [], []
    for k in range(8):
        m1, dec = enc(c[:, k], False, crf, f"c{k}"); m2, _ = enc(q[:, k, ::2, ::2] if DH else q[:, k], True, crf - 6, f"d{k}")
        mc.append(m1); md.append(m2); ps.append(10 * np.log10(255 ** 2 / ((dec.astype(float) - c[:, k]) ** 2).mean()))
    res[f"crf{crf}"] = dict(colour=float(np.mean(mc)), depth=float(np.mean(md)), total=float(np.mean(mc) + np.mean(md)), psnr_stream=float(np.mean(ps)))
    print(f"  {'fisheye' if A.FISH else 'pinhole'} {A.WA}x{A.HA} crf {crf}: colour {np.mean(mc):.2f} + depth {np.mean(md):.2f} = {np.mean(mc) + np.mean(md):.2f} Mb/s, stream PSNR {np.mean(ps):.2f}", flush=True)
res["size"] = [A.WA, A.HA]; json.dump(res, open(f"{os.environ['OUT']}/rate_{'fish' if A.FISH else 'pin'}{'_h' if DH else ''}_{A.TAG}.json", "w"))
