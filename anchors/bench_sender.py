"""Sender cost per stream on this PC (RTX 3060 Ti): GS render of one 804x635 view (colour + E[z]), and encoding throughput of one
colour + one depth stream with x265 (CPU, preset fast) and NVENC (GPU hevc_nvenc, preset p4). Gives streams per frame budget at 30 fps.
  cd realvideo; MVDS=n3dv/<scene> OUT=<dir> python -I <this> <stream>"""
import os, sys, time, subprocess
import numpy as np, torch
sys.argv = sys.argv[:2] + ["16", "4"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import anchor_eval as A
FF = os.environ.get("FFMPEG", "ffmpeg"); L = 60; MP4 = os.environ["OUT"] + "/bench.mp4"
with torch.no_grad():
    pos, tgt = A.audience("clustered", 64); vm = A.look(pos, tgt)
    for b in (1, 8):
        for _ in range(3): A.anchors(100, vm[:b])
        torch.cuda.synchronize(); t0 = time.perf_counter(); n = 0
        for t in range(100, 130):
            A.anchors(t, vm[:b]); n += b
        torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000 / n
        print(f"render (gsplat, colour+E[z], {A.WA}x{A.HA}), batch {b}: {ms:.2f} ms per view -> {33.3 / ms:.1f} views per 33 ms frame", flush=True)
    frames = np.stack([(A.anchors(t, vm[:1])[0][0].clamp(0, 1) * 255).round().byte().cpu().numpy() for t in range(100, 100 + L)])
frames = np.pad(frames, ((0, 0), (0, A.HA % 2), (0, A.WA % 2), (0, 0)), mode="edge"); h, w = frames.shape[1:3]
for name, args in (("x265 fast", ["-c:v", "libx265", "-preset", "fast", "-crf", "28", "-x265-params", "log-level=error"]),
                   ("x265 ultrafast", ["-c:v", "libx265", "-preset", "ultrafast", "-crf", "28", "-x265-params", "log-level=error"]),
                   ("nvenc hevc p4", ["-c:v", "hevc_nvenc", "-preset", "p4", "-cq", "28"])):
    t0 = time.perf_counter()
    r = subprocess.run([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-", *args, "-pix_fmt", "yuv420p",
                        MP4], input=frames.tobytes())
    s = time.perf_counter() - t0
    print(f"{name}: {'ok' if r.returncode == 0 else 'FAILED'}  {L / s:.0f} fps for one {w}x{h} colour stream (incl. ffmpeg start-up) -> "
          f"{L / s / 30:.1f} real-time streams; size {os.path.getsize(MP4) * 8 / (L / 30) / 1e6:.2f} Mbps", flush=True)
