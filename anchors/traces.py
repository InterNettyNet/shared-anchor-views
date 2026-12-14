"""Real head motion from EyeNavGS (Ding et al., ACM MM 2025; Rutgers part, Apache-2.0): 22 users x 12 3DGS scenes, Quest Pro, ~80 s each.
Each trace -> physical metres (world = physical x scene scale) in an OpenCV-style frame fixed at the trace's start:
x right, y down, z = initial facing direction projected onto the floor. Up = mean head-up over the trace (heads stay upright).
  load(root) -> list of dict(t [s], d [n,3] metres, R [n,3,3] head axes (cv) in that frame, user, scene)
  python -I traces.py <root>   prints motion statistics over a 150 ms round trip"""
import csv, glob, os, sys
import numpy as np

def qmat(q):                                                       # (x, y, z, w) -> 3x3, batched
    x, y, z, w = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)

def load(root):
    scale = {}
    for r in csv.DictReader(open(f"{root}/scene_setting.csv", encoding="utf-8-sig")): scale[r["Scene_Name"]] = float(r["Scale"])
    out = []
    for f in sorted(glob.glob(f"{root}/dataset/*/*.csv")):
        scene = os.path.basename(os.path.dirname(f)); rows = [r for r in csv.DictReader(open(f)) if r["ViewIndex"] == "0"]
        a = np.array([[float(r[k]) for k in ("PositionX", "PositionY", "PositionZ", "QuaternionX", "QuaternionY", "QuaternionZ", "QuaternionW", "Timestamp")] for r in rows])
        t = a[:, 7] / 1000; keep = np.r_[True, np.diff(t) > 0]; a, t = a[keep], t[keep]
        Rxr = qmat(a[:, 3:7] / np.linalg.norm(a[:, 3:7], axis=1, keepdims=True))   # OpenXR head axes: x right, y up, -z forward
        u = Rxr[:, :, 1].mean(0); u /= np.linalg.norm(u)
        f0 = -Rxr[:20, :, 2].mean(0); f0 -= u * (f0 @ u); f0 /= np.linalg.norm(f0); r0 = np.cross(f0, u)
        M = np.stack([r0, -u, f0], 1)                                  # cv frame at start, columns in trace world
        d = (a[:, :3] - a[0, :3]) / scale[scene] @ M
        R = M.T @ (Rxr * np.array([1, -1, -1]))                        # head cv axes (x right, y down, z forward) in that frame
        out.append(dict(t=t - t[0], d=d, R=R, user=os.path.basename(f).split("_")[0], scene=scene))
    return out

def at(tr, tq):                                                     # pose at time tq (s): nearest earlier sample
    i = np.clip(np.searchsorted(tr["t"], tq, side="right") - 1, 0, len(tr["t"]) - 1); return tr["d"][i], tr["R"][i]

def ang(Ra, Rb): return np.degrees(np.arccos(np.clip((np.trace(np.swapaxes(Ra, -1, -2) @ Rb, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))

if __name__ == "__main__":
    # check: rotation matrix of a 90-degree turn about y
    assert np.allclose(qmat(np.array([[0, np.sin(np.pi / 4), 0, np.cos(np.pi / 4)]]))[0] @ [0, 0, -1], [-1, 0, 0], atol=1e-6)
    T = load(sys.argv[1]); rtt = 0.15; dd, da, walk, look = [], [], [], []
    for tr in T:
        ts = np.arange(5, tr["t"][-1] - 1, 0.5)
        p0, R0 = at(tr, ts - rtt); p1, R1 = at(tr, ts)
        dd += list(np.linalg.norm(p1 - p0, axis=1)); da += list(ang(R0, R1))
        v = np.diff(tr["d"], axis=0); s = np.linalg.norm(v, axis=1); m = s > 1e-3
        walk.append(np.mean(np.sum(v[m] / s[m, None] * tr["R"][1:][m][:, :, 2], 1)))   # walking direction . facing (sign check)
        look += list(np.degrees(np.arccos(np.clip(tr["R"][:, 2, 2], -1, 1))))           # facing vs initial facing
    dd, da = np.array(dd) * 100, np.array(da)
    print(f"{len(T)} traces, {len(set(t['user'] for t in T))} users, {len(set(t['scene'] for t in T))} scenes; mean length {np.mean([t['t'][-1] for t in T]):.0f} s")
    print(f"head translation in {rtt * 1000:.0f} ms (cm): p50 {np.percentile(dd, 50):.1f}  p90 {np.percentile(dd, 90):.1f}  p99 {np.percentile(dd, 99):.1f}")
    print(f"head rotation in {rtt * 1000:.0f} ms (deg): p50 {np.percentile(da, 50):.1f}  p90 {np.percentile(da, 90):.1f}  p99 {np.percentile(da, 99):.1f}")
    print(f"mean cos(walking dir, facing) {np.mean(walk):+.2f} (should be > 0)")
    print(f"time facing within 30 / 60 deg of the initial direction: {np.mean(np.array(look) < 30) * 100:.0f} % / {np.mean(np.array(look) < 60) * 100:.0f} %")
