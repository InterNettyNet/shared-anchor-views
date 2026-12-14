"""Warp check under pure rotation: one anchor at the rig centre looking at the scene centre (frame 100); the viewer stands at the
same position and is turned by a yaw or pitch angle. PSNR of the warped anchor (one anchor, push-pull fill) against the Gaussian
scene rendered at the turned pose. Anchor type from the environment as in anchor_eval.py (FISH=0 MG=<margin px> or FISH=170 FISHV=140).
  cd realvideo; MVDS=n3dv/<scene> OUT=<dir> SUF=<suffix> python -I <this> <stream>  -> OUT/rotcheck_<scene><SUF>.json"""
import os, sys, json, math, torch
sys.argv = sys.argv[:2] + ["16", "4"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import anchor_eval as A
p = A.C_rig.mean(0, keepdim=True); vma = A.look(p, A.TGT[None]); c2w = torch.linalg.inv(vma)[0]; out = dict(MG=A.MG, FISH=A.FISH, WA=A.WA, HA=A.HA, EDGE_TOL=A.EDGE_TOL)
with torch.no_grad():
    img, ez, sig = A.anchors(100, vma)
    for ax in ("yaw", "pitch"):
        for deg in (0, 5, 10, 20, 30):
            a = math.radians(deg); c, s = math.cos(a), math.sin(a)
            Rl = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]] if ax == "yaw" else [[1, 0, 0], [0, c, -s], [0, s, c]], device=A.DEV)
            cv = c2w.clone(); cv[:3, :3] = c2w[:3, :3] @ Rl; vmv = torch.linalg.inv(cv)
            ref = A.render_views(100, vmv[None], A.K0, A.H, A.W)[0, ..., :3].clamp(0, 1)
            o, hole = A.synth(img, ez, sig, p, vma, p[0], vmv)
            out[f"{ax}{deg}"] = dict(psnr=A.psnr(o["none"], ref), hole=hole)
            print(f"{ax} {deg:2d} deg: hole {hole * 100:5.1f} %  PSNR {out[f'{ax}{deg}']['psnr']:.2f}", flush=True)
json.dump(out, open(f"{os.environ['OUT']}/rotcheck_{A.TAG}{os.environ.get('SUF', '')}.json", "w"), indent=1)
