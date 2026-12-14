# Shared Anchor Views for Many Viewers of a Gaussian Splatting Stream: How Real Head Motion Changes the Result

English | [日本語](README.ja.md)

Konosuke Yamasaki. Paper (IEEE conference format, English and Japanese), code and results for a 4-page study.

A remote-rendering server for dynamic 3D Gaussian splatting normally renders one view per viewer. Since the client
reprojects the late-arriving view to its current head pose anyway, the server can instead render K shared **anchor views**
(colour + depth), placed by k-means of the viewers' reported positions; each client warps the nearest anchor. With a simulated
audience that looks at the scene centre this costs a fraction of a decibel for 32x fewer renders. With real 6-DoF head motion
(EyeNavGS traces), where viewers *look* decides: centre-facing pinhole anchors lose more than 10 dB, and wide-angle (fisheye)
anchors are needed, at a higher bitrate.

Papers: [English](paper2/main_en.pdf) · [日本語](paper2/main_ja.pdf)

## Layout

```
paper2/          main_en.tex / main_ja.tex and PDFs, bib.tex, make_tables.py, gen/ (tables and in-text numbers, generated)
anchors/         experiment code and run scripts
  anchor_eval.py   core: audiences, anchor placement, rendering (gsplat), receiver warp and blending
  codec2.py        Table I    synthetic audience, coded (x265)               run_codec2.sh
  scale.py         Table II   audience size                                  run_scale.sh
  ren.py           Table III  placement, incl. a Ren-style baseline          run_ren.sh
  traces.py        EyeNavGS head-motion loader and statistics
  real.py          Tables IV, V and the N = 1056 / pose-clustering results    run_real.sh (called by run_realfish.sh, run_real2-4.sh)
  rate_fish.py     1 s stream rates                                           run_real4.sh
  rotcheck.py      warp under pure rotation                                   run_rotcheck.sh
  anchor_codec.py  depth-spread (sigma) map side result
  bench_sender.py  sender render / encode cost
  out/             the result files make_tables.py reads (json, log, jsonl)
realvideo/mvdata.py  Neural 3D Video loader
```

## Reproduce

**Tables and numbers** (no GPU, no data; Python 3 with NumPy), from the repository root:

```
python -I paper2/make_tables.py
```

rewrites `paper2/gen/*` from `anchors/out/`; the output is identical to the committed files.

**Papers**: in `paper2/`, `tectonic -X compile main_en.tex` and `tectonic -X compile main_ja.tex` (any XeLaTeX; the Japanese
paper uses the Windows fonts Yu Mincho / Yu Gothic).

**Experiments** (GPU; Python 3.10, CUDA 12.1, torch 2.4, gsplat 1.5, ffmpeg with libx265 on PATH or `$FFMPEG`). Run the scripts
from `anchors/` with `ROOT` set to this repository; `TRACES` (EyeNavGS folder) is needed for the real-motion runs. `DATA`
defaults to `realvideo/data`, `RUNS` (trained Gaussian streams) to `runs/`, `PY` to `python`. Each writes `anchors/out/`.

| Result | Command |
|---|---|
| Table I (synthetic, coded) | `DEPTHBITS=8 NVIEW=1 KS=8,16,32 SUF=_final bash run_codec2.sh` |
| Table II (audience size) | `bash run_scale.sh` |
| Table III (placement) | `bash run_ren.sh` |
| Table IV (real motion, uncoded) and the pose-clustered anchors in the text | `bash run_realfish.sh` |
| Table V (real motion, coded) | `bash run_real3.sh`, `bash run_real4.sh` (also the 1 s rates `rate_{pin,fish}_h_*`) |
| N = 1056, half-resolution depth, 1.4x fisheye | `bash run_real2.sh` |
| Pure-rotation warp | `bash run_rotcheck.sh` |
| Head-motion statistics | `python -I traces.py $TRACES > out/traces_stats.log` |
| Sigma map (cook_spinach) | `cd realvideo; MVDS=n3dv/cook_spinach OUT=../anchors/out python -I ../anchors/anchor_codec.py stream_n3dv_cook_spinach_s4_dens` |
| Sender cost | `cd realvideo; MVDS=n3dv/<scene> OUT=../anchors/out python -I ../anchors/bench_sender.py stream_n3dv_<scene>_s4_dens > ../anchors/out/bench_sender.log` |

The iPhone frame times (`anchors/out/live_reports.jsonl`: page, settings, frame-time statistics, browser user-agent; no
personal data) were measured with web pages that are not part of this repository; `make_tables.py` only summarises them.

Confidence intervals: the same viewers recur across frames, clock times and scenes, so the ± values are 95 % intervals of a
bootstrap over whole viewers (10 000 resamples, `cci` in `make_tables.py`): the 16 scored viewers for Table III, the
EyeNavGS traces (`ids` in the `real.py` output) for the real-motion results. The coded seated runs (Table V) predate the
`ids` output; they use the same code, seeds and seats as the uncoded seated runs, so their `ids` are used
(`make_tables.py` checks that the number of scored viewers matches at every clock time).

## Data (not included)

- **Neural 3D Video** (Li et al., CVPR 2022; CC BY-NC 4.0): the scene zips from
  <https://github.com/facebookresearch/Neural_3D_Video/releases> as `realvideo/data/n3dv/<scene>.zip` (unpacked on first use).
  Scenes: cook_spinach, flame_steak, cut_roasted_beef, sear_steak, coffee_martini, at 1/4 resolution (676x507).
- **EyeNavGS**, Rutgers part (Ding et al., ACM MM 2025; Apache-2.0):
  <https://github.com/symmru/EyeNavGS_Rutgers_Dataset>; set `TRACES` to its root (with `scene_setting.csv` and `dataset/`).
- **Gaussian streams**: one dynamic 3DGS stream per scene, `runs/stream_n3dv_<scene>_s4_dens.pt` (tensors `means`, `quats`
  per frame; `scales`, `opac`; `rgb` static or per frame). They are the tracked Gaussian streams (Dynamic 3D Gaussians re-implemented on gsplat)
  of the author's companion study *Receiver-Side Frame-Rate Up-Conversion with a Risk Gate for Tracked Gaussian Splatting Streams*,
  trained with its `train_stream.py 7000 150 dens` (frame 0: 7000 iterations with densification, then 150 per frame).
  The streams are not distributed (they are derived from CC BY-NC data and are large).

## Licences

| Item | Use | Licence | In this repository |
|---|---|---|---|
| Code, results in `anchors/out/` | this work | MIT (`LICENSE`) | yes |
| Paper (`paper2/`: LaTeX sources, figures, PDFs) | this work | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | yes |
| Neural 3D Video (Li et al., CVPR 2022) | five scenes for evaluation | CC BY-NC 4.0 (non-commercial) | no (only PSNR and rates measured on it) |
| EyeNavGS, Rutgers part (Ding et al., ACM MM 2025) | head-motion traces | Apache-2.0 | no (only statistics and results) |
| gsplat | rasteriser | Apache-2.0 | no (dependency, called, not copied) |
| PyTorch, NumPy | computation | BSD-3-Clause | no (dependencies) |
| FFmpeg, x265 | video coding (external tools) | LGPL/GPL | no |
| IEEEtran | paper class | LPPL | no |
