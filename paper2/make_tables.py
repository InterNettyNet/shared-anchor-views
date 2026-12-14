"""Tables and in-text numbers for paper 2, generated from the experiment outputs (no number is typed by hand).
  ../anchors/out/codec2_<scene>_N64_final.json   coded comparison (codec2.py, DEPTHBITS=8 NVIEW=1 KS=8,16,32)
  ../anchors/out/scale_<scene>.json              audience size (scale.py)
  ../anchors/out/ren_<scene>.json                placement incl. Ren-style (ren.py)
  ../anchors/out/codec_cook_spinach_N64.json     sigma-map side result (anchor_codec.py)
  ../anchors/out/codec2_cook_spinach_N64{,_k32,_v1}.json  blending 2 anchors vs 1 (codec2.py, pinhole, DEPTHBITS=10;
                                                  NVIEW=2 KS=4,8,16 / NVIEW=2 KS=32 / NVIEW=1 KS=8,16,32)
  ../anchors/out/bench_sender.log                sender cost (bench_sender.py)
  ../anchors/out/live_reports.jsonl              iPhone timings (viewer.html, warp.html, free.html; pages not in this repo)
  ../anchors/out/real_<scene>_<pass>.json         real head motion (real.py; run_realfish.sh, run_real2.sh, run_real3.sh, run_real4.sh)
  ../anchors/out/rate_{pin,fish}_<scene>.json    1 s stream rates (rate_fish.py); traces_stats.log (traces.py)
  ../anchors/out/rotcheck_cook_spinach_*.json    warp under pure rotation (rotcheck.py, run_rotcheck.sh)
Confidence intervals: cluster bootstrap (cci): the same viewers recur across frames/instants and scenes, so whole viewers are resampled.
  python -I make_tables.py  -> gen/*.tex"""
import glob, json, os, re, statistics as st
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); A = f"{H}/../anchors/out"; G = f"{H}/gen"; os.makedirs(G, exist_ok=True)
SC = ["cook_spinach", "flame_steak", "cut_roasted_beef", "sear_steak", "coffee_martini"]
NUM = {}
JA = [("Per-viewer, no latency", "視聴者ごと，遅延なし"), ("Per-viewer + client warp", "視聴者ごと＋端末でずらす"), ("Shared anchors", "共有アンカー"),
      ("Method", "方式"), ("Mb/s per viewer", "1 人あたり Mb/s"), ("PSNR (dB) at head drift", "頭のずれごとの PSNR (dB)"),
      ("per-viewer", "視聴者ごと"), ("shared anchors, k-means", "共有アンカー，k-means"), ("renders", "回の描画"), ("k-center", "$k$-center"),
      ("Audience", "視聴者"), ("grid", "格子"), ("rig", "リグ"), ("Ren-style", "Ren 型"), ("ours", "本手法"), ("at cameras", "カメラの位置"), ("elsewhere", "それ以外")]
def save(name, L):
    t = "\n".join(L) + "\n"; open(f"{G}/tab_{name}_en.tex", "w", encoding="utf-8").write(t)
    for a, b in JA: t = t.replace(a, b)
    open(f"{G}/tab_{name}_ja.tex", "w", encoding="utf-8").write(t)
def num(k, v, f="{:.2f}"): NUM[k] = f.format(v); return NUM[k]
def mean(rs, k, f): return float(np.mean([r[k][f] for r in rs]))
def cci(d, cl, B=10000):                                         # mean and 95 % CI half-width, bootstrap over clusters cl (whole viewers)
    d = np.asarray(d, float); _, inv = np.unique(np.asarray(cl), return_inverse=True); S, n = np.bincount(inv, d), np.bincount(inv)
    i = np.random.default_rng(0).integers(0, len(S), (B, len(S))); lo, hi = np.percentile(S[i].sum(1) / n[i].sum(1), [2.5, 97.5])
    return d.mean(), (hi - lo) / 2
_x = np.random.default_rng(1).normal(size=400)   # check: one observation per cluster -> the usual 1.96 s / sqrt(n), within 10 %
assert abs(cci(_x, np.arange(400))[1] / (1.96 * _x.std(ddof=1) / 20) - 1) < 0.1

# ---- coded comparison
C = [json.load(open(f"{A}/codec2_{s}_N64_final.json")) for s in SC]
rows = [("Per-viewer, no latency$^\\dagger$", "pv", None, "N")] + [("Per-viewer + client warp", "pvr", None, "N")] + [(f"Shared anchors, $K{{=}}{k}$", f"a{k}", k, k) for k in (8, 16, 32)]
L = ["\\begin{tabular}{lccccc}\\toprule", "Method & crf & Mb/s per viewer & \\multicolumn{3}{c}{PSNR (dB) at head drift} \\\\ \\cmidrule(lr){4-6}",
     " & & & 1\\,\\% & 2\\,\\% & 4\\,\\% \\\\ \\midrule"]
for name, key, k, _ in rows:
    for j, crf in enumerate((22, 28, 34)):
        if key == "pv":
            L.append(f"{name if j == 0 else ''} & {crf} & {mean(C, f'pv/crf{crf}', 'mbps_rx'):.2f} & \\multicolumn{{3}}{{c}}{{{mean(C, f'pv/crf{crf}', 'psnr'):.2f}}} \\\\"); continue
        c = [f"{mean(C, f'{key}/crf{crf}/d{d}', 'psnr'):.2f}" for d in ("0.01", "0.02", "0.04")]
        L.append(f"{name if j == 0 else ''} & {crf} & {mean(C, f'{key}/crf{crf}/d0.02', 'mbps_rx'):.2f} & {' & '.join(c)} \\\\")
    L.append("\\midrule" if key != "a32" else "\\bottomrule")
L.append("\\end{tabular}"); save("coded", L)
for crf in (22, 28, 34):
    for k in (8, 16, 32):
        num(f"gapK{k}c{crf}", mean(C, f"pvr/crf{crf}/d0.02", "psnr") - mean(C, f"a{k}/crf{crf}/d0.02", "psnr"))
    num(f"ratePvrc{crf}", mean(C, f"pvr/crf{crf}/d0.02", "mbps_rx")); num(f"rateAc{crf}", mean(C, f"a32/crf{crf}/d0.02", "mbps_rx"))
num("pvrD8", mean(C, "pvr/crf28/d0.08", "psnr")); num("aD8", mean(C, "a32/crf28/d0.08", "psnr"))
num("pvrD1", mean(C, "pvr/crf28/d0.01", "psnr")); num("pvrD4", mean(C, "pvr/crf28/d0.04", "psnr"))
num("egressPvr64", 64 * mean(C, "pvr/crf28/d0.02", "mbps_rx"), "{:.1f}")
num("egressA32", float(np.mean([float(r["a32/crf28/d0.02"]["egress_per_viewer"].split()[0]) for r in C])), "{:.1f}")

# ---- audience size
S = [json.load(open(f"{A}/scale_{s}.json")) for s in SC]
L = ["\\begin{tabular}{rcccccc}\\toprule", "$N$ & per-viewer & \\multicolumn{4}{c}{shared anchors, k-means, $K=$} & k-center \\\\ \\cmidrule(lr){3-6}",
     " & ($N$ renders) & 8 & 16 & 32 & 64 & $K{=}32$ \\\\ \\midrule"]
for N in (64, 256, 1024):
    g = lambda k: f"{np.mean([r[f'N{N}/{k}']['psnr'] for r in S]):.2f}" if f"N{N}/{k}" in S[0] else "--"
    L.append(f"{N} & {g('pvr')} & {g('kmeans8')} & {g('kmeans16')} & {g('kmeans32')} & {g('kmeans64')} & {g('kcenter32')} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; save("scale", L)
m = lambda N, k: float(np.mean([r[f"N{N}/{k}"]["psnr"] for r in S]))
num("scaleGap32", m(1024, "pvr") - m(1024, "kmeans32")); num("scaleGap64", m(1024, "pvr") - m(1024, "kmeans64"))
num("scaleK32lo", min(m(N, "kmeans32") for N in (64, 256, 1024))); num("scaleK32hi", max(m(N, "kmeans32") for N in (64, 256, 1024)))

# ---- placement
R = [json.load(open(f"{A}/ren_{s}.json")) for s in SC]
L = ["\\begin{tabular}{llccccc}\\toprule", "Audience & $K$ & grid & rig & Ren-style & ours & ours $-$ Ren \\\\ \\midrule"]
for kind, lab in (("seats-at-cams", "at cameras"), ("seats-free", "elsewhere")):
    for K in (4, 8, 16):
        v = [f"{np.mean([r[f'{kind}/{p}{K}']['psnr'] for r in R]):.2f}" for p in ("grid", "rig", "ren", "aud")]
        d = np.concatenate([np.array(r[f"{kind}/aud{K}"]["raw"]) - np.array(r[f"{kind}/ren{K}"]["raw"]) for r in R])
        m_, c_ = cci(d, np.arange(len(d)) % 16)   # ren.py: raw = 4 frames x 16 viewers; the same 16 random draws in every scene
        L.append(f"{lab if K == 4 else ''} & {K} & {' & '.join(v)} & ${m_:+.2f}\\pm{c_:.2f}$ \\\\")
        num(f"ren{'Cam' if kind == 'seats-at-cams' else 'Free'}K{K}", m_, "{:+.2f}")
    L.append("\\midrule" if kind == "seats-at-cams" else "\\bottomrule")
    num(f"pvr{'Cam' if kind == 'seats-at-cams' else 'Free'}", float(np.mean([r[f"{kind}/pvr"]["psnr"] for r in R])))
L.append("\\end{tabular}"); save("place", L)
num("renCamLo", min(float(NUM[f"renCamK{k}"]) for k in (4, 8, 16)), "{:+.2f}"); num("renCamHi", max(float(NUM[f"renCamK{k}"]) for k in (4, 8, 16)), "{:+.2f}")
num("renFreeLo", min(float(NUM[f"renFreeK{k}"]) for k in (4, 8, 16)), "{:+.2f}"); num("renFreeHi", max(float(NUM[f"renFreeK{k}"]) for k in (4, 8, 16)), "{:+.2f}")
num("driftF", np.sqrt(8 / np.pi), "{:.1f}")   # mean length of a 3-D Gaussian step with per-axis s.d. d is sqrt(8/pi) d

# ---- sigma map (spinach)
c1 = json.load(open(f"{A}/codec_cook_spinach_N64.json"))
num("sigMbps", c1["K8/crf22"]["sigma"]); num("colMbps", c1["K8/crf22"]["colour"]); num("sigGain", c1["K8/crf22"]["tx"] - c1["K8/crf22"]["none"], "{:+.2f}")

# ---- iPhone
rep = [json.loads(l) for l in open(f"{A}/live_reports.jsonl", encoding="utf-8") if l.strip().startswith("{")]
def med(page, **kw):
    xs = [r["ms_mean"] for r in rep if r.get("page") == page and all(r.get(k) == v for k, v in kw.items())]
    return st.median(xs), len(xs)
w1, n1 = med("warp", bench=1); w4, n4 = med("warp", bench=4); f1, nf = med("free"); g4, ng = med("viewer", bench=4, gate=False)
num("dWarpOne", w1, "{:.1f}"); num("dWarpFour", w4, "{:.1f}"); num("dFree", f1, "{:.1f}"); num("dGSfour", g4, "{:.1f}"); num("dGSper", g4 / 4, "{:.0f}")
num("dWarpPer", max(w4 - 1000 / 60, 0) / 3, "{:.1f}")
num("dSwitches", max(r.get("switches", 0) for r in rep if r.get("page") == "free"), "{:.0f}")

# ---- sender
if os.path.exists(f"{A}/bench_sender.log"):
    t = open(f"{A}/bench_sender.log", encoding="utf-8").read()
    r8 = re.search(r"batch 8: ([\d.]+) ms per view", t); nv = re.search(r"nvenc hevc p4: ok\s+(\d+) fps", t); x = re.search(r"x265 fast: ok\s+(\d+) fps", t)
    if r8:
        v = 33.3 / float(r8.group(1)); num("sRender", float(r8.group(1))); num("sRenderViews", v, "{:.0f}")
        num("gpuPvr1024", -(-1024 // int(v)), "{:.0f}"); num("gpuA32", -(-32 // int(v)), "{:.0f}")   # GPUs to render every view at 30 fps
    if nv: num("sNvenc", float(nv.group(1)), "{:.0f}")
    if x: num("sXfast", float(x.group(1)), "{:.0f}")

# ---- real head motion (EyeNavGS traces, real.py). A = pinhole pass, B = fisheye pass; same viewers, paired by position in raw.
JA += [("Seated", "着席"), ("Walking", "歩行"), ("mean", "平均"), ("worst 10\\,\\%", "下位 10\\,\\%"), ("fisheye anchors", "魚眼アンカー"), ("pinhole", "通常"), ("fisheye", "魚眼"),
       ("Per-viewer", "視聴者ごと"), ("Mb/s", "Mb/s"), ("renders", "描画数")]
def rl(sc, suf): return json.load(open(f"{A}/real_{sc}{suf}.json"))
def lg(sc, suf): return open(f"{A}/real_{sc}{suf}.log", encoding="utf-8").read()
def elig(sc, suf): return re.findall(r"eligible (\d+)/", lg(sc, suf))
def diag(sc, suf, k, col): return float(re.search(rf"diag {k}\s+dist ([\d.]+) span\s+angle\s+([\d.]+) deg", lg(sc, suf)).group(col))
def gap(xs, ys, kx, ky, cl):   # paired difference x[kx] - y[ky] pooled over scenes, clustered CI
    return cci(np.concatenate([np.array(x[kx]["raw"]) - np.array(y[ky]["raw"]) for x, y in zip(xs, ys)]), cl)
ID = {}                                                           # trace of every scored viewer-frame (viewer index mod 264), per scene and seating
if all(os.path.exists(f"{A}/real_{s}_B_sr0.json") for s in SC):
    L = ["\\begin{tabular}{llccccccc}\\toprule",
         " & & \\multicolumn{2}{c}{Per-viewer} & pinhole & \\multicolumn{4}{c}{fisheye anchors, $K=$} \\\\ \\cmidrule(lr){3-4}\\cmidrule(lr){6-9}",
         " & & pinhole & fisheye & $K{=}32$ & 8 & 16 & 32 & 64 \\\\ \\midrule"]
    for sr, lab, tg in (("0.15", "Seated", "S"), ("0", "Walking", "W")):
        a = [rl(s, f"_A_sr{sr}") for s in SC]; b = [rl(s, f"_B_sr{sr}") for s in SC]
        assert all(x["ids"] == y["ids"] for x, y in zip(a, b)); ID[sr] = [[v % 264 for _, v in y["ids"]] for y in b]; cl = np.concatenate(ID[sr])
        for f, fl in (("psnr", "mean"), ("p10", "worst 10\\,\\%")):
            v = [mean(a, "pvr", f), mean(b, "pvr", f), mean(a, "kmeans32", f)] + [mean(b, f"kmeans{k}", f) for k in (8, 16, 32, 64)]
            L.append(f"{lab if f == 'psnr' else ''} & {fl} & " + " & ".join(f"{x:.2f}" for x in v) + " \\\\")
        L.append("\\midrule" if tg == "S" else "\\bottomrule")
        num(f"r{tg}pvPin", mean(a, "pvr", "psnr")); num(f"r{tg}pvFish", mean(b, "pvr", "psnr")); num(f"r{tg}aPin", mean(a, "kmeans32", "psnr"))
        num(f"r{tg}pvPinP", mean(a, "pvr", "p10")); num(f"r{tg}pvFishP", mean(b, "pvr", "p10"))
        for k in (8, 16, 32, 64):
            num(f"r{tg}aF{k}", mean(b, f"kmeans{k}", "psnr")); num(f"r{tg}aF{k}P", mean(b, f"kmeans{k}", "p10"))
            m_, c_ = gap(a, b, "pvr", f"kmeans{k}", cl); num(f"r{tg}gapPin{k}", m_); num(f"r{tg}gapPin{k}ci", c_)
        # pinhole anchors with one anchor at each placing viewer (K = 256 > placing): same position as the per-viewer stream, centre-facing
        assert max(x["stats"]["placing"] for x in a) < 256
        m_, c_ = gap(a, a, "pvr", "kmeans256", cl); num(f"r{tg}gapPinN", m_, "{:.1f}"); num(f"r{tg}gapPinNci", c_, "{:.1f}")
        num(f"r{tg}angA", float(np.mean([diag(s, f"_A_sr{sr}", "kmeans256", 2) for s in SC])), "{:.0f}")   # viewer vs anchor look direction
        num(f"r{tg}angPv", float(np.mean([diag(s, f"_A_sr{sr}", "pvr", 2) for s in SC])), "{:.0f}")       # rotation within the round trip
        num(f"r{tg}place", float(np.mean([x["stats"]["placing"] for x in b])), "{:.0f}"); num(f"r{tg}elig", 100 * float(np.mean([x["stats"]["eligible"] for x in b])), "{:.0f}")
        num(f"r{tg}turn50", float(np.mean([x["stats"]["turn_deg_p50"] for x in b])), "{:.1f}"); num(f"r{tg}turn90", float(np.mean([x["stats"]["turn_deg_p90"] for x in b])), "{:.1f}")
        num(f"r{tg}n", len(a[0]["pvr"]["raw"]) * len(SC), "{:.0f}"); num(f"r{tg}clusters", len(set(cl.tolist())), "{:.0f}")
        clip = [float(c) for s in SC for c in re.findall(r"clipped (\d+) %", lg(s, f"_B_sr{sr}"))]
        num(f"r{tg}clipLo", min(clip), "{:.0f}"); num(f"r{tg}clipHi", max(clip), "{:.0f}")
        num(f"r{tg}renPlace64", float(np.mean([x["stats"]["placing"] for x in b])) / 64, "{:.1f}")   # placing viewers per anchor at K = 64
    num("rRenN64", 264 / 64, "{:.1f}")
    L.append("\\end{tabular}"); save("real", L)
    num("fishPixX", np.mean([x["stats"]["WA"] * x["stats"]["HA"] for x in b]) / np.mean([x["stats"]["WA"] * x["stats"]["HA"] for x in a]), "{:.1f}")
    num("rigM", a[0]["stats"]["RIG_M"], "{:.1f}"); num("driftCmLo", np.sqrt(8 / np.pi) * 0.01 * 100 * a[0]["stats"]["RIG_M"], "{:.1f}"); num("driftCmHi", np.sqrt(8 / np.pi) * 0.04 * 100 * a[0]["stats"]["RIG_M"], "{:.1f}")
    t = open(f"{A}/traces_stats.log", encoding="utf-8").read()
    x = re.search(r"(\d+) traces, (\d+) users, (\d+) scenes; mean length (\d+)", t); num("tN", float(x.group(1)), "{:.0f}"); num("tUsers", float(x.group(2)), "{:.0f}"); num("tLen", float(x.group(4)), "{:.0f}")
    x = re.search(r"translation.*p50 ([\d.]+)\s+p90 ([\d.]+)", t); num("tMove50", float(x.group(1)), "{:.1f}"); num("tMove90", float(x.group(2)), "{:.1f}")
    x = re.search(r"rotation.*p50 ([\d.]+)\s+p90 ([\d.]+)\s+p99 ([\d.]+)", t); num("tTurn50", float(x.group(1)), "{:.1f}"); num("tTurn90", float(x.group(2)), "{:.1f}"); num("tTurn99", float(x.group(3)), "{:.1f}")
    x = re.search(r"within 30 / 60 deg of the initial direction: (\d+) % / (\d+) %", t); num("tFace30", float(x.group(1)), "{:.0f}"); num("tFace60", float(x.group(2)), "{:.0f}")
# ---- coded real motion, seated, crf 28 (rates from 8-frame segments) and 1 s stream rates (rate_fish.py)
if all(os.path.exists(f"{A}/real_{s}_B_sr0.15_c28h.json") for s in SC):
    a = [rl(s, "_A_sr0.15_c28h") for s in SC]; b = [rl(s, "_B_sr0.15_c28h") for s in SC]
    # these runs predate the "ids" output; same code, seeds and seats as the uncoded seated runs, so the same viewers are scored (checked here)
    for s in SC: assert elig(s, "_A_sr0.15_c28h") == elig(s, "_B_sr0.15_c28h") == elig(s, "_B_sr0.15"), s
    cl = np.concatenate(ID["0.15"])
    rate = lambda rs, k: float(np.mean([sum(r["rates"][k]) for r in rs]))
    rows = [("Per-viewer, pinhole", a, "pvr", "$N$"), ("Per-viewer, fisheye", b, "pvr", "$N$"), ("Shared anchors, pinhole", a, "kmeans32", "32"),
            ("Shared anchors, fisheye", b, "kmeans32", "32"), ("", b, "kmeans64", "64")]
    L = ["\\begin{tabular}{lccccc}\\toprule", "Method & renders & mean & worst 10\\,\\% & Mb/s \\\\ \\midrule"]
    for lab, rs, k, rn in rows:
        L.append(f"{lab} & {rn} & {mean(rs, k, 'psnr'):.2f} & {mean(rs, k, 'p10'):.2f} & {rate(rs, k):.2f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]; save("realc", L)
    for tg, rs, k in (("PvPin", a, "pvr"), ("PvFish", b, "pvr"), ("APin", a, "kmeans32"), ("AF32", b, "kmeans32"), ("AF64", b, "kmeans64")):
        num(f"c{tg}", mean(rs, k, "psnr")); num(f"c{tg}P", mean(rs, k, "p10")); num(f"c{tg}R", rate(rs, k))
    m_, c_ = gap(a, b, "pvr", "kmeans32", cl); num("cGap32", m_); num("cGap32ci", c_)
    m_, c_ = gap(a, b, "pvr", "kmeans64", cl); num("cGap64", m_); num("cGap64ci", c_)
    num("cRateX", rate(b, "kmeans32") / rate(a, "pvr"), "{:.1f}")
    f0 = [rl(s, "_A_sr0.15_c28") for s in SC]; num("cPvPinFull", mean(f0, "pvr", "psnr")); num("cPvPinFullR", rate(f0, "pvr"))
    rp = [json.load(open(f"{A}/rate_pin_h_{s}.json"))["crf28"]["total"] for s in SC]; rf = [json.load(open(f"{A}/rate_fish_h_{s}.json"))["crf28"]["total"] for s in SC]
    num("ratePinLo", min(rp)); num("ratePinHi", max(rp)); num("rateFishLo", min(rf)); num("rateFishHi", max(rf))
    num("rateFishX", float(np.mean(rf) / np.mean(rp)), "{:.1f}")
    d = [json.load(open(f"{A}/rate_fish_h_{s}.json"))["crf28"] for s in SC]; num("rateFishDepth", 100 * float(np.mean([x["depth"] / x["total"] for x in d])), "{:.0f}")
# spinach, 1056 viewers (REUSE=4), seated
if os.path.exists(f"{A}/real_cook_spinach_B_n1k.json"):
    num("spA32", rl("cook_spinach", "_B_sr0.15")["kmeans32"]["psnr"])   # the same scene with N = 264
    pz = rl("cook_spinach", "_pose_sr0.15"); cz = [v % 264 for _, v in pz["ids"]]   # pinhole anchors from k-means on position + facing direction
    for k in (64, 256): m_, c_ = gap([pz], [pz], "pvr", f"pose{k}_l1", cz); num(f"poseGap{k}", m_, "{:.1f}")
    x = rl("cook_spinach", "_B_n1k"); num("nkPlace", x["stats"]["placing"], "{:.0f}"); num("nkA32", x["kmeans32"]["psnr"]); num("nkA32P", x["kmeans32"]["p10"])
    y = rl("cook_spinach", "_A_n1k"); num("nkPvPin", y["pvr"]["psnr"]); num("nkPvPinP", y["pvr"]["p10"])
    num("nkRenX", 1056 / 32, "{:.0f}"); num("nkRenPlace", x["stats"]["placing"] / 32, "{:.0f}")   # renders saved vs all viewers / vs viewers facing the stage
    h = rl("cook_spinach", "_B_n1k_c28"); hh = rl("cook_spinach", "_B_n1k_c28h"); hp = rl("cook_spinach", "_A_n1k_c28h")
    num("dhFull", h["kmeans32"]["psnr"]); num("dhHalf", hh["kmeans32"]["psnr"]); num("dhRfull", h["rates"]["kmeans32"][1]); num("dhRhalf", hh["rates"]["kmeans32"][1])
    assert hp["ids"] == hh["ids"]; m_, c_ = gap([hp], [hh], "pvr", "kmeans32", [v % 264 for _, v in hh["ids"]])
    num("nkcPv", hp["pvr"]["psnr"]); num("nkcA32", hh["kmeans32"]["psnr"]); num("nkcGap32", m_, "{:.1f}"); num("nkcGap32ci", c_, "{:.1f}")
    num("nkcPvP", hp["pvr"]["p10"]); num("nkcA32P", hh["kmeans32"]["p10"])
    s4 = rl("cook_spinach", "_B_n1k_s1.4"); num("s14A32", s4["kmeans32"]["psnr"]); num("s14A32P", s4["kmeans32"]["p10"]); num("s14Pv", s4["pvr"]["psnr"])
    num("s14W", s4["stats"]["WA"], "{:.0f}"); num("s14H", s4["stats"]["HA"], "{:.0f}")
# ---- warp under pure rotation (rotcheck.py, cook_spinach, frame 100)
rc = {c: json.load(open(f"{A}/rotcheck_cook_spinach_{c}.json")) for c in ("mg192", "fish")}
num("rotMG", rc["mg192"]["MG"], "{:.0f}"); num("rotPin30", rc["mg192"]["yaw30"]["psnr"], "{:.1f}"); num("rotFish30", rc["fish"]["yaw30"]["psnr"], "{:.1f}")
num("rotPin0", rc["mg192"]["yaw0"]["psnr"], "{:.1f}"); num("rotFish0", rc["fish"]["yaw0"]["psnr"], "{:.1f}")

# ---- blending the 2 nearest anchors vs the nearest one (codec2.py side probe, cook_spinach, crf 28, drift 2 %)
b2 = {**json.load(open(f"{A}/codec2_cook_spinach_N64.json")), **json.load(open(f"{A}/codec2_cook_spinach_N64_k32.json"))}
b1 = json.load(open(f"{A}/codec2_cook_spinach_N64_v1.json"))
bk = [f"a{k}/crf28/d0.02" for k in (16, 32)]
bg = [b2[k]["psnr"] - b1[k]["psnr"] for k in bk]; bx = [b2[k]["mbps_rx"] / b1[k]["mbps_rx"] for k in bk]
assert all(1.9 < x < 2.1 for x in bx)   # 2 streams per viewer instead of 1
num("blendGainLo", min(bg), "{:.1f}"); num("blendGainHi", max(bg), "{:.1f}"); num("blendRateX", float(np.mean(bx)), "{:.1f}")

# names contain digits, so they are defined via \csname and used in the text as \N{name}
open(f"{G}/numbers.tex", "w").write("\\newcommand{\\N}[1]{\\csname num@#1\\endcsname}\n" + "".join(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{v}}}\n" for k, v in NUM.items()))
json.dump(NUM, open(f"{G}/numbers.json", "w"), indent=1)
print(json.dumps(NUM, indent=0))
