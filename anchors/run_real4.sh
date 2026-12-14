# Fairness check: half-resolution depth for the pinhole streams too (coded real motion) + 1 s rates with half-res depth for both.
S=${ROOT:?set ROOT to this repo}
for sc in cook_spinach flame_steak cut_roasted_beef sear_steak coffee_martini; do
  for f in "FISH=0 MG=64" "FISH=170 FISHV=140"; do
    (cd "${GSCODE:-$S/realvideo}" && env $f EDGE_TOL=1 DHALF=1 OUT=$S/anchors/out DATA=${DATA:-$S/realvideo/data} RUNS=${RUNS:-$S/runs} MVDS=n3dv/$sc ${PY:-python} -I -u $S/anchors/rate_fish.py stream_n3dv_${sc}_s4_dens 2>&1 | grep "crf 28")
  done
done
FISH=0 MG=64 EDGE_TOL=1 STALE=0 SEAT_R=0.15 KS=32 CODE=28 DHALF=1 SUF=_A_sr0.15_c28h bash run_real.sh
