# Pure-rotation warp check (rotcheck.py), cook_spinach: pinhole anchors with a 64 / 192 px margin, fisheye anchor 170 x 140 deg.
S=${ROOT:?set ROOT to this repo}
cd "${GSCODE:-$S/realvideo}"
for cfg in "FISH=0 MG=64 SUF=_mg64" "FISH=0 MG=192 SUF=_mg192" "FISH=170 FISHV=140 SUF=_fish"; do
  env $cfg EDGE_TOL=1 OUT=$S/anchors/out DATA=${DATA:-$S/realvideo/data} RUNS=${RUNS:-$S/runs} MVDS=n3dv/cook_spinach ${PY:-python} -I -u $S/anchors/rotcheck.py stream_n3dv_cook_spinach_s4_dens 2>&1 | grep -v -i warning | grep -v "def gt" > $S/anchors/out/rotcheck_cook_spinach_${cfg##*SUF=_}.log
done
