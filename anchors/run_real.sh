S=${ROOT:?set ROOT to this repo}
cd "${GSCODE:-$S/realvideo}"
for sc in ${SCENES:-cook_spinach flame_steak cut_roasted_beef sear_steak coffee_martini}; do
  TRACES=${TRACES:?set TRACES to the EyeNavGS Rutgers dataset folder} OUT=$S/anchors/out DATA=${DATA:-$S/realvideo/data} RUNS=${RUNS:-$S/runs} MVDS=n3dv/$sc ${PY:-python} -I -u $S/anchors/real.py stream_n3dv_${sc}_s4_dens 2>&1 | grep -v -i warning | grep -v "def gt" > $S/anchors/out/real_${sc}${SUF}.log
done
