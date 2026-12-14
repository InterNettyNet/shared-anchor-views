S=${ROOT:?set ROOT to this repo}
cd "${GSCODE:-$S/realvideo}"
for sc in cook_spinach flame_steak cut_roasted_beef sear_steak coffee_martini; do
  OUT=$S/anchors/out DATA=${DATA:-$S/realvideo/data} RUNS=${RUNS:-$S/runs} MVDS=n3dv/$sc ${PY:-python} -I -u $S/anchors/scale.py stream_n3dv_${sc}_s4_dens 2>&1 | grep -v -i warning | grep -v "def gt" > $S/anchors/out/scale_${sc}.log
done
