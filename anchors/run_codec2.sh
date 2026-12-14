S=${ROOT:?set ROOT to this repo}
cd "${GSCODE:-$S/realvideo}"
for sc in ${SCENES:-cook_spinach flame_steak cut_roasted_beef sear_steak coffee_martini}; do
  OUT=$S/anchors/out DATA=${DATA:-$S/realvideo/data} RUNS=${RUNS:-$S/runs} MVDS=n3dv/$sc ${PY:-python} -I -u $S/anchors/codec2.py stream_n3dv_${sc}_s4_dens 64 2>&1 | grep --line-buffered -v -i warning | grep --line-buffered -v "def gt" > $S/anchors/out/codec2_${sc}${SUF}.log
done
