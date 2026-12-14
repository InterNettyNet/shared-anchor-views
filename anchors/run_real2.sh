# N = 1056 (traces reused 4x), seated; uncoded and coded (crf 28); fisheye depth full / half resolution; fisheye at 1.4x
for sc in ${SCENES:-cook_spinach}; do
  SCENES=$sc REUSE=4 FISH=0 MG=64 EDGE_TOL=1 STALE=0 SEAT_R=0.15 KS=32 SUF=_A_n1k bash run_real.sh
  SCENES=$sc REUSE=4 FISH=170 FISHV=140 EDGE_TOL=1 STALE=0 SEAT_R=0.15 KS=16,32,64 SUF=_B_n1k bash run_real.sh
  SCENES=$sc REUSE=4 FISH=170 FISHV=140 FISHS=1.4 EDGE_TOL=1 STALE=0 SEAT_R=0.15 KS=32 SUF=_B_n1k_s1.4 bash run_real.sh
  SCENES=$sc REUSE=4 FISH=0 MG=64 EDGE_TOL=1 STALE=0 SEAT_R=0.15 KS=32 CODE=28 DHALF=1 SUF=_A_n1k_c28h bash run_real.sh
  SCENES=$sc REUSE=4 FISH=170 FISHV=140 EDGE_TOL=1 STALE=0 SEAT_R=0.15 KS=32 CODE=28 SUF=_B_n1k_c28 bash run_real.sh
  SCENES=$sc REUSE=4 FISH=170 FISHV=140 EDGE_TOL=1 STALE=0 SEAT_R=0.15 KS=32 CODE=28 DHALF=1 SUF=_B_n1k_c28h bash run_real.sh
done
