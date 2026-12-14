# pass A: per-viewer pinhole streams (margin 64) and pinhole anchors (K = 256 exceeds the placing viewers: one anchor at each);
# pass B: shared fisheye anchors. Same viewers and seeds -> paired by position in raw.
for sr in ${SRS:-0.15 0}; do
  FISH=0 MG=64 EDGE_TOL=1 STALE=0 SEAT_R=$sr KS=${KSA:-8,16,32,64,256} SUF=_A_sr$sr bash run_real.sh
  FISH=${FISHW:-170} FISHV=${FISHV:-140} EDGE_TOL=1 STALE=0 SEAT_R=$sr KS=${KS:-8,16,32,64} SUF=_B_sr$sr bash run_real.sh
done
# pose-clustered pinhole anchors (k-means on position + look direction), cook_spinach, seated
SCENES=cook_spinach FISH=0 MG=64 EDGE_TOL=1 STALE=0 SEAT_R=0.15 KS=32,64,256 LAMS=1 SUF=_pose_sr0.15 bash run_real.sh
