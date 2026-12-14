# Coded real-motion test, 5 scenes, N = 264, seated: A per-viewer pinhole (+ pinhole anchors), B per-viewer fisheye + fisheye anchors (half-res depth).
FISH=0 MG=64 EDGE_TOL=1 STALE=0 SEAT_R=0.15 KS=32 CODE=28 SUF=_A_sr0.15_c28 bash run_real.sh
FISH=170 FISHV=140 EDGE_TOL=1 STALE=0 SEAT_R=0.15 KS=32,64 CODE=28 DHALF=1 SUF=_B_sr0.15_c28h bash run_real.sh
