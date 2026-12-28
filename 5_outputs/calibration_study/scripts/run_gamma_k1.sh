#!/bin/bash
# K=1 with the shared noise but without gamma: wait for the trace, then read its chains as w_ar was (noise_alts8, share-ar:own)
D=$(cd "$(dirname "$0")/../../../.." && pwd); S=/private/tmp/claude-502/s/636559343959/scratchpad/calib; P=$D/Multiaxis_ECI/.venv/bin/python
until grep -q "k1 effshare_nogamma exit" $D/traces_backup/calib_20261221.log; do sleep 10; done
cd $D/Multiaxis_ECI-calib; export PYTHONPATH=$PWD/2_model ISM=256 COMBO=share-ar:own VECLIB_MAXIMUM_THREADS=1
T=$(ls 5_outputs/data20261215/mirt_lineageprior_lineagebm_floorcens_effshare_k1/trace*.nc)
for c in 0 1 2 3; do $P -W ignore $S/noise_alts8.py $T $c 40 $S/w_ng_$c.npz 2 2>&1 | tail -1 & done; wait
$P $S/fit_read.py "gamma+rho=share-ar:own@w_ar_0,w_ar_1,w_ar_2,w_ar_3" "rho only=share-ar:own@w_ng_0,w_ng_1,w_ng_2,w_ng_3" "gamma only=none@w_g_0,w_g_1,w_g_2,w_g_3"
echo NGDONE
