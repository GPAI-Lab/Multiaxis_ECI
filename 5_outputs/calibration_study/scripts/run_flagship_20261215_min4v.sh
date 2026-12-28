#!/bin/zsh
# 2026-12-27 (user: "Oui, teste-la"): does NOISE_MIN_4V = 4e-2 instead of 4e-4 (models/mirt.py) keep chain 24
# of the K=4 flagship out of the ARC-AGI fault? The two attempts of run_flagship_20261215_fix24.sh again,
# same code, starts and seeds; only the constant differs. A test of the correction for the next refit,
# not a 50th chain: the other 49 have the old constant.
# Rule fixed before the results: the correction is enough if both chains reach the 49's log density
# (about -24,890) and keep accepting their moves (above 0.6) once the warm-up is over.
caffeinate -i -s -w $$ &
P=${P:?set P to the folder holding Multiaxis_ECI and traces_backup}
B=$P/traces_backup; R=$B/flagship_20261215_min4v; PY=$P/Multiaxis_ECI/.venv/bin/python
T=$P/Multiaxis_ECI/5_outputs/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc
LOG=$B/flagship_20261215_min4v.log
export MBF_ROOT=$P/Model_Benchmark_forecasting
pids=()
run() { k=$1; shift; ( cd $R/$k; echo "$k begins $(date)" >> $LOG
  PYTHONPATH=$R/$k/2_model $PY 3_fit/fit.py --K 4 --lineage-prior --lineage-bm --chains 1 --draws 500 --tune 2000 --skip-baseline "$@" > fit.log 2>&1
  echo "$k exit $? $(date)" >> $LOG ) & pids+=($!); }
run restart --seed 64 --init-from $T --init-chain 24
sleep 15
run fresh --seed 49
wait $pids
echo "all done $(date)" >> $LOG
