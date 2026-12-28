# run_gam.sh TAG CWD TRACE CHAIN RHO GAMMAS : one npz per gamma ("own" = the trace's)
S=/private/tmp/claude-502/s/636559343959/scratchpad/calib; D=$(cd "$(dirname "$0")/../../../.." && pwd)
cd $D/$2; export PYTHONPATH=$PWD/2_model ISM=256 COMBO=share-ar:$5
for g in $6; do [ $g = own ] && unset GAMMA || export GAMMA=$g; $D/Multiaxis_ECI/.venv/bin/python -W ignore $S/noise_alts9.py $3 $4 40 $S/y_$1_$4_$g.npz 2 2>&1 | grep "^y_\|Error"; done
