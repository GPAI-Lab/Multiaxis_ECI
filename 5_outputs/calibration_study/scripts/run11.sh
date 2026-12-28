# run11.sh OUT TRACE CHAIN DRAWS WORKERS COMBO (cwd = Multiaxis_ECI-calib)
S=/private/tmp/claude-502/s/636559343959/scratchpad/calib; cd "$(cd "$(dirname "$0")/../../../.." && pwd)/Multiaxis_ECI-calib"
export PYTHONPATH=$PWD/2_model ISM=256 COMBO=$6; ../Multiaxis_ECI/.venv/bin/python -W ignore $S/noise_alts11.py $2 $3 $4 $S/$1.npz $5 2>&1 | grep "npz\|Error\|error\|line "
