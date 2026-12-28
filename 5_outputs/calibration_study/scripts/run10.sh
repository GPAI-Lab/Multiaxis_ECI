# run10.sh TAG k1|k4 CHAIN DRAWS WORKERS COMBO : one npz per (tag, model, chain); LAW / OFFRHO / GAMMA from the environment
S="$(cd "$(dirname "$0")" && pwd)"; D="$(cd "$S/../../../.." && pwd)"
if [ $2 = k1 ]; then cd $D/Multiaxis_ECI-calib; T=$(ls $PWD/5_outputs/data20261215/mirt_lineageprior_lineagebm_floorcens_effshare_k1/trace*.nc); else cd $D/Multiaxis_ECI-cmp1202; T=$(ls $PWD/5_outputs/data20261202/*_noisegamma_effshare/trace*.nc); fi
export PYTHONPATH=$PWD/2_model ISM=${ISM:-256} COMBO=$6; $D/Multiaxis_ECI/.venv/bin/python -W ignore $S/noise_alts11.py $T $3 $4 $S/v_$1_$2_$3.npz $5 2>&1 | grep "^v_\|Error\|error\|line "
