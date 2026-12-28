D=$(cd "$(dirname "$0")/../../../.." && pwd); S=/private/tmp/claude-502/s/636559343959/scratchpad/calib; P=$D/Multiaxis_ECI/.venv/bin/python
cd $D/Multiaxis_ECI-cmp1202; export PYTHONPATH=$PWD/2_model
for c in 0 14; do ISM=512 $P $S/share_forms.py $D/Multiaxis_ECI/5_outputs/data20261202/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc $c 40 $S/sf_k4_$c.npz 9 2>&1 | tail -1; done
cd $D/Multiaxis_ECI-calib; export PYTHONPATH=$PWD/2_model
G=5_outputs/data20261215/mirt_lineageprior_lineagebm_floorcens_noisegamma_k1/trace_mirt_k1_lineageprior_lineagebm_floorcens_noisegamma.nc
R=$S/gsall/mirt_lineageprior_lineagebm_floorcens_noisegamma_gammashare_k1/trace_mirt_k1_lineageprior_lineagebm_floorcens_noisegamma_gammashare.nc
$P $S/share_forms.py $G 2 50 $S/sf_g_2.npz 9 2>&1 | tail -1; $P $S/share_forms.py $R 2 50 $S/sf_gs_2.npz 9 2>&1 | tail -1
echo ALLDONE
