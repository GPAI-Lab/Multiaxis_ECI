D=$(cd "$(dirname "$0")/../../../.." && pwd); S=/private/tmp/claude-502/s/636559343959/scratchpad/calib; P=$D/Multiaxis_ECI/.venv/bin/python; ND=${ND:-24}; W=${W:-6}
C2=none
C1=$LIST
C4=$LIST
k1() { cd $D/Multiaxis_ECI-calib; COMBO=$C1 PYTHONPATH=$PWD/2_model ISM=256 $P $S/noise_alts6.py $1 $2 $ND $S/$3.npz $W 2>&1 | tail -1; }
k4() { cd $D/Multiaxis_ECI-cmp1202; COMBO=$C4 PYTHONPATH=$PWD/2_model ISM=${M4:-256} $P $S/noise_alts6.py $D/Multiaxis_ECI/5_outputs/data20261202/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc $1 $ND $S/$2.npz $W 2>&1 | tail -1; }
G=5_outputs/data20261215/mirt_lineageprior_lineagebm_floorcens_noisegamma_k1/trace_mirt_k1_lineageprior_lineagebm_floorcens_noisegamma.nc
R=$S/gsall/mirt_lineageprior_lineagebm_floorcens_noisegamma_gammashare_k1/trace_mirt_k1_lineageprior_lineagebm_floorcens_noisegamma_gammashare.nc
for j in $1; do case $j in gs*) k1 $R ${j#gs} ${T:-n5}_gs_${j#gs};; g*) k1 $G ${j#g} ${T:-n5}_g_${j#g};; k*) k4 ${j#k} ${T:-n5}_k4_${j#k};; esac; done; echo ALLDONE
