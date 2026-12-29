D=$(cd "$(dirname "$0")/../../../.." && pwd); S=/private/tmp/claude-502/s/636559343959/scratchpad/calib; P=$D/Multiaxis_ECI/.venv/bin/python; ND=${ND:-24}; W=${W:-6}
C2=share-mode:0.6/0.2,share-mode:0.8/0.4,share-mode:0.9/0.5,share-flat:0.5+scale-relbench:0.35,share-mode:0.6+scale-relbench:0.2,share-mode:0.6+scale-relbench:0.35,share-mode:0.8+scale-relbench:0.2,share-mode:0.8+scale-relbench:0.35,share-mode:0.6+scale-release:0.2,share-mode:0.8+scale-release:0.2,share-mode:0.6+scale-own:0.5,share-mode:0.6+scale-own:0.8,share-mode:0.8+scale-own:0.5,share-mode:0.8+scale-own:0.8
C1=scale-score:0.2,scale-relbench:0.2,scale-relbench:0.35,scale-model:0.2,scale-release:0.2,accident:0.01,items-all:2,items-averaged:2,share-flat:0.3,share-flat:0.5,share-flat:0.7,share-mode:0.4,share-mode:0.6,share-mode:0.8,share-smooth:0.6,share-smooth:0.9,$C2
C4=$C1,gamma:0.65,gamma:0.8
k1() { cd $D/Multiaxis_ECI-calib; COMBO=$C1 PYTHONPATH=$PWD/2_model ISM=256 $P $S/noise_alts4.py $1 $2 $ND $S/$3.npz $W 2>&1 | tail -1; }
k4() { cd $D/Multiaxis_ECI-cmp1202; COMBO=$C4 PYTHONPATH=$PWD/2_model ISM=${M4:-256} $P $S/noise_alts4.py $D/Multiaxis_ECI/5_outputs/data20261202/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc $1 $ND $S/$2.npz $W 2>&1 | tail -1; }
G=5_outputs/data20261215/mirt_lineageprior_lineagebm_floorcens_noisegamma_k1/trace_mirt_k1_lineageprior_lineagebm_floorcens_noisegamma.nc
R=$S/gsall/mirt_lineageprior_lineagebm_floorcens_noisegamma_gammashare_k1/trace_mirt_k1_lineageprior_lineagebm_floorcens_noisegamma_gammashare.nc
for j in $1; do case $j in gs*) k1 $R ${j#gs} n4_gs_${j#gs};; g*) k1 $G ${j#g} n4_g_${j#g};; k*) k4 ${j#k} n4_k4_${j#k};; esac; done; echo ALLDONE
