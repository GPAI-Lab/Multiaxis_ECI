"""Thinned, axis-aligned draws of the flagship (every 20th saved draw, chain 24 left out) -> draws.npz"""
import h5py, numpy as np, pandas as pd, itertools
R='../'
T=R+'traces_backup/flagship_20261215_50chains.nc'; F=R+'Multiaxis_ECI/5_outputs/data20261215/mirt_lineageprior_lineagebm/'
f=h5py.File(T); p=f['posterior']; ch=[c for c in range(50) if c!=24]; dr=slice(0,1000,20)
bench=[x.decode() if isinstance(x,bytes) else str(x) for x in p['bench'][:]]; model=[x.decode() if isinstance(x,bytes) else str(x) for x in p['model'][:]]
a=pd.read_csv(F+'mirt_loadings.csv').pivot(index='benchmark',columns='axis',values='loading_median').loc[bench].values
PM=np.array(list(itertools.permutations(range(4)))); z=lambda x:(x-x.mean(-2,keepdims=True))/x.std(-2,keepdims=True)
A=[];TH=[];D=[];C=[];ED=[]; oth={k:[] for k in ('phi_b','sigma_b','ceiling_d','lin_drift','effort_m','noise_tau','noise_rho')}
for c in ch:
    Ac=p['A'][c][dr]; th=p['theta'][c][dr]; ed=p['effort_dir'][c][dr]; dri=p['lin_drift'][c][dr]
    r=np.einsum('sbi,bj->sij',z(Ac),z(a))/len(bench)
    s=np.stack([r[:,q,range(4)].mean(-1) for q in PM],-1); best=PM[s.argmax(-1)]
    ix=np.arange(len(Ac))
    A.append(np.stack([Ac[i][:,best[i]] for i in ix])); TH.append(np.stack([th[i][:,best[i]] for i in ix])); ED.append(np.stack([ed[i][best[i]] for i in ix]))
    oth['lin_drift'].append(np.stack([dri[i][best[i]] for i in ix]))
    D.append(p['D'][c][dr]); C+= [c]*len(Ac)
    for k in oth:
        if k!='lin_drift': oth[k].append(p[k][c][dr])
o={k:np.concatenate(v) for k,v in oth.items()}
np.savez('draws.npz',A=np.concatenate(A),theta=np.concatenate(TH),D=np.concatenate(D),chain=np.array(C),bench=np.array(bench),model=np.array(model),effort_dir=np.concatenate(ED),effort_level=np.array([x.decode() if isinstance(x,bytes) else str(x) for x in p['effort_level'][:]]),**o)
t=np.concatenate(TH).mean(0); m=pd.read_csv(F+'mirt_factor_scores.csv').set_index('model').loc[model].iloc[:,:4].values
print([np.corrcoef(t[:,k],m[:,k])[0,1].round(4) for k in range(4)], np.abs(t-m).max(0))
