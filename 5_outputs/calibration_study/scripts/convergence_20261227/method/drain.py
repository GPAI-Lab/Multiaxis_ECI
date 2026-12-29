import numpy as np, xarray as xr, itertools, glob
O="/private/tmp/claude-502/s/636559343959/scratchpad/conv_method/"; lab=np.load(O+"lab.npy"); Z=np.load(O+"core.npz"); ok=[c for c in range(50) if c!=24]; bench=list(Z["bench"]); A=Z["A"][ok].astype(float)
maj=lambda x: np.array([np.bincount(l,minlength=3).argmax() for l in x]); a,b=maj(lab[:,:100]),maj(lab[:,-100:]); C=np.zeros((3,3),int); np.add.at(C,(a,b),1); print("state in the first 200 kept iterations (rows) -> last 200 (columns)\n",C)
# time-reversibility: long-run flow in and out of state 2, block majority of 100 draws
m=np.array([[np.bincount(l[i:i+100],minlength=3).argmax() for i in range(0,1000,100)] for l in lab]); I=((m[:,1:]==2)&(m[:,:-1]!=2)).sum(); E=((m[:,1:]!=2)&(m[:,:-1]==2)).sum(); print("blocks of 200 iterations: entries into state 2",I,"exits",E,"| state 0 entries",((m[:,1:]==0)&(m[:,:-1]!=0)).sum(),"exits",((m[:,1:]!=0)&(m[:,:-1]==0)).sum()); print("share of chains in state 2 by block",(m==2).mean(0).round(2))
from math import comb; n=I+E; print("binomial two-sided p for entries = exits",round(min(1,2*sum(comb(n,k) for k in range(0,min(I,E)+1))/2**n),3))
L=xr.open_dataset("../traces_backup/flagship_20261215_50chains.nc",group="log_likelihood")["obs"].isel(draw=slice(0,None,10)); ll=L.sum([d for d in L.dims if d not in("chain","draw")]).values[ok]; l10=lab[:,::10]
print("total log-likelihood by state",[(round(float(ll[l10==s].mean()),1),"chain-level sd",round(float(np.std([ll[c][l10[c]==s].mean() for c in range(49) if (l10[c]==s).sum()>10])),1)) for s in range(3)])
# D/A test chains: nearest state on the block's standardized loadings
bl=[bench.index(x) for x in ("TriviaQA","GSM8K","OpenBookQA","HellaSwag","WinoGrande","ARC AI2","PIQA")]; mu=np.array([A[lab==s].mean(0)[bl] for s in range(3)]); sd=np.sqrt(np.mean([A[lab==s].var(0)[bl] for s in range(3)],0)); ref=A.mean((0,1)); PM=np.array(list(itertools.permutations(range(4))))
near=lambda x:(((x[...,None,:,:]-mu)/sd)**2).sum((-1,-2)).argmin(-1)
print("check on the 49: agreement with the labels",round(float((near(A[:,::10][:,:,bl])==l10).mean()),3))
z=lambda q:(np.sqrt(q)-np.sqrt(q).mean(-2,keepdims=True))/np.sqrt(q).std(-2,keepdims=True)
for f in sorted(glob.glob("../traces_backup/flagship_20261215_DAtest/start*/**/trace_mirt_k4*.nc",recursive=True)):
    p=xr.open_dataset(f,group="posterior")["A"]; assert [str(x) for x in p["bench"].values]==bench; x=p.transpose("chain","draw","bench","latent").isel(draw=slice(0,None,10)).values.astype(float); c=np.einsum("cdbi,bj->cdij",z(x),z(ref))/102; q=PM[np.stack([c[...,u,range(4)].sum(-1) for u in PM],-1).argmax(-1)]; x=np.take_along_axis(x,q[:,:,None,:],3); n=near(x[:,:,bl]); print(f.split("DAtest/")[1][:6],[np.bincount(k,minlength=3).tolist() for k in n],"first/second half",[[np.bincount(k[:50],minlength=3).tolist(),np.bincount(k[50:],minlength=3).tolist()] for k in n])
