"""Is one state another with axes 2-4 permuted for a block of benchmarks and models?"""
import numpy as np, pandas as pd, pickle, itertools
O="/private/tmp/claude-502/s/636559343959/scratchpad/conv_method/"
Z=np.load(O+"core.npz"); ok=np.array([c for c in range(50) if c!=24]); bench=Z["bench"]; A=Z["A"][ok]; lab=np.load(O+"lab.npy"); th=np.load(O+"theta5.npy")[ok]; l5=lab[:,::5]
D=pickle.load(open(O+"data.pkl","rb")); bi,mi,y=D["bi"],D["mi"],D["y"]; L=D["lin"]; models=D["ml"].sort_values("model_idx")["model"].to_numpy()
date=np.full(len(models),np.nan)
nd=pd.to_datetime(pd.Series(L["node_date"])) if L["node_date"].dtype.kind in "OMU" else pd.Series(L["node_date"]); print("node_date dtype",L["node_date"].dtype,L["node_date"][:3])
sa=np.sqrt(np.mean([A[lab==s].var(0) for s in range(3)],0)); st=np.sqrt(np.mean([th[l5==s].var(0) for s in range(3)],0))
Am=np.array([A[lab==s].mean(0) for s in range(3)]); Tm=np.array([th[l5==s].mean(0) for s in range(3)])
nm=np.bincount(mi,minlength=len(models)); nb=np.bincount(bi)
P=[(0,1,2,3),(0,2,1,3),(0,1,3,2),(0,3,2,1),(0,2,3,1),(0,3,1,2)]; nmP={(0,1,2,3):"identity",(0,2,1,3):"swap 2-3",(0,1,3,2):"swap 3-4",(0,3,2,1):"swap 2-4",(0,2,3,1):"cycle a",(0,3,1,2):"cycle b"}
for a,b in ((0,1),(1,2),(0,2)):
    ea=np.array([(((Am[a][:,p]-Am[b])/sa)**2).sum(1) for p in P]).T; et=np.array([(((Tm[a][:,p]-Tm[b])/st)**2).sum(1) for p in P]).T
    mv=ea[:,0]>2; print(f"\nstate {a}->{b}: {mv.sum()} benchmarks move by > sqrt(2) sd in all; squared shift explained by one permutation of the moving block:",{nmP[p]:round(1-ea[mv][:,j].sum()/ea[mv][:,0].sum(),2) for j,p in enumerate(P)})
    print("  movers",[(bench[i][:20],round(float(ea[i,0]),1),nmP[P[ea[i].argmin()]]) for i in np.argsort(-ea[:,0])[:16]])
    mt=et[:,0]>1; print(f"  {mt.sum()} models move by > 1 sd in all; explained:",{nmP[p]:round(1-et[mt][:,j].sum()/et[mt][:,0].sum(),2) for j,p in enumerate(P)})
    i=np.argsort(-et[:,0])[:12]; print("  models",[(models[j][:22],int(nm[j]),round(float(et[j,0]),1),nmP[P[et[j].argmin()]]) for j in i])
Q=((Am[0]-Am[1])/sa)**2; W=((Am[0]-Am[2])/sa)**2; R=((Am[1]-Am[2])/sa)**2; s=(Q+W+R).sum(1); o=np.argsort(-s)
TT=((Tm[0]-Tm[1])/st)**2+((Tm[0]-Tm[2])/st)**2+((Tm[1]-Tm[2])/st)**2; tm=TT.sum(1)
print("\nshare of the whole between-state shift carried by the top 8/15/30 benchmarks",[round(float(s[o[:n]].sum()/s.sum()),2) for n in (8,15,30)],"and top 50/100/200 models",[round(float(np.sort(tm)[::-1][:n].sum()/tm.sum()),2) for n in (50,100,200)])
old=o[:15]; print("block benchmarks",[(bench[i],int(nb[i])) for i in old])
isold=np.isin(bi,old[:10]); mo=np.unique(mi[isold]); print("models scored on the first ten:",len(mo)); 
new=[i for i in range(102) if s[i]<1.0]; print(len(new),"benchmarks hardly move; models scored both on the block (10) and on these:",len(set(mo)&set(np.unique(mi[np.isin(bi,new)]))),"; scores of block models on non-block benchmarks by benchmark:")
rest=np.isin(mi,mo)&~isold; c=pd.Series(bench[bi[rest]]).value_counts(); print(c.head(15).to_dict(),"total",rest.sum())
np.savez(O+"block.npz",s=s,tm=tm,o=o)
