"""Markov state model of the three states: relaxation time, stationary weights, start vs end, sampler cost against switching."""
import numpy as np, pandas as pd
O="/private/tmp/claude-502/s/636559343959/scratchpad/conv_method/"
lab=np.load(O+"lab.npy"); st=pd.read_csv(O+"stats.csv",index_col=0).drop(index=24)
def T(l,cs):
    C=np.zeros((3,3)); 
    for c in cs: np.add.at(C,(lab[c,:-l].ravel(),lab[c,l:].ravel()),1)
    return C/C.sum(1,keepdims=True)
def ts(P,l): w=np.sort(np.abs(np.linalg.eigvals(P)))[::-1]; return [round(float(-2*l/np.log(w[i]))) for i in (1,2)]
def stat(P): w,V=np.linalg.eig(P.T); v=np.real(V[:,np.argmax(np.real(w))]); return v/v.sum()
for l in (1,10,50,100,200,400): print("lag",2*l,"iterations: relaxation times (iterations)",ts(T(l,range(49)),l),"stationary weights",stat(T(l,range(49))).round(3))
rng=np.random.default_rng(0); b=[]; w=[]
for _ in range(300):
    cs=rng.integers(0,49,49); P=T(100,cs); b.append(ts(P,100)); w.append(stat(P))
print("bootstrap over chains, lag 200: slow time",np.nanquantile(np.array(b)[:,0],[.05,.5,.95]),"second",np.nanquantile(np.array(b)[:,1],[.05,.5,.95]),"weights 5-95%",np.quantile(np.array(w),[.05,.95],axis=0).round(2).tolist())
occ=np.array([[(lab[:,a:a+200]==s).mean() for s in range(3)] for a in range(0,1000,200)]); print("occupancy by 400-iteration block of the kept draws",occ.round(2).tolist())
print("first kept draw",np.bincount(lab[:,0],minlength=3),"last",np.bincount(lab[:,-1],minlength=3))
for i in range(5): print("seed",44+i,"occupancy",[round(float((lab[[c for c in range(49) if (c if c<24 else c+1)//10==i]]==s).mean()),2) for s in range(3)])
sw=(np.diff(lab,axis=1)!=0).sum(1); 
from scipy.stats import spearmanr
for v in ("step","n_mean","traj","sat","acc","div"): r=spearmanr(st[v],sw); print("switches vs",v,round(r[0],2),"p",round(r[1],3))
dom=np.array([np.bincount(l,minlength=3).argmax() for l in lab]); print(pd.DataFrame(dict(dom=dom,step=st.step.values,n=st.n_mean.values,traj=st.traj.values,sat=st.sat.values,logp=st.logp.values)).groupby("dom").agg(["mean"]).round(3).to_string())
S=np.load(O+"tic.npy"); Z=np.load(O+"core.npz"); ok=[c for c in range(50) if c!=24]
# barrier: density along the line between state means in (TIC1,TIC2)
Y=S[...,:2]; mu=np.array([Y[lab==s].mean(0) for s in range(3)])
for a,b in ((0,1),(1,2),(0,2)):
    d=mu[b]-mu[a]; L=np.linalg.norm(d); d/=L; sel=np.isin(lab,(a,b)); q=((Y[sel]-mu[a])@d)/L; h,e=np.histogram(q,bins=np.linspace(-.3,1.3,33),density=True); f=-np.log(h+1e-9); lo=f[(e[:-1]<.3)].min(),f[(e[:-1]>.7)].min(); print("free-energy barrier",a,b,"from each side",round(float(f[8:25].max()-lo[0]),1),round(float(f[8:25].max()-lo[1]),1))
# within-state autocorrelation of the main coordinates and of TIC3-4
for j in range(4):
    s=S[...,j].astype(float).copy(); 
    for k in range(3): s[lab==k]-=s[lab==k].mean()
    print("TIC",j+1,"within-state autocorr at 20/100/400 iterations",[round(float((s[:,l:]*s[:,:-l]).mean()/s.var()),2) for l in (10,50,200)])
np.save(O+"sw.npy",sw)
