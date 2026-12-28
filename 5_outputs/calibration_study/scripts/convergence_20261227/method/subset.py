import numpy as np
O="/private/tmp/claude-502/s/636559343959/scratchpad/conv_method/"; lab=np.load(O+"lab.npy"); Z=np.load(O+"core.npz"); ok=[c for c in range(50) if c!=24]; A=Z["A"][ok].astype(float); D=Z["D"][ok].astype(float); th=np.load(O+"theta5.npy")[ok].astype(float)
def rh(x):
    n=x.shape[1]//2; y=np.concatenate([x[:,:n],x[:,n:2*n]],0); W=y.var(1,ddof=1).mean(0); B=y.mean(1).var(0,ddof=1); return np.sqrt((W*(n-1)/n+B)/W)
rng=np.random.default_rng(0)
s1=(lab==1).mean(1); sel=np.flatnonzero(s1>=.95); print("chains with >=95% of draws in state 1:",len(sel),[ok[i] for i in sel])
f=lambda c:(rh(A[c]).max().round(2),(rh(A[c])>1.1).mean().round(3),rh(D[c]).max().round(2),rh(th[c]).max().round(2),(rh(th[c])>1.1).mean(0).round(2).tolist()); print("max r-hat A, share>1.1, D max, theta max, theta share>1.1 per axis"); print(" all 49",f(np.arange(49))); print(" state-1 chains",f(sel)); 
R=[f(rng.choice(49,len(sel),replace=False)) for _ in range(20)]; print(" random groups of the same size, median max A",np.median([r[0] for r in R]),"theta max",np.median([r[3] for r in R]),"theta share",np.median([r[4] for r in R],0).round(2).tolist())
m1,m=th[sel].mean((0,1)),th.mean((0,1)); d=np.abs(m1-m)/th.std((0,1)); print("abilities, state-1 chains against all 49, in posterior sd: median per axis",np.median(d,0).round(2),"95%",np.quantile(d,.95,axis=0).round(2),"rank corr",[round(float(np.corrcoef(m1[:,k].argsort().argsort(),m[:,k].argsort().argsort())[0,1]),3) for k in range(4)])
