"""How far abilities, loadings, difficulties and predictors move if state 3 (over-represented) is removed or cut to 7 %; nested r-hat; weight of single chains."""
from common import *
lab=np.repeat(np.load(W+"lab.npy"),10,axis=1)[:,::5]; th=np.asarray(load("theta")[:,::5]); A=np.asarray(load("A")[:,::5]); D=np.asarray(load("D")[:,::5]); d,fl,bn,_=get_data(); mi,bi=np.asarray(d.model_idx)[::4],np.asarray(d.bench_idx)[::4]
eta=np.einsum("cdnk,cdnk->cdn",th[:,:,mi],A[:,:,bi])-D[:,:,bi]; full=pickle.load(open(W+"full.pkl","rb"))
Q={f"abilities axis {k+1}":th[...,k] for k in range(4)}|{f"abilities axis {k+1}, trend releases":th[:,:,[model.index(x) for x in full["fit"][k]],k] for k in range(4)}|{f"loadings axis {k+1}":A[...,k] for k in range(4)}|{"difficulties":D,"linear predictors":eta}
Zs=np.load(W+"slow.npy")[:,::5]; Q|={f"slow component {i+1}":Zs[...,i:i+1] for i in range(3)}
rng=np.random.default_rng(0); print("shift of the pooled mean / q10 / q90 without state 3, in sd: 50/95/max | at 7 % (x0.66) | nested r-hat, 7 x 7 random groups, 50/95/max")
for n,x in Q.items():
    f=x.reshape(-1,x.shape[-1]); m=(lab!=2).ravel(); sd=f.std(0); s=[abs(f[m].mean(0)-f.mean(0))/sd]+[abs(np.quantile(f[m],q,axis=0)-np.quantile(f,q,axis=0))/sd for q in (.1,.9)]
    nr=[]
    for _ in range(20):
        p=rng.permutation(49).reshape(7,7); g=x[p]; cm=g.mean(2); B=cm.mean(1).var(0,ddof=1); Wi=(cm.var(1,ddof=1)+g.var(2,ddof=1).mean(1)).mean(0); nr.append(np.sqrt(1+B/Wi))
    nr=np.mean(nr,0); q=lambda v:"/".join(f"{np.quantile(v,a):.2f}" for a in (.5,.95,1))
    print(f"  {n:36s} mean {q(s[0])} q10 {q(s[1])} q90 {q(s[2])} | {q(s[0]*.66)} | nested {np.quantile(nr,.5):.3f}/{np.quantile(nr,.95):.3f}/{nr.max():.3f}")
L=np.load(W+"lab.npy"); o=(L==3).mean(1); print("share of the time in the region of chain 31 that is chain 31 itself",(o[list(chains).index(31)]/o.sum()).round(2),"| all chains with some",{int(chains[c]):round(float(o[c]),2) for c in np.flatnonzero(o)})
cm=th.mean(1); sd=th.reshape(-1,951,4).std(0); print("largest move of any pooled ability when one chain is dropped, sd:",(abs(cm-cm.mean(0)).max(0)/48/sd).max().round(3))
