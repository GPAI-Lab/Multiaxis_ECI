import numpy as np, pandas as pd
O="/private/tmp/claude-502/s/636559343959/scratchpad/conv_method/"; sw=np.load(O+"sw.npy"); st=pd.read_csv(O+"stats.csv",index_col=0).drop(index=24); st["sw"]=sw; lab=np.load(O+"lab.npy")
st["grad"]=st.n_mean*2000; q=pd.qcut(st.n_mean,3,labels=["short trees","mid","long"]); g=st.groupby(q).agg(n=("sw","size"),n_mean=("n_mean","mean"),step=("step","mean"),sw=("sw","mean"),none=("sw",lambda v:(v==0).mean()),grad=("grad","sum"),tot=("sw","sum")); g["sw per 1e6 gradients"]=g.tot/g.grad*1e6; print(g.round(3).to_string())
rng=np.random.default_rng(0); lo,hi=st[q=="short trees"].sw.values,st[q=="long"].sw.values; d=[rng.choice(hi,len(hi)).mean()-rng.choice(lo,len(lo)).mean() for _ in range(4000)]; print("long minus short, switches per chain",round(hi.mean()-lo.mean(),2),"90%",np.quantile(d,[.05,.95]).round(2))
print("total gradients of the 50-chain kept draws",f"{st.grad.sum():.3g}")
# does a chain's switching depend on its state? switches by dominant state
dom=np.array([np.bincount(l,minlength=3).argmax() for l in lab]); print(pd.DataFrame(dict(d=dom,s=sw,n=st.n_mean.values)).groupby("d").agg(["mean","size"]).round(2).to_string())
