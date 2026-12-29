"""What each state says of the published numbers, and how far the pool moves if state 3 is over-weighted."""
from deliver import *
import deliver as dv
dv._full=side(FULL,list(range(49))); lab=np.repeat(np.load(W+"lab.npy"),2,axis=1)   # 5-draw step -> 200 columns
def sub(m): return Pool(arr=tuple(x[m][None] for x in (FULL.th,FULL.A,FULL.D,FULL.phi,FULL.cd,FULL.tau)))
out={"all":deliver(FULL,range(49))}
for s,n in enumerate(("S1","S2","S3")): out[n]=deliver(sub(lab==s),[0])
rng=np.random.default_rng(0); out["noS3"]=deliver(sub(lab!=2),[0])
i3=np.argwhere(lab==2); keep=np.ones_like(lab,bool); drop=i3[rng.permutation(len(i3))[:int(len(i3)*(1-.09/.91*(lab!=2).sum()/len(i3)))]]; keep[drop[:,0],drop[:,1]]=False; print("S3 share kept",(lab[keep]==2).mean().round(3)); out["S3at9%"]=deliver(sub(keep),[0])
pickle.dump(out,open(W+"state_effect.pkl","wb"))
sd=(out["all"]["q"][2]-out["all"]["q"][0])/2.563
for n in ("S1","S2","S3","noS3","S3at9%"):
    z=(out[n]["q"][1]-out["all"]["q"][1])/sd; print(n,"reading medians, shift from the pool in sd, 50/95/max per axis",[np.quantile(abs(z[:,k]),[.5,.95,1]).round(2).tolist() for k in range(4)],"placement ESS share",[round(i[0],2) for i in out[n]["info"]],"changed human benchmarks",[i[1] for i in out[n]["info"]])
f=lambda o:o["cx"].set_index(["axis","tier"])
t=pd.DataFrame({n:f(o)["crossover_date_median"].dt.strftime("%Y-%m") for n,o in out.items()}); t["80% interval, pool"]=f(out["all"])["hdi80_low"].dt.strftime("%Y-%m")+" / "+f(out["all"])["hdi80_high"].dt.strftime("%Y-%m"); print(t.to_string())
top=[np.argsort(-np.where(np.isin(model,out["all"]["cand"][k]),out["all"]["q"][1][:,k],-9))[:8] for k in range(4)]
for k in range(4): print("axis",k+1,"top 8 of the pool; rank in each state among candidates:"); print(pd.DataFrame({n:[1+int((o["q"][1][np.isin(model,out['all']['cand'][k]),k]>o["q"][1][i,k]).sum()) for i in top[k]] for n,o in out.items()},index=[model[i] for i in top[k]]).to_string())
