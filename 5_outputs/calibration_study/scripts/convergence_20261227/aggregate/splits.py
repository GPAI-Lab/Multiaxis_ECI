"""Published numbers from two disjoint random halves of the 49 chains (24 / 25), 30 splits; the five seeds; first / second half of every chain; without chain 31."""
from deliver import *
import deliver as dv
t=time.time(); rng=np.random.default_rng(3); out={"half":[]}
dv._full=side(FULL,list(range(49)))
for r in range(30):
    p=rng.permutation(49); out["half"].append((p[:24],deliver(FULL,p[:24]),deliver(FULL,p[24:])))
    if r%5==4: print(r+1,round(time.time()-t),flush=True); pickle.dump(out,open(W+"splits.pkl","wb"))
out["seed"]=[deliver(FULL,[i for i in range(49) if chains[i]//10==s]) for s in range(5)]
out["no31"]=deliver(FULL,[i for i in range(49) if chains[i]!=31])
cut=lambda P,s:Pool(arr=tuple(x[:,s] for x in (P.th,P.A,P.D,P.phi,P.cd,P.tau)))
out["early"]=deliver(cut(FULL,slice(0,100)),range(49)); out["late"]=deliver(cut(FULL,slice(100,200)),range(49))
out["single"]=[deliver(FULL,[i]) for i in (0,12,23,30,36,48)]
pickle.dump(out,open(W+"splits.pkl","wb")); print("done",round(time.time()-t))
