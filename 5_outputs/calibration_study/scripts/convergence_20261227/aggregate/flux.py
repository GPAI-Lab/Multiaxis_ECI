"""Is state 3 over-represented? Exits against entries, on the component states and on one raw observable (TriviaQA: axis 2 minus axis 3 loading)."""
from common import *
from scipy.stats import binomtest
rng=np.random.default_rng(0); F=rng.choice([-1,1],(20000,49)); Z=np.load(W+"slow.npy"); A=load("A"); lab=np.load(W+"lab.npy")
def flip(n,y):
    z=(y[:,-200:].mean(1)-y[:,:200].mean(1)); h=(y[:,500:].mean(1)-y[:,:500].mean(1)); out=[]
    for q in (z,h): out.append((q.mean()/y.std(),(1+(abs((F*q).mean(1))>=abs(q.mean())-1e-12).sum())/20001))
    print(f"  {n:34s} last-first fifth {out[0][0]:+.3f} sd (p {out[0][1]:.3f}) | second-first half {out[1][0]:+.3f} sd (p {out[1][1]:.3f})")
for i in range(3): flip(f"slow component {i+1}",Z[...,i])
i=bench.index("TriviaQA"); t=np.asarray(A[:,:,i,1]-A[:,:,i,2],float); flip("TriviaQA loading, axis 2 - axis 3",t)
for s in range(4): flip(f"time in state {'123R'[s]}",np.repeat(lab==s,10,axis=1).astype(float))
S=t.reshape(49,50,20).mean(2); hi=S>.25; lo=S<-.25; st=np.where(hi,1,np.where(lo,0,-1))
ex=en=0; who=[]
for c in range(49):
    v=[x for x in st[c] if x>=0]; 
    for a,b in zip(v[:-1],v[1:]):
        if a!=b: (who.append((int(chains[c]),"exit" if a==1 else "entry")))
print("TriviaQA on axis 2 (state 3): changes",who,"| share first/last block",(st[:,0]==1).mean().round(3),(st[:,-1]==1).mean().round(3))
print("exits vs entries, two-sided binomial: 8 v 0",round(binomtest(8,8).pvalue,4),"; with the 8 test chains, 9 v 0",round(binomtest(9,9).pvalue,4))
# weight implied by the rates, steps of exposure; Jeffreys gamma
e3=(lab==2).sum()*20; eo=(lab!=2).sum()*20; print("exposure in / out of state 3, steps",e3,eo)
for n,(a,b,E3,Eo) in {"49 chains":(8,0,e3,eo),"57 chains":(9,0,e3+3*2000+1500,eo+8*2000-7500)}.items():
    x=rng.gamma(a+.5,1/E3,200000); y=rng.gamma(b+.5,1/Eo,200000); w=y/(x+y); print(" ",n,"mean stay",round(E3/a),"steps | stationary weight of state 3: median",np.median(w).round(3),"90% / 95% upper",np.quantile(w,[.9,.95]).round(3))
# relative weight S1:S2 from direct + via-R changes
