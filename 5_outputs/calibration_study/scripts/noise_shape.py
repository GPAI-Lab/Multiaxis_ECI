"""Shape of the noise against the expected score, measured without assuming it, and the three shapes tested.
Residual y - mu (mu: expected score from a fit that has not seen the score, exact integrated LOO, K=1). Its variance is
s_b^2 h(bin)^2 (free scale per benchmark, free level per bin of expected score) + the binomial part + the uncertainty on mu;
Gaussian likelihood, bootstrap by release. Usage: noise_shape.py MU.npz OUT.json"""
import sys,json,warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, arviz as az
from scipy.optimize import minimize
z=np.load(sys.argv[1]); lw,_=az.psislw(-z["LD"].astype(float).T); w=np.exp(np.asarray(lw)).T
mu=z["mu"].astype(float); m=(w*mu).sum(0); vm=(w*(mu-m)**2).sum(0); y=z["y"]; N=z["n_items"]; be=z["benchmark"]; keep=z["keep"]&~z["raised"].astype(bool)
v=(w*mu*(1-mu)).sum(0); r=y-m
# a raised score only says "at or below chance"; scores expected within 2 points of a chance floor are cut from below: left out
keep&=~((z["c"]>0)&(m<z["c"]+.05)); n_b=pd.Series(be[keep]).value_counts(); keep&=np.isin(be,n_b[n_b>=8].index)
r,m,vm,v,N,be,mo=[a[keep] for a in (r,m,vm,v,N,be,z["model"])]
B,b=np.unique(be,return_inverse=True); edges=np.array([0,.02,.05,.1,.2,.35,.5,.65,.8,.9,.95,.98,1.]); J=len(edges)-1; j=np.clip(np.searchsorted(edges,m,side="right")-1,0,J-1)
known=np.where(N>0,v/np.where(N>0,N,1),0)+vm; r2=r*r
MID=[5,6]
def fit(wt,x0):
    def nll(x):
        ls,lh=x[:len(B)],x[len(B):]; q=np.exp(2*(ls[b]+lh[j])); V=q+known+1e-10
        g=wt*(.5/V-.5*r2/V**2)*2*q; pen=.5*((ls-np.log(.07))**2/1.).sum()+50*lh[MID].mean()**2+.5*(lh**2/9).sum()
        gs=np.bincount(b,g,len(B))+(ls-np.log(.07)); gh=np.bincount(j,g,J)+lh/9; gh[MID]+=100*lh[MID].mean()/len(MID); return (wt*(.5*np.log(V)+.5*r2/V)).sum()+pen,np.r_[gs,gh]
    o=minimize(nll,x0,jac=True,method="L-BFGS-B",options=dict(maxiter=800)); return o.x
def shape(wt,x0,fam):    # best single exponent under the same likelihood, for comparison
    return None
x0=np.r_[np.full(len(B),np.log(.07)),np.zeros(J)]; x=fit(np.ones(len(r)),x0); h=np.exp(x[len(B):])
L=pd.read_csv("5_outputs/data20261215/mirt_lineageprior_lineagebm_k1/lineage_map_fitted.csv").query("in_chain=='yes'").drop_duplicates("raw_string").set_index("raw_string"); rel=pd.factorize(pd.Series(mo).map(L["node"]).fillna(pd.Series(mo)))[0]
rng=np.random.default_rng(0); H=[]
for _ in range(200): c=np.bincount(rng.integers(0,rel.max()+1,rel.max()+1),minlength=rel.max()+1); H.append(np.exp(fit(c[rel].astype(float),x)[len(B):]))
H=np.array(H); lo,hi=np.quantile(H,[.05,.95],axis=0); cen=np.array([np.average(m[j==k]) if (j==k).any() else np.nan for k in range(J)])
norm=lambda g:np.array([np.sqrt(np.mean((4*m[j==k]*(1-m[j==k]))**(2*g))) for k in range(J)])
out=[]
for k in range(J): out.append(dict(lo=edges[k],hi=edges[k+1],x=cen[k],n=int((j==k).sum()),sd=h[k],q5=lo[k],q95=hi[k],arcsin=norm(.5)[k],gamma=norm(.818)[k],logit=norm(1.)[k]))
print(pd.DataFrame(out).round(3).to_string()); W=1/np.log(hi/lo)**2
for n,g in (("arcsin",.5),("gamma",.818),("logit",1.)):
    d=np.log(h/norm(g)); print(n,"rms log gap",np.sqrt(np.average((d-np.average(d,weights=W))**2,weights=W)).round(3))
json.dump(out,open(sys.argv[2],"w"))
