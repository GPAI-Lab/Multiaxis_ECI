"""Sibling correlation of standardized residuals, by distance to the edges, in the K=1 base fit."""
import sys,warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
sys.path.insert(0,"4_diagnostics"); import integrated_loo as il
from multiaxis_eci.models import mirt
f=il.load_fit(Path("5_outputs/data20261215/mirt_lineageprior_lineagebm_k1/trace_mirt_k1_lineageprior_lineagebm.nc"),[0,1,2,3,4,5]); ix=np.linspace(0,f["S"]-1,200).astype(int); d=f["data"]; b,m=d.bench_idx,d.model_idx
p=expit(f["A"][ix][:,b,0]*f["theta"][ix][:,m,0]-f["D"][ix][:,b]); c,dd=f["c"][None],f["ceil"][ix][:,b]; mu=c+(dd-c)*p; ph=f["phi"][ix][:,b]; N=np.where(f["n_items"]>0,f["n_items"],np.inf)[None]
sd=np.sqrt(mu*(1-mu)*(1/(ph+1)+(1-1/(ph+1))/N)); y=np.asarray(d.scores,float)[None]
rng=np.random.default_rng(0); yr=rng.beta(mu*ph,(1-mu)*ph); it=f["n_items"]>0; ni=np.rint(f["n_items"][it]).astype(int); yr[:,it]=rng.binomial(ni,yr[:,it])/ni
r=(y-mu)/sd; rr=(yr-mu)/sd; g=((dd-c)*p*(1-p)/(0.5*np.sqrt(mu*(1-mu)))).mean(0); M=mu.mean(0)   # g: logit shift over noise, 1 at mid-scale
u,_=mirt.affinity_units(d,f["lin"]); P=[]; 
for q in np.flatnonzero(np.bincount(u)>1):
    o=np.flatnonzero(u==q); 
    for i in range(len(o)):
        for j in range(i): P.append((o[i],o[j],1/(len(o)*(len(o)-1)/2)*(len(o)-1)))
P=pd.DataFrame(P,columns=["i","j","w"]); i,j=P.i.to_numpy(),P.j.to_numpy(); P["xy"]=(r[:,i]*r[:,j]).mean(0); P["v"]=((r[:,i]**2+r[:,j]**2)/2).mean(0); P["xy0"]=(rr[:,i]*rr[:,j]).mean(0); P["m"]=(M[i]+M[j])/2; P["g2"]=g[i]*g[j]
nm=u[i]; rel=pd.Series(np.arange(d.n_models)); 
if f["lin"] is not None: rel.iloc[np.asarray(f["lin"].row_idx)]=d.n_models+np.asarray(f["lin"].node_idx)
P["rel"]=rel.to_numpy()[m[i]]; edge=np.minimum(P.m,1-P.m); P["bin"]=pd.cut(edge,[0,.05,.1,.2,.35,.5])
def stat(x): return np.average(x.xy,weights=x.w),np.average(x.xy,weights=x.w)/np.average(x.v,weights=x.w)
for k,x in P.groupby("bin",observed=True):
    R=x.rel.unique(); G=dict(list(x.groupby("rel"))); B=[stat(pd.concat([G[a] for a in rng.choice(R,len(R))])) for _ in range(300)]; q=np.quantile(np.array(B),[.05,.95],0).round(2)
    print(f"distance to edge {k}: pairs {len(x)} releases {len(R)} cov {stat(x)[0]:.2f} {q[:,0]} corr {stat(x)[1]:.2f} {q[:,1]} | var resid {np.average(x.v,weights=x.w):.2f} | logit predicts x{np.average(x.g2,weights=x.w):.2f} arcsine x1")
E=np.minimum(M,1-M); s=pd.Series((r**2).mean(0)).groupby(pd.cut(E,[0,.05,.1,.2,.35,.5])); print("all scores, mean squared residual (1 = noise size right)",s.mean().round(2).to_dict(),"n",s.size().tolist())
