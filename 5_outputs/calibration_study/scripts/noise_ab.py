"""Same residuals as noise_shape.py, parametric shape sd = s_b (2mu)^a (2(1-mu))^b: symmetric (a=b) against free a, b."""
import sys,warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, arviz as az
from scipy.optimize import minimize
z=np.load(sys.argv[1]); lw,_=az.psislw(-z["LD"].astype(float).T); w=np.exp(np.asarray(lw)).T
mu=z["mu"].astype(float); m0=(w*mu).sum(0); vm0=(w*(mu-m0)**2).sum(0); v0=(w*mu*(1-mu)).sum(0); y=z["y"]; c=z["c"]; N0=z["n_items"]; be0=z["benchmark"]
L=pd.read_csv("5_outputs/data20261215/mirt_lineageprior_lineagebm_k1/lineage_map_fitted.csv").query("in_chain=='yes'").drop_duplicates("raw_string").set_index("raw_string"); rel0=pd.factorize(pd.Series(z["model"]).map(L["node"]).fillna(pd.Series(z["model"])))[0]
base=z["keep"]&~z["raised"].astype(bool)&~((c>0)&(m0<c+.05))
for name,sel in (("all",base),("no floor (c=0)",base&(c==0)),("floor (c>0)",base&(c>0)),("item-scored",base&(N0>0))):
    n_b=pd.Series(be0[sel]).value_counts(); k=sel&np.isin(be0,n_b[n_b>=8].index); m=np.clip(m0[k],1e-3,1-1e-3); r2=(y[k]-m0[k])**2; N=N0[k]
    kn=np.where(N>0,v0[k]/np.where(N>0,N,1),0)+vm0[k]; B,b=np.unique(be0[k],return_inverse=True); rel=rel0[k]; la,lb=np.log(2*m),np.log(2*(1-m)); nB=len(B)
    def fit(wt,x0,sym):
        def nll(x):
            ls=x[:nB]; a=x[nB]; bb=a if sym else x[nB+1]; q=np.exp(2*(ls[b]+a*la+bb*lb)); V=q+kn+1e-10; g=wt*(.5/V-.5*r2/V**2)*2*q; e=ls-np.log(.07)
            t=[(g*(la+lb)).sum()] if sym else [(g*la).sum(),(g*lb).sum()]; return (wt*(.5*np.log(V)+.5*r2/V)).sum()+.5*(e**2).sum(),np.r_[np.bincount(b,g,nB)+e,t]
        o=minimize(nll,x0,jac=True,method="L-BFGS-B",options=dict(maxiter=600)); return o.x,o.fun
    one=np.ones(k.sum()); xs,fs=fit(one,np.r_[np.full(nB,np.log(.07)),.8],True); xa,fa=fit(one,np.r_[xs[:nB],xs[nB],xs[nB]],False)
    rng=np.random.default_rng(0); R=rel0.max()+1; Q=[]
    for _ in range(100): cnt=np.bincount(rng.integers(0,R,R),minlength=R)[rel].astype(float); Q.append(fit(cnt,xa,False)[0][nB:])
    q=np.quantile(Q,[.05,.95],axis=0).round(2); d=np.quantile(np.diff(Q,axis=1),[.05,.95]).round(2)
    print(f"{name:16s} n {k.sum()} bench {nB} symmetric {xs[nB]:.2f} | low side {xa[nB]:.2f} {q[:,0]} high side {xa[nB+1]:.2f} {q[:,1]} high-low {d} gain {fs-fa:.1f}")
