"""elpd and calibration of each alternative; sigma_b of each benchmark re-adapted within +-30% (parabola on 3 scale factors, prior sd .2)."""
import sys,numpy as np,pandas as pd,arviz as az,warnings; warnings.filterwarnings("ignore")
from scipy.stats import norm
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"; DQ=.25; rng=np.random.default_rng(0)
def st(p,m): z=norm.ppf(np.clip(p[m],1/1600,1-1/1600)); return p[m].var(),np.sqrt((z**2).mean()),(np.abs(z)<.6745).mean(),(np.abs(z)<1.645).mean(),(np.abs(z)<2.326).mean()
for a in sys.argv[1:]:
    nm,fs=a.split("="); q=[np.load(S+x+".npz") for x in fs.split(",")]; z=q[0]; LD=np.concatenate([x["LD"] for x in q],2).astype(float); PI=np.concatenate([x["PI"] for x in q],2).astype(float); k=z["keep"]; b=pd.factorize(z["benchmark"])[0]; nb=b.max()+1
    key=pd.Series(z["rel"].astype(str))+"|"+z["benchmark"]; size=key.map(key.value_counts()).to_numpy(); pos=pd.Series(z["pos"].astype(float)); mid=((pos>pos.groupby(key).transform("min"))&(pos<pos.groupby(key).transform("max"))).to_numpy()&k; g=(size>1)&k; al=~g&k; bi=k&(z["bs"]>.5)
    R=pd.factorize(z["rel"])[0]; W=[np.bincount(rng.integers(0,R.max()+1,R.max()+1),minlength=R.max()+1)[R] for _ in range(300)]; rows=[]; E0=None; EA={}
    for i,c in enumerate(z["conf"]):
        e=np.empty((3,len(b))); p=np.empty((3,len(b)))
        for j in range(3): l=-LD[i,j]; l=l-l.max(0); w_=np.exp(l); w_=np.minimum(w_,w_.mean(0)*np.sqrt(len(w_))); w_=w_/w_.sum(0); e[j]=np.log((w_*np.exp(LD[i,j])).sum(0)); p[j]=(w_*PI[i,j]).sum(0)
        s=np.stack([np.bincount(b,np.where(k,x,0),nb) for x in e]); s=s-np.array([1,0,1])[:,None]*DQ**2/(2*.2**2); cv=s[0]-2*s[1]+s[2]; t=np.where(cv<-1e-6,.5*(s[0]-s[2])/np.where(cv<-1e-6,cv,-1),np.sign(s[2]-s[0])).clip(-1.2,1.2)[b]
        ip=lambda x:x[1]+t*(x[2]-x[0])/2+t*t*(x[0]-2*x[1]+x[2])/2
        E=np.where(k,ip(e),0); P=ip(p).clip(0,1); E0=E if E0 is None else E0; x=E-E0; EA[str(c)]=E; A,L,B,M_=st(P,k),st(P,al),st(P,bi),st(P,mid)
        rows.append(dict(conf=str(c),dLOO=round(x.sum()),se=round(np.std([(w*x).sum() for w in W])),lone=round(x[al].sum()),grouped=round(x[g].sum()),scale=round(float(np.exp(t[k]*DQ).mean()),2),var=round(A[0],4),sd=round(A[1],3),c50=round(A[2],3),c90=round(A[3],3),c98=round(A[4],3),lone_var=round(L[0],4),lone_c50=round(L[2],3),bino_sd=round(B[1],2),mid_sd=round(M_[1],2),mid_var=round(M_[0],4)))
    print(f"\n=== {nm}: {k.sum()} scores, lone {al.sum()}, binomial-dominated {bi.sum()}, between {mid.sum()}, draws {LD.shape[2]}"); print(pd.DataFrame(rows).to_string(index=False))
    one=[c for c in EA if c=="share-smooth:0.95/3"][0]; print("best single shared form:",one); print({c:f"{(v-EA[one]).sum():.0f}+-{np.std([(w*(v-EA[one])).sum() for w in W]):.0f}" for c,v in EA.items() if "+" in c or "/" in c})
