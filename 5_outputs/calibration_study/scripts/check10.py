"""The shared sampling error on a pair: total probability 1, and the second score keeps the marginal mean and variance it has alone."""
import sys,runpy,numpy as np; sys.argv=["x",sys.argv[1],sys.argv[2],"2","/dev/null","1"]
g=runpy.run_path("/private/tmp/claude-502/s/636559343959/scratchpad/calib/noise_alts10.py",run_name="chk"); N,y,cens,f,kk,CST,C,sig=(g[k] for k in ("N","y","cens","f","kk","CST","C","sig")); from scipy.special import gammaln
j1,j2=[int(i) for i in np.flatnonzero((N>0)&~cens&(C==0))[:2]]; s=np.array([0]); R=np.array([[1,.88],[.88,1]])
for n_,sg,m0 in ((10,.05,.6),(30,.02,.9),(40,.05,.5)):
    N[[j1,j2]]=n_; sig[:,[j1,j2]]=sg; mu=[np.full((1,1),m0),np.full((1,1),m0-.05)]; k=np.arange(n_+1)
    def setk(j,q): y[j]=q/n_; kk[j]=q; CST[j]=gammaln(n_+1)-gammaln(q+1)-gammaln(n_-q+1)
    for r in (1.,1.25,1.5,2.,3.,5.,6.):
        J=np.zeros((n_+1,n_+1))
        for a in k:
            setk(j1,a)
            for b in k: setk(j2,b); L=g["chain_ll"](mu,[j1,j2],[0,1],R,s,0.,r)[0]; J[a,b]=np.exp(L[0][0,0]+L[1][0,0])
        p=J.sum(0); x=k/n_; m=(p*x).sum()/p.sum(); v=(p*(x-m)**2).sum()/p.sum(); p1=J.sum(1); m1=(p1*x).sum(); c=((x-m1)[:,None]*(x-m)*J).sum()
        be=sg**2*4*(m0-.05)*(1.05-m0); vb=be+((m0-.05)*(1.05-m0)-be)/n_; print(f"N {n_} sigma {sg} mu {m0-.05:.2f} r {r}: total {J.sum():.4f} | second score mean {m:.4f} (alone {m0-.05:.4f}) var/alone {v/vb:.3f} | correlation of the pair {c/np.sqrt(v*(p1*(x-m1)**2).sum()):.2f}")
