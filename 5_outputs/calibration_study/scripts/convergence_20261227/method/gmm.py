import numpy as np
class GaussianMixture:
    def __init__(s,n,random_state=0,n_init=3): s.n=n; s.r=random_state; s.k=n_init
    def _lp(s,Y):
        out=[]
        for m,C,w in zip(s.means_,s.cov,s.weights_):
            L=np.linalg.cholesky(C); u=np.linalg.solve(L,(Y-m).T); out.append(np.log(w)-.5*(u**2).sum(0)-np.log(np.diag(L)).sum()-Y.shape[1]/2*np.log(2*np.pi))
        return np.array(out).T
    def fit(s,Y):
        best=None; rng=np.random.default_rng(s.r); sub=Y[::7]
        for _ in range(s.k*3):
            c=[sub[rng.integers(len(sub))]]
            for _ in range(s.n-1): d=np.min([((sub-q)**2).sum(1) for q in c],0); c.append(sub[rng.choice(len(sub),p=d/d.sum())])
            s.means_=np.array(c); s.cov=np.array([np.eye(Y.shape[1])*.1]*s.n); s.weights_=np.ones(s.n)/s.n
            for it in range(200):
                l=s._lp(sub); t=np.logaddexp.reduce(l,1); R=np.exp(l-t[:,None]); N=R.sum(0)+1e-9
                s.weights_=N/N.sum(); s.means_=(R.T@sub)/N[:,None]; s.cov=np.array([((R[:,j,None]*(sub-s.means_[j])).T@(sub-s.means_[j]))/N[j]+1e-6*np.eye(Y.shape[1]) for j in range(s.n)])
            v=np.logaddexp.reduce(s._lp(sub),1).sum()
            if best is None or v>best[0]: best=(v,s.means_,s.cov,s.weights_)
        _,s.means_,s.cov,s.weights_=best; return s
    def bic(s,Y): d=Y.shape[1]; k=s.n*(1+d+d*(d+1)/2)-1; return -2*np.logaddexp.reduce(s._lp(Y),1).sum()+k*np.log(len(Y))
    def predict_proba(s,Y): l=s._lp(Y); return np.exp(l-np.logaddexp.reduce(l,1)[:,None])
