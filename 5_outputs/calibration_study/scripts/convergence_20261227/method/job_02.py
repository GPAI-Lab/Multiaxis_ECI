import scipy.linalg as sl_
def grads(X): 
    G_=np.zeros_like(X); L_=np.zeros(len(X))
    for i,x in enumerate(X): L_[i],G_[i]=lpg(x)
    return L_,G_
def metric(X,Gd,gamma=1e-5,cut=2.0,diag=False):
    k=len(X); dm=X-X.mean(0); gm=Gd-Gd.mean(0); s=np.sqrt(np.sqrt((dm**2).sum(0))/np.sqrt((gm**2).sum(0))); s=np.clip(s,1e-10,1e10)
    if diag: return s,np.ones(0),np.zeros((X.shape[1],0)),np.ones(1)
    a=(dm/s/k).T; b=(gm*s/k).T
    Ua=np.linalg.svd(a,full_matrices=False)[0]; Ub=np.linalg.svd(b,full_matrices=False)[0]
    Q,_,_=sl_.qr(np.concatenate([Ua,Ub],1),mode="economic",pivoting=True)
    pa,pb=Q.T@a,Q.T@b; I=np.eye(Q.shape[1]); Cd=pa@pa.T/gamma+I; Cg=pb@pb.T/gamma+I
    w,U=np.linalg.eigh(Cg); h=(U*np.sqrt(w))@U.T; hi=(U/np.sqrt(w))@U.T; K=h@Cd@h; w2,U2=np.linalg.eigh((K+K.T)/2); M=hi@((U2*np.sqrt(np.maximum(w2,0)))@U2.T)@hi
    l,V=np.linalg.eigh((M+M.T)/2); kp=(l>cut)|(l<1/cut); return s,l[kp],Q@V[:,kp],l
def run(x0,mt,eps,L,rng):
    s,l,V,_=mt; r=np.sqrt(l)-1
    ap=lambda u: u+V@(r*(V.T@u)) if len(l) else u
    p=rng.standard_normal(n); x=x0.copy(); lp0,g=lpg(x); H0=-lp0+.5*p@p; gu=ap(s*g); acc=[]; 
    for _ in range(L):
        p=p+.5*eps*gu; x=x+eps*s*ap(p); lp,g=lpg(x)
        if not np.isfinite(lp): acc+= [0.]*(L-len(acc)); break
        gu=ap(s*g); p=p+.5*eps*gu; dH=H0-(-lp+.5*p@p); acc.append(min(1.,np.exp(min(0,dH)))) 
        if dH<-1000: acc+=[0.]*(L-len(acc)); break
    return np.mean(acc),x
GR={}
for ch in (30,):
    t=time.time(); X=load(ch,np.arange(0,1000)); L_,Gd=grads(X); GR[ch]=(X,Gd); print("gradients",round(time.time()-t))
X,Gd=GR[30]; np.savez(O+"g30.npz",X=X,G=Gd)
t=time.time()
MT={"nutpie default (215 draws)":metric(X[:215],Gd[:215]),"diagonal (215)":metric(X[:215],Gd[:215],diag=True)}
for k,v in MT.items():
    s,l,V,la=v; print(k,"kept",len(l),"eig quantiles",np.quantile(la,[0,.05,.25,.5,.75,.95,1]).round(3))
    if len(l):
        Y=(X[500:]-X[500:].mean(0))/s; Z_=(Gd[500:]-Gd[500:].mean(0))*s; vd=((Y@V)**2).mean(0); vg=((Z_@V)**2).mean(0)
        big=l>2; print("  held-out draw variance / estimated variance, directions called wide",np.quantile(vd[big]/l[big],[.1,.5,.9]).round(2)," called narrow",np.quantile(vd[~big]/l[~big],[.1,.5,.9]).round(2)); print("  held-out gradient variance x estimated variance (1 = right; large = step must shrink), wide",np.quantile(vg[big]*l[big],[.1,.5,.9,1]).round(1),"narrow",np.quantile(vg[~big]*l[~big],[.1,.5,.9,1]).round(1))
print("metrics",round(time.time()-t)); rng=np.random.default_rng(0)
for k,v in MT.items():
    for e in (0.013,0.026,0.05):
        r=[run(X[i],v,e,40,np.random.default_rng(i))[0] for i in (550,650,750,850,950)]; print(k,"eps",e,"mean accept",np.round(np.mean(r),3),np.round(r,2).tolist(),round(time.time()-t))
