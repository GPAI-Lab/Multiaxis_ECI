t=time.time(); H1=np.arange(500,1000,2); H2=np.arange(501,1000,2)
CF={"default n=215 g=1e-5":(215,1e-5,2.),"n=215 g=1e-4":(215,1e-4,2.),"n=215 g=1e-3":(215,1e-3,2.),"n=215 g=5e-3":(215,5e-3,2.),"n=215 g=5e-2":(215,5e-2,2.),"n=215 cut 10":(215,1e-5,10.),"n=500 g=1e-5":(500,1e-5,2.),"n=500 g=1e-3":(500,1e-3,2.),"n=500 g=1e-2":(500,1e-2,2.),"diagonal n=215":None}
def uw(Y,mt):   # draws in whitened coordinates: u = L^-1 (x/s)
    s,l,V,_=mt; Y=Y/s; r=1/np.sqrt(l)-1
    return Y+(Y@V*r)@V.T if len(l) else Y
def eps95(mt,starts,L=40):
    f=lambda e: np.mean([run(X[i],mt,e,L,np.random.default_rng(i))[0] for i in starts]); es=np.array([.02,.03,.045,.065]); a=np.array([f(e) for e in es]); 
    return float(np.exp(np.interp(-.95,-a,np.log(es)))),float(np.exp(np.interp(-.80,-a,np.log(es)))),a
starts=(520,620,720,820,920)
for k,cf in CF.items():
    mt=metric(X[:215],Gd[:215],diag=True) if cf is None else metric(X[:cf[0]],Gd[:cf[0]],cf[1],cf[2]); MT[k]=mt
    U1,U2=uw(X[H1]-X[H1].mean(0),mt),uw(X[H2]-X[H1].mean(0),mt); _,_,Vt=np.linalg.svd(U1,full_matrices=False); v=(U2@Vt[:200].T).var(0)
    e95,e80,a=eps95(mt,starts); ls=np.sqrt(np.sort(v)[::-1])
    print(f"{k:24s} kept {len(mt[1]):4d} eps(0.95) {e95:.3f} eps(0.80) {e80:.3f} acc {a.round(2).tolist()} | widest held-out sd in the metric (ideal 1): {ls[[0,1,2,5,20,100]].round(1).tolist()} | leapfrogs to cross the widest (pi/2*sd/eps95) {1.57*ls[0]/e95:.0f}, 6th {1.57*ls[5]/e95:.0f}",round(time.time()-t))
