from scipy.sparse.linalg import LinearOperator, eigsh
def ap_(mt): 
    s,l,V,_=mt; r=np.sqrt(l)-1
    return (lambda u: u+V@(r*(V.T@u))) if len(l) else (lambda u:u)
def blk(i):
    for v in names:
        if sl[v].start<=i<sl[v].stop: 
            j=i-sl[v].start; sh=shape[v]; return v,np.unravel_index(j,sh) if sh else ()
bn=data.blookup.sort_values("benchmark_idx")["benchmark"].tolist()
def lab_(i):
    v,k=blk(i); v=v.replace("_log__","").replace("_interval__",""); 
    if v in("A_z","D_z","sigma_b_z","ceiling_gap_raw"): return f"{v} {bn[k[0]][:18]}"+(f" ax{k[1]+1}" if len(k)>1 else "")
    return v+str(tuple(int(q) for q in k))
def top(x,mt,k=6):
    s=mt[0]; ap=ap_(mt); h=1e-4
    def hv(v): v=np.ravel(v); nv=np.linalg.norm(v); d=s*ap(v/nv); return -ap(s*(lpg(x+h*d)[1]-lpg(x-h*d)[1]))/(2*h)*nv
    w,V=eigsh(LinearOperator((n,n),matvec=hv,dtype=float),k=k,which="LA",ncv=24,maxiter=6,tol=5e-2); o=w.argsort()[::-1]; return w[o],V[:,o]
t=time.time(); mt=MT["nutpie default (215 draws)"]; md=MT["diagonal (215)"]
for nm,q in (("low-rank",mt),("diagonal",md)):
    tot={}; W=[]
    for i in (500,600,700,800,900,999):
        try: w,V=top(X[i],q)
        except Exception as e: print("lanczos",str(e)[:80]); continue
        W.append(w.round(0).tolist())
        d=q[0][:,None]*np.array([ap_(q)(v) for v in V.T]).T; u=d/np.linalg.norm(d,axis=0)*1.0
        cu=(V*V) if q is md else None
        c2=(d/np.sqrt((d**2).sum(0)))**2
        # share by block in diagonal-scaled units
        e2=(d/q[0][:,None])**2; e2/=e2.sum(0)
        for j in range(3):
            for v in names: tot[v]=tot.get(v,0)+e2[sl[v],j].sum()
        if i in(500,999): print(nm,"draw",i,[[ (lab_(a),round(float(e2[a,j]),2)) for a in np.argsort(-e2[:,j])[:3]] for j in range(2)])
    print(nm,"largest curvatures (identity=1; stable step < 2/sqrt):",W,"-> 2/sqrt(max)",[round(2/np.sqrt(w[0]),3) for w in W]); z_=sum(tot.values()); print("  blocks carrying the 3 stiffest",{k:round(float(v/z_),2) for k,v in sorted(tot.items(),key=lambda a:-a[1])[:6]},round(time.time()-t))
