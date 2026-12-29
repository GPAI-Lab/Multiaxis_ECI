"""Chain 24: where it sits, and whether typical starts pass near there. Density split and curvature at its last draw."""
t=time.time()
for ch in (24,):
    X24=load(ch,[0,250,500,750,999]); 
    for x in X24: 
        l,g=lpg(x); print("chain 24 logp",round(l,1),"grad norm",round(np.linalg.norm(g)),"largest gradients",[(lab_(i),round(float(g[i]),0)) for i in np.argsort(-abs(g))[:5]])
    print("travel over the kept draws: rms change per coordinate",np.abs(X24[-1]-X24[0]).mean().round(4),"typical chain 30",np.abs(X[999]-X[0]).mean().round(3))
    x=X24[-1]; h=1e-5
    s=MT["diagonal (215)"][0]
    def hv(v): v=np.ravel(v); d=s*v; return -s*(lpg(x+h*d)[1]-lpg(x-h*d)[1])/(2*h)
    from scipy.sparse.linalg import LinearOperator,eigsh
    try:
        w,V=eigsh(LinearOperator((n,n),matvec=hv,dtype=float),k=5,which="LA",ncv=40,maxiter=8,tol=5e-2); o=w.argsort()[::-1]; print("stiffest curvatures at chain 24, in chain 30's diagonal metric",w[o].round(0),"(typical 400-870)"); 
        for j in o[:3]: e=V[:,j]**2; print("   ",[(lab_(a),round(float(e[a]),2)) for a in np.argsort(-e)[:5]])
    except Exception as e_: print("lanczos",str(e_)[:200])
    A24=np.exp(g_(x,"A_z_log__"))*np.exp(x[sl["tau_A_normal_log__"]][0]); i=bn.index("ARC-AGI"); j=bn.index("ARC-AGI-2")
    th24=post["theta"].isel(chain=24,draw=999).transpose("model","latent").values; D24=g_(x,"D_z")*np.exp(x[sl["tau_CD_log__"]][0])
    print("ARC-AGI loadings",A24[i].round(2),"D",D24[i].round(2),"ARC-AGI-2",A24[j].round(2),D24[j].round(2)); print("hyper",{v:round(float(np.exp(x[sl[v]][0])),3) for v in ("tau_CD_log__","tau_A_normal_log__","lin_offset_sd_log__","sigma_b_tau_log__","noise_tau_log__")},"sigma_b_mu",x[0].round(2),"spread",np.exp(g_(x,"lin_spread_log__")).round(2),"drift",np.exp(g_(x,"lin_drift_log__")).round(2),"alpha",g_(x,"theta_skew_alpha").round(1))
    sb24=post["sigma_b"].isel(chain=24,draw=999).values; sbo=post["sigma_b"].isel(chain=30,draw=slice(0,None,100)).mean("draw").values; q=np.argsort(-np.log(sb24/sbo))[:6]; print("sigma_b largest ratio to chain 30",[(bn[a][:18],round(float(sb24[a]),3),round(float(sbo[a]),3)) for a in q]); print("theta sd per axis",th24.std(0).round(2),"min",th24.min(0).round(1),"max",th24.max(0).round(1)); 
    o=np.argsort(D24)[:5]; print("D range",D24.min().round(1),D24.max().round(1),"others",float(post["D"].isel(chain=30,draw=999).min()),float(post["D"].isel(chain=30,draw=999).max()), "lowest",[(bn[a],round(float(D24[a]),1)) for a in o])
    on=bi==i; print("ARC-AGI scores",on.sum(),"theta axis spread among its models",th24[mi[on]].std(0).round(2)); 
    eta=(th24[mi[on]]*A24[i]).sum(1)-D24[i]; y=np.asarray(data.scores)[on]; print("corr(eta,score) on ARC-AGI in chain 24",np.corrcoef(eta,y)[0,1].round(2)); t30=post["theta"].isel(chain=30,draw=999).transpose("model","latent").values; a30=post["A"].isel(chain=30,draw=999).transpose("bench","latent").values[i]; e30=(t30[mi[on]]*a30).sum(1)-float(post["D"].isel(chain=30,draw=999)[i]); print("chain 30",np.corrcoef(e30,y)[0,1].round(2)); print("raised (censored) on ARC-AGI",int(np.asarray(data.raised)[on].sum()),"of",on.sum(),"eta range 24",eta.min().round(1),eta.max().round(1),"score range",y.min(),y.max())
    pr=1/(1+np.exp(-eta)); print("mean predicted (sigmoid) by score tercile chain 24",[round(float(pr[(y>=a)&(y<=b)].mean()),2) for a,b in ((0,.05),(.05,.4),(.4,1))])
