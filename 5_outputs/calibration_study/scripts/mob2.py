"""Are the visits real? Crossings between the E side and the D side, and how close to D the visits come."""
import sys; exec(open("/private/tmp/claude-502/s/636559343959/scratchpad/calib/mob.py").read().split("def pos(a)")[0].replace("n//100","n//500"))
qD=cors(X["old noise, data 2 Dec"][m["D"]],C["D"]); qE=cors(X["old noise, data 2 Dec"][m["E"]],C["E"])
print("closeness (mean / lowest axis) of a solution's own draws to its centre: D",qD.mean().round(2),qD.min(-1).mean().round(2),"E",qE.mean().round(2),qE.min(-1).mean().round(2))
for k,a in X.items():
    cd,ce=cors(a,C["D"]),cors(a,C["E"]); x=ce.mean(-1)-cd.mean(-1)
    lo,hi=-.05,.05; cr=[]
    for c in range(len(a)):
        s=0;n=0
        for v in x[c]:
            t=1 if v>hi else -1 if v<lo else s
            if s and t!=s: n+=1
            s=t
        cr.append(n)
    V=x<lo
    print(f"\n{k}: draws {a.shape[1]}/chain | crossings per chain {cr if len(cr)<=10 else 'mean '+str(np.mean(cr))} | chains with a crossing {np.mean(np.array(cr)>0):.0%} | share on the D side {V.mean():.1%}")
    if k.startswith("adopted"):
        print("  D-side draws: closeness to D",cd[V].mean().round(2),"lowest axis",cd[V].min(-1).mean().round(2),"| to E",ce[V].mean().round(2),ce[V].min(-1).mean().round(2))
        print("  E-side draws: closeness to D",cd[~V].mean().round(2),cd[~V].min(-1).mean().round(2),"| to E",ce[~V].mean().round(2),ce[~V].min(-1).mean().round(2))
        for c in range(10): print("   chain",c,"D-side stretches", "".join("D" if v<lo else "E" if v>hi else "." for v in x[c][::8]))
        lp=xr.open_dataset(F[k],group="sample_stats"); L=(lp["logp"] if "logp" in lp else lp["lp"]).values; st=max(1,L.shape[1]//a.shape[1]); L=L[:,::st][:,:a.shape[1]]
        print("  logp on the D side",L[V].mean().round(1),"E side",L[~V].mean().round(1),"sd",L.std().round(1))
