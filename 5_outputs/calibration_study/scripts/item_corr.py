"""Correlation of single answers to the same question, between runs of our own evaluations: two effort levels of one release, or two releases."""
import glob,re,itertools,numpy as np,pandas as pd
F="../benchmark-data-pipeline/0_input/feed/gpai_runs/runs/"; pos=dict(none=0,minimal=.5,low=1,medium=2,high=3,xhigh=4,max=5); D=[]
for f in glob.glob(F+"*/samples.csv"):
    m=re.match(r"\d+_(.+)_(none|low|medium|high|xhigh|max)_",f.split("/")[-2])
    if m is None: print("skipped",f.split("/")[-2]); continue
    d=pd.read_csv(f,usecols=["subset","record_id","epoch","credit","imputation"],dtype={"record_id":str}); d=d[d.imputation.isna()]; d["rel"]=re.sub(r"-20\d{6}$","",m[1]); d["eff"]=m[2]; D.append(d)
d=pd.concat(D); d["credit"]=d.credit.astype(float); print("answers",len(d),"runs",d.groupby(["rel","eff"]).ngroups)
M=d.groupby(["subset","rel","eff","record_id"]).credit.mean().unstack("record_id"); out=[]
for sub,g in M.groupby(level=0):
    X=g.to_numpy(); ix=[i[1:] for i in g.index]
    for a,b in itertools.combinations(range(len(ix)),2):
        ok=np.isfinite(X[a])&np.isfinite(X[b]); n=ok.sum()
        if n<80: continue
        x,y=X[a][ok],X[b][ok]; pa,pb=x.mean(),y.mean(); v=np.sqrt(pa*(1-pa)*pb*(1-pb))
        if min(pa*(1-pa),pb*(1-pb))<.01: continue
        c=((x-pa)*(y-pb)).mean(); same=ix[a][0]==ix[b][0]; out.append(dict(sub=sub,a="_".join(ix[a]),b="_".join(ix[b]),same=same,gap=abs(pos[ix[a][1]]-pos[ix[b][1]]),n=n,pa=pa,pb=pb,cov=c,v=v,r=c/v,think=(ix[a][1]!="none")+(ix[b][1]!="none")))
o=pd.DataFrame(out); wm=lambda x:np.average(x.r,weights=x.n)
# same run, two passes: how repeatable is one answer
rr=[]
for (sub,rel,eff),x in d.groupby(["subset","rel","eff"]):
    t=x.pivot_table(index="record_id",columns="epoch",values="credit")
    if t.shape[1]>1 and len(t)>=80:
        p=np.nanmean(t); cs=[np.nanmean((t[i]-t[i].mean())*(t[j]-t[j].mean())) for i,j in itertools.combinations(t.columns,2)]; rr.append((len(t),np.mean(cs)/(p*(1-p))))
rr=np.array(rr); print("same run, two passes          r",np.average(rr[:,1],weights=rr[:,0]).round(2),"cells",len(rr))
s=o[o.same]; x=o[~o.same]; print("same release, two efforts      r",wm(s).round(2),"pairs",len(s)); print("two releases                   r",wm(x).round(2),"pairs",len(x))
for g,q in s.groupby("gap"): print("   effort gap",g,"r",wm(q).round(2),"pairs",len(q))
fam=o["sub"].str.split().str[0]
print("by benchmark family: same release / two releases / excess over what stays"); 
for k,q in o.groupby(fam):
    a,b=q[q.same],q[~q.same]
    if len(a) and len(b): u,w=wm(a),wm(b); print(f"   {k:14s} {u:.2f} ({len(a)})  {w:.2f} ({len(b)})  {(u-w)/(1-w):.2f}")
# within a subset, compare like with like
q=s.merge(x.groupby("sub").apply(wm).rename("rb"),on="sub"); q["ex"]=(q.r-q.rb)/(1-q.rb); rng=np.random.default_rng(0); W=[]
subs=q.a.str.rsplit("_",n=1).str[0].to_numpy(); u=np.unique(subs)
def est(z): return np.average(z.r-z.rb,weights=z.n),np.average(z.rb,weights=z.n)
e,rb=est(q); print(f"release-specific part of the item error: r_same {np.average(q.r,weights=q.n):.2f} - r_other {rb:.2f} = {e:.2f} of p(1-p)/N; as a share of what is not common to all releases {e/(1-rb):.2f}")
for r_ in u: z=q[subs==r_]; a,b=est(z); print("   ",r_,len(z),f"r_same {np.average(z.r,weights=z.n):.2f} r_other {b:.2f} share {a/(1-b):.2f}")
print("-- same release, by whether both runs reason"); q["kind"]=np.where(q.think==2,"both reason","one without")
for (k,g),z in q.groupby(["kind","gap"]): print(f"   {k:12s} gap {g} pairs {len(z):3d} r_same {np.average(z.r,weights=z.n):.2f} r_other {np.average(z.rb,weights=z.n):.2f} share {np.average(z.r-z.rb,weights=z.n)/(1-np.average(z.rb,weights=z.n)):.2f}")
# same thing with every pair weighted equally, and a bootstrap over releases
f=lambda z:(z.r-z.rb).mean()/(1-z.rb.mean()); w=lambda z:np.average(z.r-z.rb,weights=z.n)/(1-np.average(z.rb,weights=z.n)); rel=q.a.str.rsplit("_",n=1).str[0].to_numpy(); u=np.unique(rel); B=[]
for _ in range(2000): z=pd.concat([q[rel==r_] for r_ in rng.choice(u,len(u))]); B.append((w(z),f(z)))
print("share: by answers",round(w(q),2),np.quantile([b[0] for b in B],[.05,.95]).round(2),"| pairs equal",round(f(q),2),np.quantile([b[1] for b in B],[.05,.95]).round(2),"releases",len(u))
# what the model calls noise: errors about each benchmark's own difficulty; two releases of the same tier or not does not matter here
