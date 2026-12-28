"""Running chains: mean closeness to each old solution over windows of 50 iterations, and step counts, divergences."""
exec(open("/private/tmp/claude-502/s/636559343959/scratchpad/calib/warm45.py").read().split("for c in range(A.shape[0])")[0])
ss=g["warmup_sample_stats"]; st=np.asarray(ss["n_steps"]).astype(float); dv=np.asarray(ss["diverging"])
for c in range(A.shape[0]):
    n=int(ok[c].sum()); r=[]
    for t in range(100,n-49,75):
        q=near(A[c,t:t+50].mean(0)); k=max(q,key=q.get); r.append(k+f"{q[k]:.2f}")
    q=near(A[c,n-50:n].mean(0)); L=s[c,n-100:n]
    print(f"chain {c+10} {n:4d} it |"," ".join(r),"| last 50:",{k:round(float(v),2) for k,v in q.items()},f"| logp {L.mean():.0f} sd {L.std():.0f} steps {np.median(st[c,n-50:n]):.0f} div {int(dv[c,:n].sum())}")
