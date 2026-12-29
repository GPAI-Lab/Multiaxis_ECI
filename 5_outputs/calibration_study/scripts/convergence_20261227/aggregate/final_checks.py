from common import *
o=pickle.load(open(W+"state_effect.pkl","rb")); a=o["all"]; sd=(a["q"][2]-a["q"][0])/2.563
for n in ("noS3","S3at9%"):
    z=(o[n]["q"]-a["q"])/sd
    for k in range(4):
        c=np.flatnonzero(np.isin(model,a["cand"][k])); f=np.array([model.index(x) for x in a["fit"][k]]); w=c[np.argsort(-abs(z[1][c,k]))[:3]]
        print(n,"axis",k+1,"reading, trend releases |shift| median/max",np.quantile(abs(z[1][f,k]),[.5,1]).round(2),"q10/q90 max",abs(z[[0,2]][:,f,k]).max().round(2),"| candidates 50/95/max",np.quantile(abs(z[1][c,k]),[.5,.95,1]).round(2),"largest:",[(model[i],round(float(z[1][i,k]),2)) for i in w])
y=lambda x,c:(pd.to_datetime(x["cx"].set_index(["axis","tier"])[c])-pd.Timestamp("2000-01-01")).dt.days/30.44
for n in ("noS3","S3at9%","S1","S3"): D=pd.DataFrame({c:(y(o[n],c)-y(a,c)).round(1) for c in ("crossover_date_median","hdi80_low","hdi80_high")}); print(n,"date shift months: median abs",D.abs().median().round(1).tolist(),"max",D.abs().max().tolist(),"at",D["crossover_date_median"].abs().idxmax())
t=3000.; 
for wu in (2000,4000,8000): print("state 3 share at the start of the kept draws after",wu,"warm-up steps, if it only empties (30.6 % after 2000, mean stay 2500-3000):",[round(.306*np.exp(-(wu-2000)/s),3) for s in (2500,3000)])
for T in (2000,4000,8000,20000): print("  average over",T,"kept steps after 2000 warm-up:",[round(.306*s/T*(1-np.exp(-T/s)),3) for s in (2500,3000)])
