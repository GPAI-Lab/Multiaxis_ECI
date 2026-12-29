"""Pace of the frontier by axis and its change with time. Frontier: per draw, running 2nd best among covered models (one effort per family by median). Slopes over rolling 12-month windows (OLS of the monthly frontier), and the ratio of the last 12 months to the previous 12. Units: sd of models; ratios are unit-free."""
from lib import *
P=np.load('pred.npy'); d=pd.read_csv('meta.csv'); d['date']=pd.to_datetime(d.date); t=(d.date-pd.Timestamp('2020-01-01')).dt.days.values/30.4375; T0=(pd.Timestamp('2026-12-15')-pd.Timestamp('2020-01-01')).days/30.4375; fam=(d.base_model+'|'+d.publication_date).values
q3=lambda x:f"{np.median(x):.2f} [{np.quantile(x,.1):.2f},{np.quantile(x,.9):.2f}]"
def front(X,k,mask=None,mincov=1.,top=2):
    c=d[f'cov{k+1}'].values>=mincov
    if mask is not None: c&=mask
    M=np.median(X[:,:,k],0); keep=[]
    for f in np.unique(fam[c]): i=np.where((fam==f)&c)[0]; keep.append(i[M[i].argmax()])
    keep=np.array(keep); keep=keep[np.argsort(t[keep])]; g=np.arange(T0-42,T0+.01,1.); Xk=X[:,keep,k]
    return g,np.stack([(np.sort(Xk[:,t[keep]<=x],1)[:,-top] if (t[keep]<=x).sum()>=top else np.full(len(X),np.nan)) for x in g],1)
def sl(F_,g,a,b): j=(g>=a)&(g<=b); x=g[j]-g[j].mean(); return (F_[:,j]@x)/(x@x)*12
rows=[]; FR={}
for n,X in (('pred',P),('theta',TH)):
    for k in range(4):
        g,F_=front(X,k); FR[n,k]=F_; s3=[sl(F_,g,T0-36,T0-24),sl(F_,g,T0-24,T0-12),sl(F_,g,T0-12,T0)]; r=s3[2]/s3[1]
        cm=[np.median(r[CH==c]) for c in np.unique(CH)]
        rows.append((n,NAMES[k])+tuple(q3(x) for x in s3)+(q3(r),f"P(faster)={ (r>1).mean():.2f}",f"chains {np.quantile(cm,.1):.2f}-{np.quantile(cm,.9):.2f}"))
r=pd.DataFrame(rows,columns=['reading','axis','2024 (sd/yr)','2025','2026','ratio 2026/2025','P','chains']); r.to_csv('15_pace.csv',index=False); print(r.to_string())
# robustness: top1, top3, only models with coverage>=2, and per lab
def rat(z,g):
    return sl(z,g,T0-12,T0)/sl(z,g,T0-24,T0-12)
for top,mc in ((1,1.),(3,1.),(2,1.5)):
    print('top',top,'mincov',mc,[q3(rat(front(P,k,None,mc,top)[1],g)) for k in range(4)])
for lab in ('Anthropic','OpenAI','Google DeepMind'):
    print('without',lab,[q3(rat(front(P,k,(d.organization!=lab).values)[1],g)) for k in range(4)])
print('windows shifted back 3 months (ratio)',[q3(sl(FR['pred',k],g,T0-15,T0-3)/sl(FR['pred',k],g,T0-27,T0-15)) for k in range(4)])
print('rolling 9-month slopes (sd/yr), pred'); 
for a in (33,27,21,15,9): print(f'  {a}..{a-9} months ago',[q3(sl(FR['pred',k],g,T0-a,T0-a+9)) for k in range(4)])
nc=[[int(((d[f'cov{k+1}']>=1)&(t>T0-a)&(t<=T0-a+12)).sum()) for a in (36,24,12)] for k in range(4)]; print('covered models per year',nc)
np.savez('15_front.npz',g=g,**{f'{n}{k}':v for (n,k),v in FR.items()})
# raw check: share of months; benchmark frontier on logit scale, saturating excluded
s=S.copy(); mt=dict(zip(d.model,t)); s['t']=s.model.map(mt); o=[]
for b,x in s.groupby('benchmark'):
    dc=1-np.median(Z['ceiling_d'][:,BENCH.index(b)]); 
    x=x.sort_values('t'); g_=[x.score[x.t<=u].nlargest(2).min() if (x.t<=u).sum()>=3 else np.nan for u in (T0-24,T0-12,T0)]
    if np.isfinite(g_).all() and x.t.max()>T0-3 and g_[1]<.9:
        c=x.lower_bound.iloc[0]; l=lambda y:np.log(np.clip((y-c)/(1-c),.005,.995)/(1-np.clip((y-c)/(1-c),.005,.995))); o.append((b,DOM[BENCH.index(b)]+1,*np.round(g_,2),l(g_[1])-l(g_[0]),l(g_[2])-l(g_[1])))
o=pd.DataFrame(o,columns=['b','ax','s-24','s-12','s0','dlogit 2025','dlogit 2026']); print(o.round(2).sort_values('ax').to_string())
