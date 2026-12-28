"""Small open-weights models (total parameters stated in the model's own name, <= 40B) against the frontier of old: months behind, by axis; and raw checks."""
from lib import *; import re
P=np.load('pred.npy'); d=pd.read_csv('meta_g1.csv'); d['date']=pd.to_datetime(d.date)
def size(m):
    x=re.search(r'(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)(b|B|t|T)(?![A-Za-z])',m); 
    if not x: return np.nan
    v=float(x[1]); return v*1000 if x[2] in 'tT' else v
d['size']=d.base_model.map(size); 
print(d[d['size'].notna()].groupby(pd.cut(d['size'],[0,8,15,40,100,300,1000,5000])).base_model.nunique()); print(d[(d['size']<=40)&(d.date>='2025-06-01')].groupby('base_model').agg(size=('size','first'),date=('publication_date','first'),n=('n','sum'),c1=('cov1','max'),c2=('cov2','max'),c3=('cov3','max'),c4=('cov4','max')).round(1).to_string())
d.to_csv('meta_size.csv',index=False)
t=(d.date-pd.Timestamp('2020-01-01')).dt.days.values/30.4375; fam=(d.base_model+'|'+d.publication_date).values
def fr(X,k,mask):
    c=(d[f'cov{k+1}'].values>=1)&mask; M=np.median(X[:,:,k],0); keep=[]
    for f in np.unique(fam[c]): i=np.where((fam==f)&c)[0]; keep.append(i[M[i].argmax()])
    keep=np.array(keep); return keep[np.argsort(t[keep])]
small=(d['size']<=40).values; allm=np.ones(len(d),bool)
rows=[]
for n,X in (('pred',P),('theta',TH)):
    for k in range(4):
        L=fr(X,k,allm&~small); s_=fr(X,k,small); XL=X[:,L,k]; r2=np.stack([np.sort(XL[:,:j+1],1)[:,-2] if j else np.full(len(X),-np.inf) for j in range(len(L))],1)
        best=-9; 
        for i in s_:
            m=np.median(X[:,i,k])
            if m>best and t[i]>60:
                best=m; hit=r2>=X[:,i,[k]]; h=hit.argmax(1); lagv=np.where(hit.any(1),t[i]-t[L][h],0); eq=pd.Series(d.model.values[L][h]).mode()[0]
                rows.append((n,NAMES[k],d.model[i],d['size'][i],d.publication_date[i],round(m,2),f"{np.median(lagv):.0f} [{np.quantile(lagv,.1):.0f},{np.quantile(lagv,.9):.0f}]",eq,int(d.n[i])))
r=pd.DataFrame(rows,columns=['reading','axis','small model','B','date','level','months behind','frontier equal','n']); r.to_csv('10_small.csv',index=False); print(r[(r.date>='2025-01-01')].to_string())
