"""Shared: draws, the two readings (theta, predicted score), model metadata, coverage."""
import numpy as np, pandas as pd, sys, warnings; warnings.filterwarnings('ignore')
R='./'
F=R+'5_outputs/data20261215/mirt_lineageprior_lineagebm/'; H='/private/tmp/claude-502/s/636559343959/scratchpad/explore/findings/'
sys.path.insert(0,R+'2_model')
Z=np.load(H+'draws.npz'); A=Z['A'].astype(np.float32); TH=Z['theta'].astype(np.float32); D=Z['D'].astype(np.float32); CH=Z['chain']; BENCH=[str(x) for x in Z['bench']]; MODEL=[str(x) for x in Z['model']]
from multiaxis_eci.analysis.reading import axis_score_maps,_raw_scores,dominant_benchmarks
AM=np.median(A,0).astype(float); TM=np.median(TH,0).astype(float); DM=np.median(D,0).astype(float)
DOM,SHARE=dominant_benchmarks(AM)
def readings():
    maps=axis_score_maps(AM,TM,DM); P=np.empty_like(TH)
    for k,m in enumerate(maps):
        r=_raw_scores(TH,A,D,m); med=np.median(r,0); m['m'],m['s']=float(med.mean()),float(med.std()); P[:,:,k]=(r-m['m'])/m['s']
    return P,maps
S=pd.read_csv('/private/tmp/claude-502/s/636559343959/scratchpad/explore/scores_with_probability.csv')
def meta():
    s=S.copy(); bi={b:i for i,b in enumerate(BENCH)}; s['b']=s.benchmark.map(bi)
    cov=np.zeros((len(MODEL),4)); mi={m:i for i,m in enumerate(MODEL)}
    for m,b in zip(s.model,s.b):
        if m in mi: cov[mi[m]]+=SHARE[int(b)]
    md=pd.read_csv(R+'0_input/models.csv').drop_duplicates('model_version').set_index('model_version')
    o=pd.read_csv(R+'1_curated/model_openness.csv').drop_duplicates('model_version').set_index('model_version').openness
    rg=pd.read_csv(R+'1_curated/model_regimes.csv').drop_duplicates('model_version').set_index('model_version')
    lm=pd.read_csv(F+'lineage_map_fitted.csv').drop_duplicates('raw_string').set_index('raw_string')
    d=pd.DataFrame({'model':MODEL}); 
    for c in ('base_model','reasoning_level','organization','country','publication_date','variant','snapshot','training_flop'): d[c]=d.model.map(md[c])
    d['open']=d.model.map(o); d['regime']=d.model.map(rg.regime); d['mode']=d.model.map(rg['mode'])
    for c in ('chain','node','vendor'): d[c]=d.model.map(lm[c])
    d['date']=pd.to_datetime(d.publication_date); d['yr']=d.date.dt.year+(d.date.dt.dayofyear-1)/365.25
    for k in range(4): d[f'cov{k+1}']=cov[:,k]
    d['n']=d.model.map(s.groupby('model').size()).fillna(0)
    return d
NAMES=['1 Fluid/Sci','2 Agentic/Prog','3 Visual/AdvCyber','4 Common/Fact']
def q(x,axis=0): return np.quantile(x,[.5,.1,.9],axis=axis)
