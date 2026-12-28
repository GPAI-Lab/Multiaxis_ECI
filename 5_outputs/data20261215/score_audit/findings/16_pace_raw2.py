"""Raw frontier (2nd best score) on the agentic / cyber benchmarks that span 2025 and 2026: logit pace per year, by half-year; and what those benchmarks imply for acceleration, scaled by the benchmark's slope."""
from lib import *
P=np.load('pred.npy'); d=pd.read_csv('meta.csv'); t=dict(zip(d.model,d.yr)); s=S.copy(); s['yr']=s.model.map(t)
G=[2025.0,2025.5,2026.0,2026.5,2026.96]
for b in ['GSO-Bench','METR Time Horizons','LMCA','Cybench','Terminal Bench 2.0','MirrorCode','ProofBench','EBR-bench','AISI CTF Suites - Apprentice','AISI Cyber Ranges - The Last Ones','CyberGym','WeirdML v2','The Agent Company','GDPval','Remote Labor Index','CL-bench','Furniture Assembly','GBAEval','FrontierSWE v2']:
    x=s[s.benchmark==b]; dc=np.median(Z['ceiling_d'][:,BENCH.index(b)]); r=[]
    for u in G:
        y=x.score[x.yr<=u]; r.append(y.nlargest(2).min() if len(y)>=3 else np.nan)
    v=np.clip(np.array(r)/max(dc,np.nanmax(r)+.005),.005,.995); l=np.log(v/(1-v)); print(f"{b:36s} last model {x.yr.max():.2f}",np.round(r,2),'logit per half-year',np.round(np.diff(l),2))
