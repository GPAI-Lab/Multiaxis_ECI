"""Effect of NOISE_MIN_4V 4e-4 -> 4e-2 on the log likelihood of saved draws: sound chains and chain 24."""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
sys.path[:0]=["2_model","4_diagnostics"]
import integrated_loo as il
from multiaxis_eci.models import mirt
T=Path("5_outputs/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc")
for name,ch in (("sound",[0,10,20,30,40]),("ch24",[24])):
    f=il.load_fit(T,ch,max_draws=40 if name=="sound" else 10)
    R={}
    for v in (4e-4,4e-2):
        f["min_4v"]=v; R[v]=il.conditional_loglik(f)
    a,b=R[4e-4],R[4e-2]; d=b-a
    print(">",name,a.shape,"total old %.1f new %.1f diff mean %.2f sd %.2f max |per draw| %.2f"%(a.sum(1).mean(),b.sum(1).mean(),d.sum(1).mean(),d.sum(1).std(),np.abs(d.sum(1)).max()))
    m=np.abs(d).mean(0); print(">  terms changed by >0.01 on average:",(m>.01).sum(),">0.1:",(m>.1).sum(),"max",m.max().round(2),"median",np.median(m))
    if name=="sound": f0=f
