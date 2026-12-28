"""Trial placement of the human tiers under proposed content judgments, written to the scratchpad only."""
import sys,warnings,json,contextlib,io; warnings.filterwarnings("ignore"); sys.path.insert(0,"2_model")
from pathlib import Path
import pandas as pd, arviz as az, xarray as xr
from multiaxis_eci.analysis import FLAGSHIP_TRACE as T, FitSpec, align_to_reference_loadings, best_mode_chains, load_axis_titles, prepare_fit
from multiaxis_eci.analysis import human_placement as H
S=Path("/private/tmp/claude-502/s/636559343959/scratchpad/calib/trial"); S.mkdir(exist_ok=True)
A1,A2,A3,A4="Fluid Intelligence & Scientific Reasoning","Agentic Capabilities & Programming","Visual Tasks & Advanced Cyber Capabilities","Commonsense & Factual Knowledge"
Y,N="yes","no"
base={A1:{**{b:Y for b in ["ARC-AGI","ARC-AGI-2","FrontierMath Tiers 1-3 v2","GPQA Diamond","GPQA Diamond Biology","GPQA Diamond Chemistry","GPQA Main Biology","GPQA Main Chemistry","LAB-Bench SeqQA","MATH Level 5","METR Time Horizons","MMLU Chemistry","OTIS Mock AIME 2024-2025","BioLP-bench","DTBench","GSM8K","LAB-Bench Cloning","LAB-Bench LitQA2","MMLU Biology","WMDP Biology","WMDP Chemistry","Visual Task Assessment (VISTA)"]},**{b:N for b in ["EBR-bench","InterCode-CTF","The Agent Company"]}},
A2:{"Furniture Assembly":N},
A3:{**{b:Y for b in ["GeoBench","SpireClimb","VPCT","BlueprintBench 2","Furniture Assembly","Cybench"]},**{b:N for b in ["BioLP-bench","FrontierMath Erdos","TriviaQA","EBR-bench","FrontierMath Tiers 1-3 v2","GPQA Diamond Biology","HellaSwag","PIQA","WinoGrande"]}},
A4:{**{b:N for b in ["BioLP-bench","GPQA Diamond","GPQA Main Biology","GPQA Main Chemistry"]},"VPCT":Y}}
import os
SCI=["GPQA Diamond","GPQA Diamond Biology","GPQA Diamond Chemistry","GPQA Main Biology","GPQA Main Chemistry","LAB-Bench SeqQA","MMLU Chemistry","BioLP-bench","LAB-Bench Cloning","LAB-Bench LitQA2","MMLU Biology","WMDP Biology","WMDP Chemistry"]
ALL={"proposed":("1234",{}),"A1noARC":("1",{A1:{b:N for b in ("ARC-AGI","ARC-AGI-2","Visual Task Assessment (VISTA)")}}),"A1noSCI":("1",{A1:{b:N for b in SCI}}),"A4force":("4",{A4:{"VPCT":"force"}})}
KEY=sys.argv[1]; AX,V=ALL[KEY]; VAR={KEY:V}; S=S/KEY; S.mkdir(exist_ok=True)
cur=pd.read_csv(H.CONTENT_FILE,keep_default_na=False); f0=(H.content_rules,H.tier_exclusions,H.forced_pairs)
def write(v):
    m={t:{**base[t],**v.get(t,{})} for t in base}; rows=[(t,b,k,"trial","","") for t,d in m.items() for b,k in d.items()]
    new=pd.DataFrame(rows,columns=cur.columns); keyn=set(zip(new.axis_title,new.benchmark)); old=cur[[ (a,b) not in keyn or t!="" for a,b,t in zip(cur.axis_title,cur.benchmark,cur.tier)]]
    p=S/"content.csv"; pd.concat([old,new]).to_csv(p,index=False); return p
with xr.open_dataset(T,group="posterior") as post: spec=FitSpec.from_trace(az.InferenceData(posterior=post.isel(draw=slice(0,1))),T)
idata=spec.open_posterior(keep=("A","theta","tau_A","D","phi_b","comp_beta","ceiling_d","noise_tau"),path=T,chains=best_mode_chains(T))
cd=idata.posterior["ceiling_d"].median(("chain","draw")).values; data,fc,_=spec.load_data(idata); view=align_to_reference_loadings(prepare_fit(idata,data),data,T.parent/"mirt_loadings.csv"); ti=load_axis_titles(T.parent,view,data); print("titles",ti,flush=True)
ti={a:(x if a[-1] in AX else "Axis") for a,x in ti.items()}
import numpy as np
s=pd.read_csv("0_input/all_scores_flat.csv"); first=pd.to_datetime(s.groupby("model_version").release_date.min()); nm=data.mlookup.sort_values("model_idx")["model"].tolist(); dt=pd.Series([first.get(n) for n in nm]); th=np.median(view.theta,0)
for name,v in VAR.items():
    p=write(v); H.content_rules,H.tier_exclusions,H.forced_pairs=[(lambda f:(lambda path=None:f(p)))(f) for f in f0]
    with contextlib.redirect_stdout(io.StringIO()): out=H.run_placement(T,view,data,spec,ti,fc,out_dir=S,ceiling_d=cd)
    for k,ax in enumerate(out["axes"]):
        if not ax.get("order"): continue
        b=np.argmax(np.where(dt.notna(),th[:,k],-9)); print(f"\n== {name} {ax['axis']} best dated model {nm[b]} {th[b,k]:.2f} rhat {ax['convergence']['rhat']:.2f}")
        for t in ax["drawn"]:
            m=ax["tiers"][t][1]; h=[(d,n) for d,n in zip(dt[(th[:,k]>=m)],np.array(nm)[th[:,k]>=m]) if pd.notna(d)]; h=min(h) if h else None
            c=[r for r in ax["consistency"] if r["tier"]==t]
            print(f"  {t:34s} {m:5.2f} first model {(h[0].strftime('%Y-%m')+' '+h[1]) if h else 'none yet':45s} scores: "+", ".join(f"{r['benchmark'][:18]} {r['observed']:.2f}/{r['predicted']:.2f}" for r in c))
