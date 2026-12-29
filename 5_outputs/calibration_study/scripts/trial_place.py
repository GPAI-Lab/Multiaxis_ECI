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
VAR={"proposed":{},"A1:+InterCode,+EBR":{A1:{"InterCode-CTF":Y,"EBR-bench":Y}},"A1:-VISTA":{A1:{"Visual Task Assessment (VISTA)":N}},"A3:+EBR,+Erdos":{A3:{"EBR-bench":Y,"FrontierMath Erdos":Y}},"A3:-Cybench":{A3:{"Cybench":N}},"A4:VPCT forced":{A4:{"VPCT":"force"}},"A2:+Furniture":{A2:{"Furniture Assembly":Y}}}
cur=pd.read_csv(H.CONTENT_FILE,keep_default_na=False); f0=(H.content_rules,H.tier_exclusions,H.forced_pairs)
def write(v):
    m={t:{**base[t],**v.get(t,{})} for t in base}; rows=[(t,b,k,"trial","","") for t,d in m.items() for b,k in d.items()]
    new=pd.DataFrame(rows,columns=cur.columns); keyn=set(zip(new.axis_title,new.benchmark)); old=cur[[ (a,b) not in keyn or t!="" for a,b,t in zip(cur.axis_title,cur.benchmark,cur.tier)]]
    p=S/"content.csv"; pd.concat([old,new]).to_csv(p,index=False); return p
with xr.open_dataset(T,group="posterior") as post: spec=FitSpec.from_trace(az.InferenceData(posterior=post.isel(draw=slice(0,1))),T)
idata=spec.open_posterior(keep=("A","theta","tau_A","D","phi_b","comp_beta","ceiling_d","noise_tau"),path=T,chains=best_mode_chains(T))
cd=idata.posterior["ceiling_d"].median(("chain","draw")).values; data,fc,_=spec.load_data(idata); view=align_to_reference_loadings(prepare_fit(idata,data),data,T.parent/"mirt_loadings.csv"); ti=load_axis_titles(T.parent,view,data); print("titles",ti,flush=True)
for name,v in VAR.items():
    p=write(v); H.content_rules,H.tier_exclusions,H.forced_pairs=[(lambda f:(lambda path=None:f(p)))(f) for f in f0]
    o=S/name.replace(":","_").replace(" ","").replace(",","").replace("+","p").replace("-","m"); o.mkdir(exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()): out=H.run_placement(T,view,data,spec,ti,fc,out_dir=o,ceiling_d=cd)
    print("\n=====",name)
    for ax in out["axes"]:
        if v and not any(t==ax["title"].partition(": ")[2] or t==ax["title"] for t in v): continue
        print(ax["axis"],"unjudged",ax["unjudged_benchmarks"],ax.get("unjudged_secondary_benchmarks"),"conv",{k:round(x,2) for k,x in (ax["convergence"] or {}).items()})
        for t in ax.get("order",[]):
            if t in ax["drawn"]: print("    ",t,ax["tiers"][t])
        if name=="proposed" or v:
            for r in ax["consistency"]:
                if not r["predicted_q10"]-.05<=r["observed"]<=r["predicted_q90"]+.05: print("      off:",r["tier"],r["benchmark"],r["observed"],"pred",r["predicted"],[r["predicted_q10"],r["predicted_q90"]],r["first_model_at_score"])
    sys.stdout.flush()
