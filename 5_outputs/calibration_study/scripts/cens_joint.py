import sys,warnings; warnings.filterwarnings("ignore")
src=open(sys.argv[1]+"/cens_loo.py").read().split("B,C=rd")[0]; exec(src)
B,C=rd("basecens"),rd("floorcens"); r=C["z"]["raised"].astype(bool); be=C["z"]["benchmark"]; mo=C["z"]["model"]; K=C["z"]["keep"]; d=C["e"]-B["e"]
L=pd.read_csv("5_outputs/data20261215/mirt_lineageprior_lineagebm_k1/lineage_map_fitted.csv").query("in_chain=='yes'").drop_duplicates("raw_string").set_index("raw_string")
rel=pd.Series(mo).map(L["node"]).fillna(pd.Series(mo)); rc=pd.factorize(rel)[0]; rng=np.random.default_rng(0)
def boot(x): s=np.bincount(rc,x); return np.std([s[rng.integers(0,len(s),len(s))].sum() for _ in range(2000)])
aff=np.isin(be,np.unique(be[r]))
for n,m in (("all",r|~r),("raised",r),("not raised",~r),("14 benchmarks",aff),("elsewhere",~aff)): x=np.where(m,d,0); print(f"{n:14s} n {m.sum():5d} dLOO {x.sum():7.1f} se release {boot(x):.1f}")
i=np.where(r)[0]; o=i[np.argsort(-d[i])][:6]; print([(mo[j],be[j],round(float(B["e"][j]),1),round(float(C["e"][j]),1)) for j in o])
P={k:np.where(r,R["pit"]*C["z"]["usc"],R["pit"]) for k,R in (("base",B),("cens",C))}
f=lambda p,m:f"var {p[m&K].var():.4f} cov90 {((p[m&K]>.05)&(p[m&K]<.95)).mean():.3f}"
for n,m in [("all",r|~r),("14 benchmarks",aff)]+[(b,be==b) for b in ("Mystery Game Puzzles","Furniture Assembly","Chess Puzzles","GPQA Diamond")]: print(f"{n:22s} dLOO {d[m].sum():6.1f} | base {f(P['base'],m)} | cens {f(P['cens'],m)}")
