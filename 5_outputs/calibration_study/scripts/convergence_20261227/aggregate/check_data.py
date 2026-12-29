from common import *
d,fl,bn,spec=get_data(); print(d.n_obs,d.n_models,d.n_benchmarks,spec.results_dir)
assert list(d.mlookup.sort_values("model_idx")["model"])==model and list(d.blookup.sort_values("benchmark_idx")["benchmark"])==bench
A=load("A"); med=np.median(A[:,::5].reshape(-1,102,4),0); print("max |median A - published|",abs(med-ref).max(), "corr",[np.corrcoef(med[:,k],ref[:,k])[0,1].round(4) for k in range(4)])
f=pd.read_csv(O+"mirt_factor_scores.csv"); print(f.head(3).to_string())
