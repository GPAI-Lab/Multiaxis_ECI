"""Per-cell calibration table of a K-axis fit (best mode): LOO-PIT, in-sample PIT, Pareto k,
predictive mean/sd/quantiles, posterior sd of mu, benchmark noise phi_b, ceiling d, floor c, item
count, and the score row's source, date, organization, stderr. Run with PYTHONPATH on the
checkout whose data the trace was fitted on."""
import sys
from pathlib import Path
import arviz as az, numpy as np, pandas as pd, xarray as xr
from multiaxis_eci.analysis.fitspec import FitSpec, best_mode_chains
from multiaxis_eci.data import read_scores
from multiaxis_eci.ppc import (boundary_mask, pit_values, pointwise_log_lik,
                               posterior_predictive_mirt, _pull_flat)
KEEP = ["A", "theta", "theta_pos", "alpha", "D", "phi_b", "ceiling_d", "comp_offset", "comp_beta"]
tr = Path(sys.argv[1]); out = Path(sys.argv[2])
chains_arg = sys.argv[3] if len(sys.argv) > 3 else "best"
with xr.open_dataset(tr, group="posterior") as post:
    spec = FitSpec.from_trace(az.InferenceData(posterior=post), tr)
chains = best_mode_chains(tr) if chains_arg == "best" else None
idata = spec.open_posterior(keep=KEEP, chains=chains, path=tr, log_lik=True)
print("chains", idata.posterior.sizes["chain"], flush=True)
data, floor_c, n_eff = spec.load_data(idata)
bn = spec.binomial_n(data)
y_rep = posterior_predictive_mirt(idata, data, floor_c=floor_c, n_eff=n_eff, max_draws=2000,
                                  binomial_n=bn)
mu = posterior_predictive_mirt(idata, data, floor_c=floor_c, n_eff=n_eff, max_draws=2000,
                               binomial_n=bn, return_mean=True)
ll = pointwise_log_lik(idata, 2000)
b = boundary_mask(data)
pit_loo, k = pit_values(y_rep, data.scores, b, log_lik_flat=ll)
pit_in = pit_values(y_rep, data.scores, b)
rows = np.where(~b)[0]
post = idata.posterior
phi = _pull_flat(post, ["phi_b"], 2000)[0].mean(axis=0)
ceil = (_pull_flat(post, ["ceiling_d"], 2000)[0].mean(axis=0) if "ceiling_d" in post
        else np.ones(data.n_benchmarks))
names = data.mlookup.sort_values("model_idx")["model"].to_numpy()
benches = data.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()
m = data.model_idx[rows]; bi = data.bench_idx[rows]
yr = y_rep[:, rows]
df = pd.DataFrame({
    "model": names[m], "benchmark": benches[bi], "score": data.scores[rows],
    "pit": pit_loo, "pareto_k": k, "pit_insample": pit_in,
    "pred_mean": yr.mean(0), "pred_sd": yr.std(0),
    "pred_q05": np.quantile(yr, .05, axis=0), "pred_q95": np.quantile(yr, .95, axis=0),
    "mu_mean": mu[:, rows].mean(0), "mu_sd": mu[:, rows].std(0),
    "phi_b": phi[bi], "ceiling_d": ceil[bi],
    "floor_c": (np.asarray(floor_c)[bi] if floor_c is not None else 0.0),
    "n_items": (np.asarray(bn, dtype=float)[rows] if bn is not None else np.nan),
    "n_obs_model": np.bincount(data.model_idx, minlength=len(names))[m],
    "n_obs_bench": np.bincount(data.bench_idx, minlength=len(benches))[bi],
})
sc = read_scores().rename(columns={"model_version": "model"})
sc = sc.drop_duplicates(["model", "benchmark"])[["model", "benchmark", "source", "release_date",
                                                  "organization", "stderr", "category"]]
df = df.merge(sc, on=["model", "benchmark"], how="left")
df.to_csv(out, index=False)
print("wrote", out, len(df), "source matched", df["source"].notna().mean().round(3))
