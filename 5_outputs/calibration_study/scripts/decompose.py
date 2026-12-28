import sys
import numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1])
d["release_date"] = pd.to_datetime(d["release_date"], errors="coerce")
d["items"] = d["n_items"].notna()
span = (d["ceiling_d"] - d["floor_c"]).clip(lower=1e-6)
d["rel_level"] = (d["pred_mean"] - d["floor_c"]) / span
d["at_floor"] = np.isclose(d["score"], d["floor_c"]) & (d["floor_c"] > 0)
d["z"] = (d["score"] - d["pred_mean"]) / d["pred_sd"]
d["post_share"] = (d["mu_sd"] / d["pred_sd"]) ** 2        # share of predictive var from mu uncertainty

def s(x):
    x = np.asarray(x)
    return pd.Series({"n": len(x), "mean": x.mean().round(3), "var": x.var().round(4),
                      "<.05": (x < .05).mean().round(3), ">.95": (x > .95).mean().round(3),
                      "in90": ((x > .05) & (x < .95)).mean().round(3)})

def by(col, bins=None, q=None, top=None):
    g = d[col]
    if q: g = pd.qcut(g, q, duplicates="drop")
    elif bins is not None: g = pd.cut(g, bins)
    t = d.groupby(g, observed=True)["pit"].apply(s).unstack()
    if top: t = t.sort_values("n", ascending=False).head(top)
    print(f"\n== {col}\n{t.to_string()}")

print("uniform: var 0.0833, <.05 0.05, >.95 0.05, in90 0.90")
print("ALL\n", s(d.pit).to_string())
by("items")
by("rel_level", bins=[-1, .1, .3, .5, .7, .9, 1.01, 5])
by("at_floor")
by("phi_b", q=5)
by("post_share", q=5)
by("n_obs_bench", q=4)
by("n_obs_model", bins=[0, 3, 6, 10, 20, 1000])
by("category", top=12)
d["year"] = d["release_date"].dt.year
by("year")
d["has_stderr"] = d["stderr"].notna()
by("has_stderr")
d["src"] = d["source"].str.slice(0, 45)
by("src", top=14)
print("\nz residual quantiles:", d["z"].quantile([.005, .025, .05, .25, .5, .75, .95, .975, .995]).round(2).to_dict())
print("z skew", round(d["z"].skew(), 2), "kurt", round(d["z"].kurt(), 2))
d.to_csv(sys.argv[1].replace(".csv", "_aug.csv"), index=False)
