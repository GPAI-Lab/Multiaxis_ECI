"""Rebuild the fit's data and model from the frozen code (read only)."""
import os,sys,io,contextlib,json
O="/private/tmp/claude-502/s/636559343959/scratchpad/conv_method/"
os.environ.setdefault("PYTENSOR_FLAGS",f"base_compiledir={O}ptc"); os.environ.setdefault("NUMBA_CACHE_DIR",O+"nbc")
os.environ.setdefault("OMP_NUM_THREADS","1"); sys.dont_write_bytecode=True
B="../traces_backup/"
S=B+"flagship_20261215_code"; sys.path.insert(0,S+"/2_model"); T=B+"flagship_20261215_50chains.nc"
os.environ.setdefault("MBF_ROOT","../Model_Benchmark_forecasting")
import numpy as np, xarray as xr
def spec_data():
    from multiaxis_eci.analysis.fitspec import FitSpec
    from multiaxis_eci.lineage import build_lineage_structure
    a=dict(xr.open_dataset(T,group="posterior").attrs); keep=json.loads(a["mirt_spec"])
    import dataclasses
    f={x.name for x in dataclasses.fields(FitSpec)}; spec=FitSpec(**{k:v for k,v in keep.items() if k in f})
    with contextlib.redirect_stdout(io.StringIO()): data,floor_c,n_eff=spec.load_data()
    return spec,data,floor_c,build_lineage_structure(data.mlookup),a
def model():
    from multiaxis_eci.models.mirt import build_mirt_model
    from multiaxis_eci import data as D
    spec,data,floor_c,lin,a=spec_data()
    m=build_mirt_model(data,spec.K,loading_prior=spec.loading_prior,lineage=lin,lineage_bm=spec.lineage_bm,effort_means=spec.effort_means,floor_c=floor_c,
      ceiling_noise=spec.ceiling_noise,known_ceiling=D.load_benchmark_ceilings(data),ceiling_lower=D.load_observed_best(data),binomial_n=spec.binomial_n(data),
      floor_censor=spec.floor_censor,effort_noise=spec.effort_noise,pooled_noise=spec.pooled_noise,sigma_b_floor=spec.sigma_b_floor,theta_skew=spec.theta_skew)
    return m,spec,data,floor_c,lin
