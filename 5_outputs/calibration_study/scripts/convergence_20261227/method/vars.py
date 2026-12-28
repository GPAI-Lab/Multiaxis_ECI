import xarray as xr, sys
T="../traces_backup/flagship_20261215_50chains.nc"
for g in ["posterior","sample_stats"]:
    d=xr.open_dataset(T,group=g)
    print(g,dict(d.sizes))
    for n,v in d.data_vars.items(): print("  ",n,v.dims,v.shape,v.dtype,v.encoding.get("chunksizes"))
    if g=="posterior": print({k:(str(v)[:200]) for k,v in d.attrs.items()})
