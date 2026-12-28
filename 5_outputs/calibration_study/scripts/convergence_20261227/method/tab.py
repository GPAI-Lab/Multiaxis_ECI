import sys; sys.path.insert(0,"/private/tmp/claude-502/s/636559343959/scratchpad/conv_method")
from build import *
spec,data,floor_c,lin,a=spec_data()
print(spec); print(data.mlookup.columns.tolist(),data.blookup.columns.tolist())
print(data.mlookup.head(3).to_string())
print({k:getattr(lin,k).shape if hasattr(getattr(lin,k),"shape") else type(getattr(lin,k)) for k in lin.__dataclass_fields__})
import pickle; pickle.dump(dict(ml=data.mlookup,bl=data.blookup,bi=np.asarray(data.bench_idx),mi=np.asarray(data.model_idx),y=np.asarray(data.scores),lin=lin.__dict__ if hasattr(lin,"__dict__") else {k:getattr(lin,k) for k in lin.__dataclass_fields__}),open(O+"data.pkl","wb"))
