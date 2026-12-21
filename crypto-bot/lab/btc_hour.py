import numpy as np, pandas as pd
k=pd.read_csv("data/tiingo_crypto/btcusd_1h.csv"); k.index=pd.to_datetime(k.date,utc=True)
r=np.log(k.close).diff().dropna(); r=r[r.index>="2018-01-01"]
dev=r[r.index<"2023-01-01"]; hold=r[r.index>="2023-01-01"]
g=lambda x: x.groupby(x.index.hour).agg(["mean","std","count"])
d=g(dev); d["t"]=d["mean"]/d["std"]*np.sqrt(d["count"])
h=g(hold); h["t"]=h["mean"]/h["std"]*np.sqrt(h["count"])
print(pd.DataFrame({"dev_bp":d["mean"]*1e4,"dev_t":d.t,"hold_bp":h["mean"]*1e4,"hold_t":h.t}).round(2))
best=d.t.abs().idxmax(); print("dev最大|t| hour(UTC)",best, "→ holdout t", round(h.t[best],2))
