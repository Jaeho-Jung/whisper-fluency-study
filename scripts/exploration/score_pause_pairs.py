"""Reconstruct the three previously selected probes; verify original predictions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

parser = argparse.ArgumentParser()
parser.add_argument("--wide", action="store_true")
full = Path("results/full")
out = Path("results/pause_pairs_wide" if parser.parse_args().wide else "results/pause_pairs")
def read(path):
    return pd.read_csv(path,dtype={"id":str,"speaker":str})

rows, edits = read(full/"features.csv"), read(out/"edits.csv")
with np.load(full/"vectors.npz") as z:
    assert np.array_equal(rows.id,z["ids"])
    B=z["B"].astype(float)
edited=np.load(out/"vectors.npy").astype(float)
mae=read(full/"mae.csv")
for target in ["rate","C","M"]:
    mask=(rows.split=="train")
    if target=="M":
        mask &= rows.C>0
    alpha=mae[(mae.task==target)&(mae.model=="B")].alpha.item()
    model=make_pipeline(StandardScaler(),Ridge(alpha=alpha,solver="cholesky"))
    model.fit(B[mask],rows.loc[mask,target])
    old=read(full/f"predictions_{target}.csv")
    idx=pd.Index(rows.id).get_indexer(old.id)
    assert min(idx)>=0 and np.max(abs(old.B-model.predict(B[idx])))<1e-7
    edits["pred_"+target]=model.predict(edited)
edits.to_csv(out/"predictions.csv",index=False)
cols=["C","M","D","rate","pred_C","pred_M","pred_rate"]
one,two=(edits[edits.edit==tag].set_index("id") for tag in ["one","two"])
delta=two[cols]-one[cols]
delta.to_csv(out/"differences.csv")
print(pd.concat([one[cols].mean(),two[cols].mean(),delta.mean()],axis=1))
print(delta.round(3).to_string())
