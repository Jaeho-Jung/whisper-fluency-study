"""Evaluate frozen utterance features using the predefined speaker splits."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/full"
def fit_predict(X, y, train, test, speakers, clip):
    def predict(fit, val, alpha):
        reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="cholesky"))
        pred = reg.fit(X[fit], y[fit]).predict(X[val])
        return np.clip(pred, 0, 10) if clip else pred
    folds = list(GroupKFold(5).split(train, groups=speakers[train]))
    losses = {}
    for alpha in (1000, 100, 10, 1, 0.1):
        errors = [abs(y[train[v]] - predict(train[t], train[v], alpha)) for t,v in folds]
        losses[alpha] = np.concatenate(errors).mean()
    best = min(losses, key=losses.get)
    return predict(train, test, best), best

def compare(df, left, right):
    delta = abs(df[left]-df.target) - abs(df[right]-df.target)
    groups = delta.groupby(df.speaker).agg(["sum","count"]).to_numpy()
    picks = np.random.default_rng(42).integers(len(groups),size=(2000,len(groups)))
    sums = groups[picks].sum(axis=1)
    lo,hi = np.quantile(sums[:,0]/sums[:,1], [.025,.975])
    return dict(left=left,right=right,delta=delta.mean(),low=lo,high=hi)

def main():
    rows = pd.read_csv(OUT/"features.csv", dtype={"id":str,"speaker":str})
    scores = json.loads((ROOT/"inputs/meta/scores.json").read_text())
    with np.load(OUT/"vectors.npz") as data:
        assert np.array_equal(data["ids"],rows.id)
        B = data["B"].astype(float)
    assert set(scores)==set(rows.id) and len(rows)==5000
    ages = dict(line.split() for line in (ROOT/"inputs/meta/test/spk2age").read_text().splitlines())
    A = rows[["rate","C","M"]].to_numpy()
    D = rows[["D"]].to_numpy()
    splits = rows.split.to_numpy()
    speakers = rows.speaker.to_numpy()
    assert not set(speakers[splits=="train"]) & set(speakers[splits=="test"])
    metrics, contrasts = [], []
    for task in ["fluency","rate","C","M"]:
        mask = rows.C.to_numpy()>0 if task=="M" else np.ones(len(rows),bool)
        train = np.flatnonzero(mask & (splits=="train"))
        test = np.flatnonzero(mask & (splits=="test"))
        score = task=="fluency"
        if score:
            y = np.array([scores[i]["fluency"] for i in rows.id])
            models = {"A":A,"B":B,"A+B":np.column_stack([A,B])}
            for cols in [["rate"],["C"],["M"],["C","M"]]:
                models["B+"+"+".join(cols)] = np.column_stack([B, rows[cols]])
            pairs = [("A","A+B"),("B","A+B"),("B","B+rate"),("B","B+C"),("B","B+M"),("B+C","B+C+M")]
        else:
            y = rows[task].to_numpy()
            models = {"D":D,"B":B,"D+B":np.column_stack([D,B])}
            pairs = [("D","D+B")]
        df = rows.iloc[test][["id","speaker","C"]].rename(columns={"C":"pause_count"}).reset_index(drop=True)
        df["target"] = y[test]
        df["median"] = np.median(y[train])
        alphas = {"median":None}
        for name,X in models.items():
            df[name], alphas[name] = fit_predict(X,y,train,test,speakers,score)
        for name,alpha in alphas.items():
            err = abs(df[name]-df.target)
            metrics.append(dict(task=task,model=name,alpha=alpha,n=len(df),
                                speakers=df.speaker.nunique(),mae=err.mean(),
                                speaker_mae=err.groupby(df.speaker).mean().mean(),
                                positive_pause_mae=err[df.pause_count>0].mean()))
        contrasts.extend(dict(task=task,**compare(df,l,r)) for l,r in pairs)
        df.to_csv(OUT/f"predictions_{task}.csv",index=False)
        if score:
            age_group = df.speaker.map(lambda s:"child" if int(ages[s])<18 else "adult")
            by_age = df[["median","A","B","A+B"]].sub(df.target,axis=0).abs().groupby(age_group).mean()
            by_age["n"] = age_group.value_counts()
            by_age.to_csv(OUT/"mae_by_age.csv")
            df.target.value_counts().sort_index().to_csv(OUT/"test_score_counts.csv")
            diff = abs(df.A-df.target)-abs(df.B-df.target)
            order = diff.sort_values().index
            mid = (diff-diff.median()).abs().nsmallest(2).index
            df.loc[[*order[:3],*order[-3:],*mid]].to_csv(OUT/"listening_cases.csv",index=False)
            print("A wins, B wins, ties, median eA-eB:",(diff<0).sum(),(diff>0).sum(),(diff==0).sum(),diff.median())
    pd.DataFrame(metrics).to_csv(OUT/"mae.csv",index=False)
    pd.DataFrame(contrasts).to_csv(OUT/"paired_differences.csv",index=False)

if __name__=="__main__":
    main()
