"""Compare both feature definitions on the same successful utterances."""
import json
import numpy as np
import pandas as pd
from scripts.regression import fit_predict, compare
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "results/full"

OUT = ROOT / "results/mfa_ab"


def main():
    rows = pd.read_csv(FULL / "features.csv", dtype={"id": str, "speaker": str})
    records = []
    vectors = []
    for uid in rows.id:
        with np.load(OUT / "features" / (uid + ".npz")) as z:
            record = json.loads(z["record"].item())
            assert record["key"] == uid
            records.append(record)
            if record["status"] == "ok":
                vectors.append(z["B"])
    mfa = pd.DataFrame(records)
    status = rows[["id", "split", "speaker"]].join(mfa.drop(columns="key"))
    status.to_csv(OUT / "measurements.csv", index=False)
    mask = mfa.status.eq("ok").to_numpy()
    with np.load(FULL / "vectors.npz") as z:
        assert np.array_equal(z["ids"], rows.id)
        old_b = z["B"][mask].astype(float)
    rows = rows[mask].reset_index(drop=True)
    a_old = rows[["rate", "C", "M"]].to_numpy()
    a_new = mfa.loc[mask, ["rate", "C", "M"]].to_numpy(dtype=float)
    b_new = np.stack(vectors).astype(float)
    scores = json.loads((ROOT / "inputs/meta/scores.json").read_text())
    y = np.array([scores[i]["fluency"] for i in rows.id])
    train = np.flatnonzero(rows.split == "train")
    test = np.flatnonzero(rows.split == "test")
    speakers = rows.speaker.to_numpy()
    assert not set(speakers[train]) & set(speakers[test])
    df = rows.loc[test, ["id", "speaker"]].reset_index(drop=True)
    df["target"] = y[test]
    df["median"] = np.median(y[train])
    models = {
        "VAD_A": a_old,
        "VAD_B": old_b,
        "VAD_AB": np.column_stack([a_old, old_b]),
        "MFA_A": a_new,
        "MFA_B": b_new,
        "MFA_AB": np.column_stack([a_new, b_new]),
    }
    alphas = {"median": None}
    for name, X in models.items():
        df[name], alphas[name] = fit_predict(X, y, train, test, speakers, True)
    summary = pd.DataFrame(
        [
            dict(
                model=k,
                alpha=v,
                mae=abs(df[k] - df.target).mean(),
                train=len(train),
                test=len(test),
                test_speakers=df.speaker.nunique(),
            )
            for k, v in alphas.items()
        ]
    )
    pairs = [
        ("MFA_A", "MFA_B"),
        ("MFA_A", "MFA_AB"),
        ("MFA_B", "MFA_AB"),
        ("VAD_B", "MFA_B"),
        ("VAD_A", "MFA_A"),
        ("VAD_AB", "MFA_AB"),
    ]
    contrasts = pd.DataFrame([compare(df, l, r) for l, r in pairs])
    df.to_csv(OUT / "predictions.csv", index=False)
    summary.to_csv(OUT / "mae.csv", index=False)
    contrasts.to_csv(OUT / "paired_differences.csv", index=False)
    print(
        status.groupby(["split", "status"]).size(),
        summary.to_string(index=False),
        contrasts.to_string(index=False),
        sep="\n",
    )
    print("완료", OUT / "mae.csv")


if __name__ == "__main__":
    main()
