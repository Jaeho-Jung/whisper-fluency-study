"""Read timing measures from frozen, MFA-cropped Whisper vectors."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.regression import compare, fit_predict

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "results/mfa_ab"
OUT = SOURCE / "probes"


def load_inputs():
    rows = pd.read_csv(SOURCE / "measurements.csv", dtype={"id": str, "speaker": str})
    manifest = pd.read_csv(
        ROOT / "results/full/features.csv", dtype={"id": str, "speaker": str}
    )
    keys = ["id", "speaker", "split"]
    if not rows[keys].equals(manifest[keys]) or not rows.id.is_unique:
        raise ValueError("Measurement IDs or speaker splits differ from manifest")
    rows = rows.loc[rows.status.eq("ok")].reset_index(drop=True)
    if (
        set(rows.split) != {"train", "test"}
        or rows.groupby("speaker").split.nunique().max() != 1
    ):
        raise ValueError("Invalid speaker split")
    vectors = []
    columns = ["first", "last", "rate", "C", "M"]
    for row in rows.itertuples():
        with np.load(SOURCE / "features" / f"{row.id}.npz") as archive:
            record = json.loads(archive["record"].item())
            if record["key"] != row.id or record["status"] != "ok":
                raise ValueError(f"Feature ID/status mismatch: {row.id}")
            np.testing.assert_allclose(
                [record[k] for k in columns], [getattr(row, k) for k in columns]
            )
            vector = archive["B"]
            if vector.shape != (512,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid B: {row.id}")
            vectors.append(vector)
    rows["D"] = rows["last"] - rows["first"]
    if not (rows.D > 0).all() or not np.isfinite(rows[columns]).all().all():
        raise ValueError("Invalid timing measures")
    return rows, np.stack(vectors).astype(float)


def main(check_only):
    rows, vectors = load_inputs()
    print(
        rows.groupby("split").agg(
            utterances=("id", "size"),
            speakers=("speaker", "nunique"),
            positive_pauses=("C", lambda x: (x > 0).sum()),
        )
    )
    if check_only:
        return
    OUT.mkdir(exist_ok=True)
    speakers = rows.speaker.to_numpy()
    duration = rows[["D"]].to_numpy()
    models = {"D": duration, "B": vectors, "D+B": np.column_stack([duration, vectors])}
    metrics, contrasts = [], []
    for task in ("rate", "C", "M"):
        keep = rows.C.gt(0) if task == "M" else np.ones(len(rows), dtype=bool)
        train = np.flatnonzero(keep & rows.split.eq("train"))
        test = np.flatnonzero(keep & rows.split.eq("test"))
        y = rows[task].to_numpy()
        if len(np.unique(speakers[train])) < 5 or len(test) == 0:
            raise ValueError(f"Insufficient eligible data: {task}")
        if rows.iloc[test].speaker.nunique() < 5 or np.unique(y[test]).size < 2:
            print(f"{task}: limited test variation or speaker coverage")
        df = (
            rows.iloc[test][["id", "speaker", "C"]]
            .rename(columns={"C": "pause_count"})
            .copy()
        )
        df["target"] = y[test]
        df["median"] = np.median(y[train])
        alphas = {"median": None}
        for name, X in models.items():
            print(f"{task} / {name}", flush=True)
            df[name], alphas[name] = fit_predict(X, y, train, test, speakers, False)
        for name, alpha in alphas.items():
            error = (df[name] - df.target).abs()
            positive = df.pause_count.gt(0)
            metrics.append(
                dict(
                    task=task,
                    model=name,
                    alpha=alpha,
                    train=len(train),
                    test=len(test),
                    test_speakers=df.speaker.nunique(),
                    n_positive=int(positive.sum()),
                    mae=error.mean(),
                    mae_positive=error[positive].mean(),
                    mae_zero=error[~positive].mean(),
                )
            )
        for left, right in [("median", "B"), ("D", "D+B")]:
            contrasts.append(dict(task=task, **compare(df, left, right)))
        df.to_csv(OUT / f"predictions_{task}.csv", index=False)
    pd.DataFrame(metrics).to_csv(OUT / "mae.csv", index=False)
    pd.DataFrame(contrasts).to_csv(OUT / "paired_differences.csv", index=False)
    print("완료", OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    main(parser.parse_args().check_only)
