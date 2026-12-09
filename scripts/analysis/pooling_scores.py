"""Paired mean vs mean+std comparison, using the previous mean-only predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analysis.mfa_ab_probes import SOURCE, load_inputs
from scripts.regression import compare, fit_predict

ROOT = Path(__file__).resolve().parents[2]

OUT = SOURCE / "pooling"


def main():
    rows, mean = load_inputs()
    std = np.stack([np.load(OUT / "std" / f"{uid}.npy") for uid in rows.id])
    if std.shape != mean.shape or not np.isfinite(std).all() or np.any(std < 0):
        raise ValueError("Invalid cached standard deviations")
    pooled = np.column_stack([mean, std])
    scores = json.loads((ROOT / "inputs/meta/scores.json").read_text())
    speakers = rows.speaker.to_numpy()
    metrics, contrasts = [], []
    for task in ("C", "M", "rate", "fluency"):
        print(f"평가 {task}", flush=True)
        rating = task == "fluency"
        y = (
            np.array([scores[i]["fluency"] for i in rows.id])
            if rating
            else rows[task].to_numpy()
        )
        eligible = rows.C.gt(0) if task == "M" else np.ones(len(rows), dtype=bool)
        train = np.flatnonzero(eligible & rows.split.eq("train"))
        test = np.flatnonzero(eligible & rows.split.eq("test"))
        source = (
            SOURCE / "predictions.csv"
            if rating
            else SOURCE / "probes" / f"predictions_{task}.csv"
        )
        prior = pd.read_csv(source, dtype={"id": str, "speaker": str})
        frame = rows.iloc[test][["id", "speaker", "C"]].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            frame[["id", "speaker"]], prior[["id", "speaker"]]
        )
        np.testing.assert_allclose(y[test], prior.target)
        frame["target"] = y[test]
        frame["mean"] = prior["MFA_B" if rating else "B"]
        frame["median"] = prior["median"]
        frame["mean_std"], alpha = fit_predict(pooled, y, train, test, speakers, rating)
        subsets = {"all": frame}
        if task == "C":
            subsets.update(zero=frame[frame.C == 0], positive=frame[frame.C > 0])
        for label, group in subsets.items():
            for model in ("median", "mean", "mean_std"):
                metrics.append(
                    dict(
                        task=task,
                        subset=label,
                        model=model,
                        n=len(group),
                        speakers=group.speaker.nunique(),
                        mae=(group[model] - group.target).abs().mean(),
                        selected_alpha=alpha if model == "mean_std" else None,
                    )
                )
            for left in ("mean", "median"):
                contrasts.append(
                    dict(task=task, subset=label, **compare(group, left, "mean_std"))
                )
        frame.to_csv(OUT / f"predictions_{task}.csv", index=False)
    pd.DataFrame(metrics).to_csv(OUT / "mae.csv", index=False)
    pd.DataFrame(contrasts).to_csv(OUT / "paired_differences.csv", index=False)
    print("완료", OUT)


if __name__ == "__main__":
    main()
