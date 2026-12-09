"""Grouped cross-validation and speaker-level paired bootstrap for all evaluations."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_predict(X, y, train, test, speakers, clip):
    def predict(fit, val, alpha):
        reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="cholesky"))
        pred = reg.fit(X[fit], y[fit]).predict(X[val])
        return np.clip(pred, 0, 10) if clip else pred

    folds = list(GroupKFold(5).split(train, groups=speakers[train]))
    losses = {}
    for alpha in (1000, 100, 10, 1, 0.1):
        errors = [
            abs(y[train[v]] - predict(train[t], train[v], alpha)) for t, v in folds
        ]
        losses[alpha] = np.concatenate(errors).mean()
    best = min(losses, key=losses.get)
    return predict(train, test, best), best


def compare(df, left, right):
    delta = abs(df[left] - df.target) - abs(df[right] - df.target)
    groups = delta.groupby(df.speaker).agg(["sum", "count"]).to_numpy()
    picks = np.random.default_rng(42).integers(len(groups), size=(2000, len(groups)))
    sums = groups[picks].sum(axis=1)
    lo, hi = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
    return dict(left=left, right=right, delta=delta.mean(), low=lo, high=hi)
