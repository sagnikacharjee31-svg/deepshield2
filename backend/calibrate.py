"""Calibration, threshold selection and evaluation metrics (numpy only).

Rules this module enforces:
  * the stacker is fitted on TRAIN data only, Platt scaling and thresholds on VALIDATION only,
    and the TEST split is used once, for reporting.
"""
import json
import math
import numpy as np


def logit(S):
    S = np.clip(np.asarray(S, float), 1e-3, 1 - 1e-3)
    return np.log(S / (1 - S))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def _balanced(y):
    return np.where(y == 1, len(y) / (2 * max(1, y.sum())), len(y) / (2 * max(1, (1 - y).sum())))


def fit_logistic(X, y, l2=1.0, steps=2500, lr=0.05):
    """Small L2-regularised, class-balanced logistic regression. Returns (weights, bias)."""
    sw = _balanced(y)
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        g = (sigmoid(X @ w + b) - y) * sw
        w -= lr * (X.T @ g / len(y) + l2 * w / len(y))
        b -= lr * np.mean(g)
    return w, b


def fit_platt(z, y, steps=3000, lr=0.05):
    """Platt scaling: p = sigmoid(a*z + b), fitted on held-out (validation) scores z."""
    w, b = fit_logistic(np.asarray(z, float).reshape(-1, 1), np.asarray(y), l2=0.0, steps=steps, lr=lr)
    return float(w[0]), float(b)


def fit(S, y, names):
    """Fit the stacker on raw per-model scores S (images x models). Used by the in-app 'Train' button.
    Returns weights plus a leave-one-out estimate (a rough check only; use tools/benchmark.py for a real validation)."""
    S, y = np.asarray(S, float), np.asarray(y, int)
    X = logit(S)
    w, b = fit_logistic(X, y)
    loo = np.array([sigmoid(X[i] @ ww + bb) for i in range(len(y))
                    for ww, bb in [fit_logistic(np.delete(X, i, 0), np.delete(y, i), steps=1200)]])
    alone = {n: {"real_ok": float(np.mean(S[y == 0, i] < 0.5)), "fake_ok": float(np.mean(S[y == 1, i] >= 0.5))}
             for i, n in enumerate(names)}
    return {"weights": dict(zip(names, map(float, w))), "bias": float(b),
            "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
            "loo_real_ok": float(np.mean(loo[y == 0] < 0.5)), "loo_fake_ok": float(np.mean(loo[y == 1] >= 0.5)),
            "alone": alone}


def save(summary, path, extra=None):
    out = {"weights": summary["weights"], "bias": summary["bias"], **(extra or {})}
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


# ---------------------------------------------------------------- thresholds
def pick_thresholds(p, y, alpha=0.05):
    """Choose (low, high) on VALIDATION scores p (probability of fake), y (1 = fake).
    high = smallest score where at most `alpha` of REAL images are called fake.
    low  = largest score where at most `alpha` of FAKE images are called real.
    If the classes separate so well that low >= high, use a narrow band around the middle of the gap.
    If they overlap heavily, the band between low and high is wide - that is the honest 'Uncertain' zone."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    u = np.unique(np.r_[0.0, p, 1.0])
    cand = np.r_[u, (u[:-1] + u[1:]) / 2]                      # observed scores AND the gaps between them
    cand.sort()
    real, fake = p[y == 0], p[y == 1]
    high = next((t for t in cand if np.mean(real >= t) <= alpha), 1.0)
    low = next((t for t in cand[::-1] if np.mean(fake <= t) <= alpha), 0.0)
    if low >= high:
        mid = (low + high) / 2
        low, high = mid - 0.05, mid + 0.05
    return _clip_band(low, high)


def _clip_band(low, high):
    low = float(min(max(low, 0.01), 0.94))
    high = float(max(min(high, 0.99), low + 0.05))
    return low, high


# ---------------------------------------------------------------- metrics
def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion k/n."""
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    m = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def _div(a, b):
    return a / b if b else None


def metrics(p, y, low, high):
    """Metrics for the three-way decision (Real / Uncertain / Fake) plus the binary metrics on decided images.
    'Positive' = fake. Uncertain images are counted separately (coverage), not silently dropped."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    pred = np.where(p >= high, 1, np.where(p <= low, 0, -1))          # -1 = uncertain
    conf = {"real": {"real": int(((y == 0) & (pred == 0)).sum()), "uncertain": int(((y == 0) & (pred == -1)).sum()),
                     "fake": int(((y == 0) & (pred == 1)).sum())},
            "fake": {"real": int(((y == 1) & (pred == 0)).sum()), "uncertain": int(((y == 1) & (pred == -1)).sum()),
                     "fake": int(((y == 1) & (pred == 1)).sum())}}
    tn, fp, fn, tp = conf["real"]["real"], conf["real"]["fake"], conf["fake"]["real"], conf["fake"]["fake"]
    decided = tn + fp + fn + tp
    prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
    f1 = _div(2 * prec * rec, prec + rec) if prec and rec else None
    n = len(y)
    forced = (p >= 0.5).astype(int)                                     # no 'uncertain' option, plain 0.5 cut
    return {"n": int(n), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
            "thresholds": {"low": float(low), "high": float(high)},
            "confusion_matrix": conf, "coverage": decided / n if n else None, "uncertain": int((pred == -1).sum()),
            "accuracy_decided": _div(tp + tn, decided), "accuracy_decided_ci95": wilson(tp + tn, decided),
            "precision": prec, "recall": rec, "f1": f1,
            "false_positive_rate": _div(fp, fp + tn), "false_negative_rate": _div(fn, fn + tp),
            "accuracy_at_0.5_no_abstain": float(np.mean(forced == y)) if n else None}
