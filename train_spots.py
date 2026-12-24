"""Train the small model that judges possible "added here" spots.

    .venv\\Scripts\\python train_spots.py

spot_examples.csv holds one line per possible spot: set, right (1) or wrong (0),
weight, and the measurements from where_added.py (FEATURES). The model is a logistic
regression on the measurements and all pairs of them (model_input), so it is just a
list of weights, saved in spot_model.py.
Every set is also judged by a model trained without it; those are the numbers that
count, because they show how it does on manuals it has never seen.

arrow_examples.csv is the same for spots at the arrows of callouts (TIP_FEATURES; pick:
the one the rules chose). Its smaller model only says if the rules' choice is sure enough.
"""

from __future__ import annotations

import csv
import os

import numpy as np

from where_added import FEATURES, MIN_SURE_ARROW, TIP_FEATURES, model_input

HERE = os.path.dirname(os.path.abspath(__file__))


def sigmoid(v):
    return 1 / (1 + np.exp(-np.clip(v, -30, 30)))


def fit(X, y, w, l2=5.0, l2_pairs=200.0):
    """(mean, spread, weights with the constant last)."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = model_input(X, mu, sd)
    n = X.shape[1]
    b, D = np.zeros(A.shape[1]), np.diag(np.r_[np.full(n, l2), np.full(A.shape[1] - n - 1, l2_pairs), 1e-6])
    for _ in range(30):
        p = sigmoid(A @ b)
        H = (A * (w * p * (1 - p))[:, None]).T @ A + D
        b -= np.linalg.solve(H, A.T @ (w * (p - y)) + D @ b)
    return mu, sd, b


def judge(model, X):
    mu, sd, b = model
    return sigmoid(model_input(X, mu, sd) @ b)


def fit_arrows(X, y, l2=30.0):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A, b = np.c_[(X - mu) / sd, np.ones(len(X))], np.zeros(X.shape[1] + 1)
    D = np.diag(np.r_[np.full(X.shape[1], l2), 1e-6])
    for _ in range(30):
        p = sigmoid(A @ b)
        b -= np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + D, A.T @ (p - y) + D @ b)
    return mu, sd, b


def arrows():
    with open(os.path.join(HERE, "arrow_examples.csv"), encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    sets, pick = np.array([r["set"] for r in rows]), np.array([r["pick"] == "1" for r in rows])
    y, X = np.array([float(r["right"]) for r in rows]), np.array([[float(r[f]) for f in TIP_FEATURES] for r in rows])
    p = np.zeros(len(y))
    for s in sorted(set(sets)):
        out = sets == s
        mu, sd, b = fit_arrows(X[~out], y[~out])
        p[out] = sigmoid(np.c_[(X[out] - mu) / sd, np.ones(out.sum())] @ b)
    low = pick & (p < MIN_SURE_ARROW)
    print(f"arrows: the rules chose {pick.sum()} spots, {int(y[pick].sum())} right; "
          f"{low.sum()} become \"maybe here\", {int(y[low].sum())} of them right")
    return fit_arrows(X, y)


def main():
    with open(os.path.join(HERE, "spot_examples.csv"), encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    sets = np.array([r["set"] for r in rows])
    y, w = (np.array([float(r[k]) for r in rows]) for k in ("right", "weight"))
    X = np.array([[float(r[f]) for f in FEATURES] for r in rows])
    p = np.zeros(len(y))
    for s in sorted(set(sets)):
        out = sets == s
        p[out] = judge(fit(X[~out], y[~out], w[~out]), X[out])
    full = w == 1                                # looked at by a person
    print(f"{full.sum()} labelled spots of {len(set(sets))} sets, {int(y[full].sum())} right")
    for t in (0.6, 0.7, 0.75, 0.8, 0.9):
        k = full & (p >= t)
        print(f"  sure at {t:.0%}: {k.sum()} spots, {y[k].mean():.0%} right")
    mu, sd, b = fit(X, y, w)
    with open(os.path.join(HERE, "spot_model.py"), "w", encoding="utf-8") as fh:
        fh.write('"""Written by train_spots.py: judges possible "added here" spots."""\n\n')
        for name, v in zip(("MEAN", "SPREAD", "WEIGHTS", "ARROW_MEAN", "ARROW_SPREAD", "ARROW_WEIGHTS"),
                           (mu, sd, b, *arrows())):
            fh.write(f"{name} = [\n" + "".join(f"    {x:.5g},\n" for x in v) + "]\n")


if __name__ == "__main__":
    main()
