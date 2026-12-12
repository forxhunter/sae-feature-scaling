"""Checks of the helpers of audit6_np_probe.py, each with a control that must fail.

Run: python test_audit6.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import audit6_np_probe as A

FAIL = 0


def check(name: str, ok: bool) -> None:
    global FAIL
    FAIL += not ok
    print(("ok    " if ok else "FAIL  ") + name)


def published_ranking(X: np.ndarray, y: np.ndarray) -> list[int]:
    """Literal port of compute_rankings_for_trainset and the sort that follows it in
    get_feature_ranking_l18_folds.py of the audited repository: integer counts in a loop,
    best F1 per latent by idxmax, stable sort by F1."""
    rows = []
    for thr in A.THRESHOLDS.tolist():
        for feat in range(X.shape[1]):
            pred = X[:, feat] > np.float32(thr)
            tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
            fn = int((~pred & (y == 1)).sum())
            prec = (tp / (tp + fp)) if (tp + fp) else 0.0
            rec = (tp / (tp + fn)) if (tp + fn) else 0.0
            rows.append((feat, thr, (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0))
    df = pd.DataFrame(rows, columns=["feature", "threshold", "F1_score"])
    best = df.loc[df.groupby("feature")["F1_score"].idxmax(), ["feature", "F1_score"]]
    best = best.sort_values("feature", ignore_index=True)
    return best.sort_values("F1_score", ascending=False, kind="mergesort")["feature"].tolist()


def main() -> None:
    rng = np.random.default_rng(0)
    n, d = 400, 60
    y = rng.integers(0, 2, n)
    X = (rng.random((n, d)) * (rng.random((n, d)) < 0.3)).astype(np.float32)
    X[:, :10] += (0.5 * y[:, None] * rng.random((n, 10))).astype(np.float32)
    X[:, 20:25] = 0.0                                     # dead latents: ties at F1 = 0
    X[:, 30] = X[:, 31]                                   # an exact tie between two latents

    order, f1 = A.f1_ranking(X, y)
    ref = published_ranking(X, y)
    check("ranking equals a literal port of the published loop", order.tolist() == ref)
    check("control: a ranking with ties broken the other way differs",
          np.argsort(-f1[::-1], kind="stable").tolist() != ref)

    # layer-60 variant: thresholds as fractions of each latent's maximum, published arithmetic
    fmax = X.max(0)
    order60, _ = A.f1_ranking(X, y, fmax)
    f1_all = np.zeros((len(A.THRESHOLDS), d))
    n_pos = int((y == 1).sum())
    for t, thr in enumerate(A.THRESHOLDS):
        cut = np.float32(thr) * fmax
        tp = (X[y == 1] > cut).sum(0).astype(np.float64)
        fp = (X[y == 0] > cut).sum(0).astype(np.float64)
        precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
        recall = tp / n_pos
        denom = precision + recall
        f1_all[t] = np.where(denom > 0, 2 * precision * recall / np.maximum(denom, 1e-12), 0.0)
    w = pd.DataFrame({"feature": np.arange(d), "F1_score": f1_all[f1_all.argmax(0), np.arange(d)]})
    ref60 = w.sort_values("F1_score", ascending=False, kind="mergesort")["feature"].tolist()
    check("layer-60 ranking equals the published arithmetic", order60.tolist() == ref60)
    check("control: relative and absolute thresholds give different rankings", order60.tolist() != order.tolist())

    tr = np.arange(n) < 300
    te = ~tr
    Ztr, Zte, _ = A.scale(X[tr], X[te], "std")
    pipe = Pipeline([("scaler", StandardScaler(with_mean=True, with_std=True)),
                     ("clf", LogisticRegression(max_iter=3000, solver="lbfgs", random_state=A.SEED))]).fit(X[tr], y[tr])
    clf = LogisticRegression(max_iter=3000, solver="lbfgs", random_state=A.SEED).fit(Ztr, y[tr])
    check("std arm gives the predictions of the published Pipeline",
          np.array_equal(pipe.predict(X[te]), clf.predict(Zte)))
    check("std arm gives the decision values of the published Pipeline",
          np.allclose(pipe.decision_function(X[te]), clf.decision_function(Zte), atol=1e-6))

    Xte = X[te].copy()
    Xte[0, 0] = 50.0                                      # one held-out value far above the fitting range
    _, Zc, info = A.scale(X[tr], Xte, "std_clip")
    _, Zs, _ = A.scale(X[tr], Xte, "std")
    hi = A.scale(X[tr], X[tr], "std")[0].max(0)
    check("clipping bounds held-out values by the fitting maximum", bool((Zc <= hi + 1e-6).all()))
    check("clipping changes the planted value and counts it", Zc[0, 0] < Zs[0, 0] and info["n_clipped"] >= 1)
    check("control: without clipping the planted value exceeds the fitting maximum", Zs[0, 0] > hi[0])
    inside = (Zs >= A.scale(X[tr], X[tr], "std")[0].min(0)) & (Zs <= hi)
    check("values inside the fitting range are unchanged by clipping", np.array_equal(Zc[inside], Zs[inside]))

    Ctr, Cte, _ = A.scale(X[tr], X[te], "center")
    check("centring removes the fitting mean and keeps the scale",
          np.allclose(Ctr.mean(0), 0, atol=1e-5) and np.allclose(Cte, X[te] - X[tr].mean(0), atol=1e-5))
    Ntr, Nte, _ = A.scale(X[tr], X[te], "none")
    check("the unscaled arm returns the inputs", Ntr is not None and np.array_equal(Nte, X[te]))

    check("positive ids are keyed by the token before the colon",
          A.seqid_to_ac_key("P01234:5-40") == "P01234" and A.seqid_to_ac_key("sp|Q1|X_Y") == "sp|Q1|X_Y")
    # enzyme-function re-run (audit6_enz_probe.py)
    import audit6_enz_probe as E
    rng = np.random.default_rng(1)
    W = rng.random((40, 200)).astype(np.float32)
    B = E.binarize(W)
    check("the binary input marks the 64 largest pooled values of each protein",
          (B.sum(1) == 64).all() and all(W[i][B[i] == 1].min() >= W[i][B[i] == 0].max() for i in range(40)))
    n = 400
    Xtr = rng.random((n, 6)).astype(np.float32)
    Xtr[:, 0] = 0.0
    Xtr[:2, 0] = 1e-3                                   # column 0: nonzero in 2 of 400 rows, weakly
    Xte = rng.random((5, 6)).astype(np.float32)
    Xte[:, 0] = 0.0
    Xte[0, 0], Xte[1, 3] = 5.0, 50.0                    # planted out-of-range values, rare and frequent column
    Ztr, Zte, info = E.scale(Xtr, Xte, "std")
    ref = StandardScaler().fit(Xtr)
    check("enzyme std arm equals StandardScaler", np.allclose(Zte, ref.transform(Xte)))
    check("the planted values are extreme under standardization", Zte[0, 0] > 1e3 and Zte[1, 3] > 100)
    _, Zc, _ = E.scale(Xtr, Xte, "std_clip")
    check("full clipping bounds both planted values", Zc[0, 0] <= Ztr[:, 0].max() + 1e-6 and Zc[1, 3] <= Ztr[:, 3].max() + 1e-6)
    _, Zr, ir = E.scale(Xtr, Xte, "std_clip_rare")
    check("clipping of rare latents bounds the rare column only",
          Zr[0, 0] <= Ztr[:, 0].max() + 1e-6 and np.isclose(Zr[1, 3], Zte[1, 3]))
    _, Zm, _ = E.scale(Xtr, Xte, "std_clip_common")
    check("clipping of frequent latents bounds the frequent column only",
          Zm[1, 3] <= Ztr[:, 3].max() + 1e-6 and np.isclose(Zm[0, 0], Zte[0, 0]))
    check("control: the two restricted arms differ", not np.allclose(Zr, Zm))
    check("values outside the range are counted by frequency of the latent",
          ir["n_outside_rare"] == 1 and ir["n_outside"] >= 2 and ir["n_above_sqrt_n_rare"] == 1)
    check("control: without the planted rare value no rare-latent value is outside the range",
          E.scale(Xtr, np.where(np.arange(6) == 0, 0.0, Xte).astype(np.float32), "std_clip_rare")[2]["n_outside_rare"] == 0)
    Bm = (rng.random((n + 5, 6)) > 0.5).astype(np.uint8)
    Wall = np.vstack([Xtr, Xte])
    itr, ite = np.arange(n), np.arange(n, n + 5)
    Atr, Ate, ia = E.combined(Wall, Bm, itr, ite, "comb_all")
    Ttr, Tte, it = E.combined(Wall, Bm, itr, ite, "comb_train")
    Ctr, Cte, ic = E.combined(Wall, Bm, itr, ite, "comb_train_clip")
    check("concatenated input: binary block first and unscaled, twelve columns",
          Atr.shape == (n, 12) and np.array_equal(Ate[:, :6], Bm[ite]) and np.array_equal(Ttr[:, :6], Bm[itr]))
    check("comb_all standardizes on all rows", np.allclose(Ate[:, 6:], StandardScaler().fit_transform(Wall)[ite], atol=1e-4))
    check("comb_train standardizes on the training rows", np.allclose(Tte[:, 6:], ref.transform(Xte), atol=1e-3, rtol=1e-4))
    check("control: the two scalers give different held-out values", not np.allclose(Ate[:, 6:], Tte[:, 6:], atol=1e-2))
    check("comb_train_clip bounds the planted values and comb_train does not",
          ic["n_outside"] == 0 and it["n_outside"] >= 2 and Cte[0, 6] <= Ctr[:, 6].max() + 1e-6)
    ex = E.extreme_latents(Xtr, Xte, "padded", 0)
    check("extreme latents are counted by frequency (one rare, one frequent planted)",
          ex["extreme_rare"] == 1 and ex["extreme_common"] == 1 and ex["extreme_values_common"] == 1
          and abs(ex["ratio_median"] - 50.0 / Xtr[:, 3].max()) < 1e-3)
    meta = pd.DataFrame({"ec": ["1.1.1.1"] * 5 + ["2.3.4.5"] * 4 + ["1.1.1.9"]})
    keep, yy = E.labels(meta)
    check("classes below five proteins are dropped at the third EC level", len(keep) == 6 and len(set(yy)) == 1)

    print(f"\n{FAIL} failure(s)")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
