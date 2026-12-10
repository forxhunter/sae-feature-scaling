#!/usr/bin/env python3
"""Checks on the code of the round-4 runs (studies 25 and 26), on the pattern of test_round3.py.

    python test_round4.py        # exit 1 on any failure

The probe of study26 is tested on synthetic data on the CPU: against scikit-learn, for the
identity between no scaling and centring that the analysis relies on, and with a control
in which the comparison must fail. The stored results are checked for internal
consistency: the selected C is the one with the smallest validation log-loss, the stored
accuracy equals the per-protein counts, and the Holm values of the third family equal a
recomputation.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import study26_residue_probes as s26
from analyze_inference_revision import holm

s26.DEV = "cpu"                      # fit() reads the module global when it is called
O = Path(__file__).resolve().parent / "outputs"
FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}{'' if ok else '  ' + detail}")
    if not ok:
        FAILED.append(name)


def synthetic(seed=0, n=900, d=40):
    """Three classes; a third of the columns are sparse and nonnegative, as in an SAE code."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[:, : d // 3] = np.maximum(X[:, : d // 3] - 1.5, 0)          # active on about 7% of rows
    X[:, 0] *= 1e-3                                               # one weakly active column
    y = (X @ rng.normal(size=(d, 3)) + rng.gumbel(size=(n, 3))).argmax(1)
    return X, y


def sk_fit(F, y, C):
    from sklearn.linear_model import LogisticRegression
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LogisticRegression(C=C, tol=1e-10, max_iter=20000).fit(F, y)
    p = m.predict_proba(F)
    obj = -C * np.log(p[np.arange(len(y)), y]).sum() + 0.5 * (m.coef_ ** 2).sum()
    return m, obj


def ours(X, y, m, s, C):
    Xt, yt = torch.tensor(X), torch.tensor(y)
    W, b, info = s26.fit(Xt, yt, torch.tensor(m), torch.tensor(s), C)
    z = s26.logits(Xt, torch.tensor(m), torch.tensor(s), W, b)
    return z.argmax(1).numpy(), torch.softmax(z, 1).numpy(), info


def stats(X):
    m = X.astype(np.float64).mean(0)
    sd = X.astype(np.float64).std(0)
    return m, sd


def test_fit_matches_scikit_learn():
    X, y = synthetic()
    m, sd = stats(X)
    worst, agree = 0.0, 1.0
    for s in (np.ones_like(sd), 1 / sd):
        for C in (0.01, 1.0):
            pred, _, info = ours(X, y, m, s, C)
            model, obj = sk_fit((X - m) * s, y, C)
            worst = max(worst, abs(info["obj"] - obj) / obj)
            agree = min(agree, float((pred == model.predict((X - m) * s)).mean()))
    check("fit: objective within 1e-6 of scikit-learn, relative", worst < 1e-6, f"{worst:.2e}")
    check("fit: at least 99.5% of the predictions equal scikit-learn's", agree >= 0.995, f"{agree:.4f}")


def test_sparse_input_gives_the_same_fit():
    X, y = synthetic(1)
    m, sd = stats(X)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    a = s26.fit(Xt, yt, torch.tensor(m), torch.tensor(1 / sd), 0.1)[2]["obj"]
    b = s26.fit(Xt.to_sparse_csr(), yt, torch.tensor(m), torch.tensor(1 / sd), 0.1)[2]["obj"]
    check("fit: a CSR input gives the objective of the dense input", abs(a - b) / a < 1e-6, f"{a} {b}")


def test_no_scaling_equals_centring():
    """With an unpenalized intercept, a fit on uncentred features is the centred fit."""
    X, y = synthetic(2)
    m, sd = stats(X)
    _, p, _ = ours(X, y, m, np.ones_like(sd), 0.1)
    model, _ = sk_fit(X.astype(np.float64), y, 0.1)               # uncentred
    diff = float(np.abs(p - model.predict_proba(X.astype(np.float64))).max())
    check("no scaling and centring give the same probabilities (within 1e-4)", diff < 1e-4, f"{diff:.2e}")


def test_comparison_can_fail():
    """Negative control: a z-scored fit must not pass as the unscaled one."""
    X, y = synthetic(3)
    m, sd = stats(X)
    _, _, info = ours(X, y, m, 1 / sd, 0.1)
    _, obj = sk_fit(X - m, y, 0.1)
    rel = abs(info["obj"] - obj) / obj
    check("control: the z-scored objective differs from the unscaled one by more than 1e-3",
          rel > 1e-3, f"{rel:.2e}")


def test_stored_results_are_consistent():
    bad_sel, bad_acc, n = 0, 0.0, 0
    for name in ("study26", "study26_wide"):
        for f in sorted((O / name).glob("seed*_n*[0-9].csv")):
            d = pd.read_csv(f)
            for _, g in d.groupby(["rep", "conv"]):
                n += 1
                best = g.loc[g.val_ll.idxmin()]
                bad_sel += int(not bool(best.selected)) + int(g.selected.sum() != 1)
            p = pd.read_csv(f.with_name(f.stem + "_proteins.csv"))
            keys = [c for c in ("rep", "conv", "which", "C") if c in p.columns]
            agg = p.groupby(keys)[["n", "correct"]].sum()
            acc = (agg.correct / agg.n).rename("acc").reset_index()
            sel = d[d.selected.astype(bool)].merge(acc[acc.which == "selected"], on=["rep", "conv"])
            bad_acc = max(bad_acc, float((sel.test_acc - sel.acc).abs().max()))
    check(f"stored runs: in each of {n} arms the selected C has the smallest validation log-loss",
          bad_sel == 0 and n == 2 * 15 * 16, f"{bad_sel} of {n}")
    check("stored runs: test accuracy equals the per-protein counts (within 1e-9)",
          bad_acc < 1e-9, f"{bad_acc:.2e}")


def test_third_family():
    t = pd.read_csv(O / "round4_tests.csv")
    ok = len(t) == 20 and np.allclose(holm(list(t.p)), t.p_holm) and int((t.p_holm < 0.05).sum()) == 17
    check("third family: 20 tests, Holm values recomputed, 17 below 0.05", ok)
    wrong = list(t.p)
    wrong[0] = 0.9
    check("control: a changed p value changes the Holm values",
          not np.allclose(holm(wrong), t.p_holm))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print(f"\n{len(FAILED)} failure(s)")
    sys.exit(1 if FAILED else 0)
