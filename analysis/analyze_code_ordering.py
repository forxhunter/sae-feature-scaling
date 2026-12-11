#!/usr/bin/env python3
"""Ordering of the ten released codes under each scaling convention (A1 of outputs/prereg_round5.md).

No probe is fitted. The script reads the per-assay held-out R2 of the ten released codes
under random folds (fold permutation 11) from the stored tables of studies 13, 15, 22 and
24 and compares the ordering of the codes under z-scoring, under centring and under the
convention selected on validation ("nested").

Reported for each pair of conventions:
    Kendall tau between the orderings of the ten median R2;
    pairs of codes (of 45) whose order differs, by medians and by the majority of assays;
    assays in which the code with the highest R2 differs;
    assays in which that code is an L1 code, under each convention;
    loss in R2 under the second convention from choosing the code by the first.
Intervals are 95% percentile intervals over 10,000 resamples of whole proteins (seed 0).

For the four codes that have fold permutations 12 and 13 (the L1 codes and the Top-k code of
block 60) the medians are listed per permutation.

Writes outputs/round5_ordering.csv and outputs/round5_ordering.txt.
"""
from __future__ import annotations

import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from analyze_inference_revision import protein_of

HERE = Path(__file__).resolve().parent
O = Path(os.environ.get("RESULTS_DIR", HERE / "outputs"))
CONVS = ("z", "center", "nested")
REPS = 10000


def load():
    a = pd.read_csv(O / "study13_wide_r2.csv").set_index("assay")
    b = pd.read_csv(O / "study15_wide_r2.csv").set_index("assay")
    c = pd.read_csv(O / "round3_study22_wide_r2.csv").set_index("assay")
    d = pd.read_csv(O / "round3_study24_wide_r2.csv").set_index("assay")
    out = {}
    for conv in CONVS:
        t = {}
        for L in (18, 24, 30):
            t[f"L1 InterPLM {L}"] = b[f"{L}|sae|{conv}"]
        for L in (20, 40):
            t[f"Topk ESMC {L}"] = c[f"{L}|topk|{conv}|random"]
        t["Topk ESMC 60"] = a[f"topk|{conv}|random|11"]
        t["Topk ESMC 70"] = c[f"70|topk|{conv}|random"]
        for L in (16, 24, 32):
            t[f"Topk InterProt {L}"] = d[f"{L}|topk|{conv}|random"]
        out[conv] = pd.DataFrame(t).loc[a.index]
        assert out[conv].shape == (84, 10) and not out[conv].isna().any().any()
    return out


def stats(A, B):
    """A, B: arrays (assays, codes) under the first and the second convention."""
    ma, mb = np.median(A, axis=0), np.median(B, axis=0)
    n, k = A.shape
    pairs = list(itertools.combinations(range(k), 2))
    flips = sum(np.sign(ma[i] - ma[j]) != np.sign(mb[i] - mb[j]) for i, j in pairs)
    maj = sum(((A[:, i] > A[:, j]).mean() > 0.5) != ((B[:, i] > B[:, j]).mean() > 0.5) for i, j in pairs)
    ba, bb = A.argmax(axis=1), B.argmax(axis=1)
    loss = B.max(axis=1) - B[np.arange(n), ba]
    return dict(tau=kendalltau(ma, mb).statistic, flips=flips, maj_flips=maj,
                differ=float((ba != bb).mean()), l1_first=float((ba < 3).mean()),
                l1_second=float((bb < 3).mean()), loss_median=float(np.median(loss)),
                loss_mean=float(loss.mean()), loss_max=float(loss.max()))


def main() -> None:
    w = load()
    names = list(w["z"].columns)
    assert [n.startswith("L1") for n in names] == [True] * 3 + [False] * 7
    prot = np.array([protein_of(a) for a in w["z"].index])
    uniq = np.unique(prot)
    rows_of = {u: np.flatnonzero(prot == u) for u in uniq}
    out = []
    P = out.append
    P(f"assays: {len(prot)}; proteins: {len(uniq)}; codes: {len(names)}")
    tab = pd.DataFrame({c: w[c].median() for c in CONVS})
    for c in CONVS:
        tab[f"rank_{c}"] = tab[c].rank(ascending=False).astype(int)
    tab.index.name = "code"
    tab.to_csv(O / "round5_ordering.csv")
    P("\n== Median R2 and rank of each released code, random folds, permutation 11")
    for n, r in tab.iterrows():
        P(f"{n:20s} z {r.z:+.4f} (rank {int(r.rank_z)})  center {r.center:+.4f} (rank {int(r.rank_center)})  "
          f"nested {r.nested:+.4f} (rank {int(r.rank_nested)})")
    for c in CONVS:
        P(f"range of the ten medians under {c}: {tab[c].min():+.4f} to {tab[c].max():+.4f} "
          f"(spread {tab[c].max() - tab[c].min():.4f})")
        top = tab[c][3:]
        P(f"range of the seven Top-k medians under {c}: {top.min():+.4f} to {top.max():+.4f}")
    rng = np.random.default_rng(0)
    draws = [np.concatenate([rows_of[u] for u in rng.choice(uniq, len(uniq), True)]) for _ in range(REPS)]
    for first, second in (("z", "nested"), ("z", "center"), ("center", "nested")):
        A, B = w[first].values, w[second].values
        s = stats(A, B)
        boot = pd.DataFrame([stats(A[i], B[i]) for i in draws])
        lo, hi = boot.quantile(0.025), boot.quantile(0.975)
        n = len(prot)
        P(f"\n== Ordering under {first} against {second}")
        P(f"Kendall tau of the ten medians: {s['tau']:+.3f} [{lo.tau:+.3f}, {hi.tau:+.3f}]")
        P(f"pairs whose order differs, by medians: {s['flips']} of 45 [{lo.flips:.0f}, {hi.flips:.0f}]")
        P(f"pairs whose order differs, by majority of assays: {s['maj_flips']} of 45 "
          f"[{lo.maj_flips:.0f}, {hi.maj_flips:.0f}]")
        P(f"assays in which the best code differs: {round(s['differ'] * n)} of {n} "
          f"({100 * s['differ']:.1f}% [{100 * lo.differ:.1f}, {100 * hi.differ:.1f}])")
        P(f"assays in which the best code is an L1 code under {first}: {round(s['l1_first'] * n)} of {n} "
          f"({100 * s['l1_first']:.1f}% [{100 * lo.l1_first:.1f}, {100 * hi.l1_first:.1f}])")
        P(f"assays in which the best code is an L1 code under {second}: {round(s['l1_second'] * n)} of {n} "
          f"({100 * s['l1_second']:.1f}% [{100 * lo.l1_second:.1f}, {100 * hi.l1_second:.1f}])")
        P(f"loss in R2 under {second} from choosing the code by {first}: median {s['loss_median']:.4f} "
          f"[{lo.loss_median:.4f}, {hi.loss_median:.4f}], mean {s['loss_mean']:.4f} "
          f"[{lo.loss_mean:.4f}, {hi.loss_mean:.4f}], maximum {s['loss_max']:.3f}")
    # The seven Top-k codes alone: does z-scoring reorder codes that it affects little?
    for first, second in (("z", "nested"), ("center", "nested")):
        ma, mb = w[first].iloc[:, 3:].median(), w[second].iloc[:, 3:].median()
        P(f"\nKendall tau of the seven Top-k medians, {first} against {second}: "
          f"{kendalltau(ma, mb).statistic:+.3f}")
    P("\n== Fold permutations 11, 12, 13: median R2 of the four codes that have them")
    a = pd.read_csv(O / "study13_wide_r2.csv").set_index("assay")
    b = pd.read_csv(O / "study15_wide_r2.csv").set_index("assay")
    e = pd.read_csv(O / "round3_study21_wide_r2.csv").set_index("assay")
    for conv in ("z", "nested"):
        for seed in (11, 12, 13):
            v = {f"L1 InterPLM {L}": (b[f"{L}|sae|{conv}"] if seed == 11 else e[f"{L}|sae|{conv}|random|{seed}"]).median()
                 for L in (18, 24, 30)}
            v["Topk ESMC 60"] = a[f"topk|{conv}|random|{seed}"].median()
            order = sorted(v, key=v.get, reverse=True)
            P(f"{conv:6s} permutation {seed}: " + "  ".join(f"{n} {x:+.4f}" for n, x in v.items())
              + f"  | Topk ESMC 60 is rank {order.index('Topk ESMC 60') + 1} of 4")
    (O / "round5_ordering.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
