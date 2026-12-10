#!/usr/bin/env python3
"""Numbers of the per-residue classification probes (E10 of outputs/prereg_round4.md).

Reads outputs/study26/seed{S}_n{N}.csv (one row per representation, convention and C) and
the per-protein files (CB513, for the C selected on validation log-loss and for C = 1).

Accuracy and log-loss are computed over residues: the sum over the test proteins of correct
residues (or of the log-loss) divided by the number of residues. A value for a training size
is the mean over the three draws of training proteins. Intervals are 95% percentile intervals
from a bootstrap over the test proteins (10,000 resamples, seed 0); the same resample is
applied to the three draws and to both arms of a difference.

"none" and "centring" are one model when the intercept is free (study26_residue_probes.py),
and the rows named "none" stand for both.

Output: outputs/study26_numbers.txt, outputs/study26_summary.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import sys

O = Path(__file__).resolve().parent / "outputs"
NAME = sys.argv[1] if len(sys.argv) > 1 else "study26"      # study26 or study26_wide
SIZES = (10, 30, 100, 300, 1000)
REPS = ("dense", "l1", "topk", "preact")
REP_LAB = {"dense": "dense input", "l1": "InterPLM L1 code", "topk": "InterProt Top-k code",
           "preact": "InterProt pre-Top-k code"}
CONVS = ("none", "z", "zclip", "maxabs")
B = 10000
lines = []


def P(s=""):
    print(s)
    lines.append(s)


def load():
    fits = pd.concat([pd.read_csv(f) for f in sorted((O / NAME).glob("seed*_n*[0-9].csv"))],
                     ignore_index=True)
    prot = pd.concat([pd.read_csv(f) for f in sorted((O / NAME).glob("seed*_proteins.csv"))],
                     ignore_index=True)
    return fits, prot


class Boot:
    """Per-protein arrays [seed, protein] for an arm, and bootstrap statistics of them."""

    def __init__(self, prot):
        self.prot = prot
        self.ids = np.sort(prot.protein.unique())
        self.pos = {p: i for i, p in enumerate(self.ids)}
        rng = np.random.default_rng(0)
        self.w = rng.multinomial(len(self.ids), np.full(len(self.ids), 1 / len(self.ids)),
                                 size=B).astype(np.float64)       # resample counts
        self.cache = {}

    def arm(self, size, rep, conv, which):
        key = (size, rep, conv, which)
        if key not in self.cache:
            g = self.prot[(self.prot["size"] == size) & (self.prot.rep == rep) &
                          (self.prot.conv == conv) & (self.prot.which == which)]
            seeds = sorted(g.seed.unique())
            n = np.zeros((len(seeds), len(self.ids)))
            c = np.zeros_like(n)
            l = np.zeros_like(n)
            for a, s in enumerate(seeds):
                h = g[g.seed == s]
                i = h.protein.map(self.pos).values
                n[a, i], c[a, i], l[a, i] = h.n.values, h.correct.values, h.loss.values
            self.cache[key] = (n, c, l)
        return self.cache[key]

    def stat(self, arm, metric, w=None):
        """Mean over draws of the residue-level accuracy or log-loss; w = resample counts."""
        n, c, l = arm
        v = c if metric == "acc" else l
        if w is None:
            return float((v.sum(1) / n.sum(1)).mean())
        return ((w @ v.T) / (w @ n.T)).mean(1)

    def value(self, a, metric):
        x = self.stat(a, metric)
        b = self.stat(a, metric, self.w)
        return x, np.percentile(b, 2.5), np.percentile(b, 97.5)

    def diff(self, a, b, metric):
        x = self.stat(a, metric) - self.stat(b, metric)
        d = self.stat(a, metric, self.w) - self.stat(b, metric, self.w)
        return x, np.percentile(d, 2.5), np.percentile(d, 97.5)


def f(t):
    return f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def main():
    fits, prot = load()
    done = fits.groupby(["seed", "size"]).size()
    P(f"== E10 ({NAME}): per-residue secondary structure, ESM-2 650M layer 24; runs {len(done)} "
      f"(seeds {[int(v) for v in sorted(fits.seed.unique())]}, sizes "
      f"{[int(v) for v in sorted(fits['size'].unique())]}); grid of C "
      f"{fits.C.min():g} to {fits.C.max():g}, {fits.C.nunique()} values")
    nt = fits.groupby("size").n_train.agg(["min", "max"])
    for s, r in nt.iterrows():
        P(f"  training proteins {s}: training residues {int(r['min']):,} to {int(r['max']):,}")
    bt = Boot(prot)
    a0 = bt.arm(SIZES[0], "dense", "none", "selected")
    P(f"  test proteins {len(bt.ids)}, test residues {int(a0[0][0].sum()):,}; share of the "
      f"largest class is printed by the check")

    P("\n== Convergence of the fits (largest absolute gradient of the objective divided by C n)")
    fits["cap"] = fits.iters >= 2000
    # The clipped arm evaluates the z-scored fit again and is not a fit of its own.
    own = fits[fits.conv != "zclip"]
    P(f"  rows {len(fits)}, of which {len(own)} are fits of their own (the clipped arm "
      f"re-evaluates the z-scored fit)")
    for which, g in (("all fits", own), ("fits at the selected C", own[own.selected]),
                     ("fits at C = 1", own[own.C == 1.0])):
        P(f"  {which}: {len(g)}; gradient at most 1e-4 in {100 * (g.grad <= 1e-4).mean():.1f}%, "
          f"at most 1e-3 in {100 * (g.grad <= 1e-3).mean():.1f}%; iteration limit reached in "
          f"{100 * g.cap.mean():.1f}%; largest gradient {g.grad.max():.1e}")
    P("\n== Selected C (fits at the smallest validation log-loss), counts over the three draws")
    sel = fits[fits.selected]
    for rep in REPS:
        for conv in CONVS:
            g = sel[(sel.rep == rep) & (sel.conv == conv)]
            P(f"  {rep:7s} {conv:7s} " + "  ".join(
                f"n={s}: " + ",".join(f"{c:g}" for c in g[g['size'] == s].C) for s in SIZES))
    edge = sel[(sel.C == fits.C.min()) | (sel.C == fits.C.max())]
    P(f"  selected C at an end of the grid: {len(edge)} of {len(sel)} "
      f"({(edge.C == fits.C.min()).sum()} at the smallest, {(edge.C == fits.C.max()).sum()} at the largest)")

    rows, diffs = [], []
    for which in ("selected", "default"):
        for metric, lab in (("acc", "accuracy"), ("ll", "log-loss")):
            P(f"\n== CB513 {lab}, C {which if which == 'selected' else '= 1'}, mean over three draws")
            for size in SIZES:
                P(f"-- {size} training proteins")
                for rep in REPS:
                    vals = {c: bt.value(bt.arm(size, rep, c, which), metric) for c in CONVS}
                    P(f"  {REP_LAB[rep]:26s} " + "  ".join(f"{c} {vals[c][0]:.4f}" for c in CONVS))
                    for c in CONVS:
                        rows.append(dict(which=which, metric=metric, size=size, rep=rep, conv=c,
                                         value=vals[c][0], lo=vals[c][1], hi=vals[c][2]))
                for rep in REPS:
                    arm = lambda c: bt.arm(size, rep, c, which)
                    dd = {"z-none": bt.diff(arm("z"), arm("none"), metric),
                          "zclip-z": bt.diff(arm("zclip"), arm("z"), metric),
                          "zclip-none": bt.diff(arm("zclip"), arm("none"), metric),
                          "maxabs-none": bt.diff(arm("maxabs"), arm("none"), metric)}
                    P(f"  {REP_LAB[rep]}: z - none {f(dd['z-none'])}; clipped - z "
                      f"{f(dd['zclip-z'])}; clipped - none {f(dd['zclip-none'])}; "
                      f"max-abs - none {f(dd['maxabs-none'])}")
                    for name, t in dd.items():
                        diffs.append(dict(which=which, metric=metric, size=size, rep=rep,
                                          contrast=name, value=t[0], lo=t[1], hi=t[2]))
                for c in CONVS:
                    d = bt.arm(size, "dense", c, which)
                    gg = {r: bt.diff(d, bt.arm(size, r, c, which), metric) for r in REPS[1:]}
                    P(f"  under {c}: " + "; ".join(f"dense - {r} {f(t)}" for r, t in gg.items()))
                    for r, t in gg.items():
                        diffs.append(dict(which=which, metric=metric, size=size, rep=r,
                                          contrast=f"dense-code|{c}", value=t[0], lo=t[1], hi=t[2]))
    pd.DataFrame(rows).to_csv(O / f"{NAME}_summary.csv", index=False)
    pd.DataFrame(diffs).to_csv(O / f"{NAME}_diffs.csv", index=False)

    P("\n== Per-draw spread: accuracy at the selected C, each draw")
    for size in SIZES:
        for rep in REPS:
            for c in ("none", "z"):
                n, cc, _ = bt.arm(size, rep, c, "selected")
                P(f"  n={size} {rep} {c}: " + " ".join(f"{v:.4f}" for v in cc.sum(1) / n.sum(1)))

    P("\n== Predictions of the plan (C selected on validation; accuracy unless stated)")
    d = lambda size, rep, a, b, m="acc", w="selected": bt.diff(bt.arm(size, rep, a, w), bt.arm(size, rep, b, w), m)
    P("(a) at 300 and 1,000 proteins, |z - centring| below 0.01 for every representation:")
    for size in (300, 1000):
        P("   " + f"n={size}: " + "; ".join(f"{r} {d(size, r, 'z', 'none')[0]:+.4f}" for r in REPS))
    P("(b) at 10 and 30 proteins, z lowers the L1 code by more than the dense input, and "
      "clipping removes at least half of that difference:")
    for w, lab in (("selected", "C selected"), ("default", "C = 1")):
        for size in (10, 30):
            l1, de = d(size, "l1", "z", "none", "acc", w), d(size, "dense", "z", "none", "acc", w)
            l1c, dec = (d(size, "l1", "zclip", "none", "acc", w),
                        d(size, "dense", "zclip", "none", "acc", w))
            x, y = l1[0] - de[0], l1c[0] - dec[0]
            P(f"   {lab}, n={size}: L1 z - centring {f(l1)}; dense z - centring {f(de)}; difference "
              f"{x:+.4f}; with clipping: L1 {l1c[0]:+.4f}, dense {dec[0]:+.4f}, "
              f"difference {y:+.4f}; share removed by clipping {1 - y / x:.3f}")
    P("(c) at 10 and 30 proteins, the L1 code has a higher log-loss under z than under centring:")
    for size in (10, 30):
        P(f"   n={size}: L1 z - centring, log-loss {f(d(size, 'l1', 'z', 'none', 'll'))}")
    P("(d) the released Top-k code changes by less than the L1 code at every size (z - centring):")
    for size in SIZES:
        P(f"   n={size}: Top-k {d(size, 'topk', 'z', 'none')[0]:+.4f}; L1 {d(size, 'l1', 'z', 'none')[0]:+.4f}; "
          f"pre-Top-k {d(size, 'preact', 'z', 'none')[0]:+.4f}; dense {d(size, 'dense', 'z', 'none')[0]:+.4f}")
    P("Decision rule (L1 code under z trails its centred version by more than 0.02 in accuracy):")
    for w in ("selected", "default"):
        worst = [(d(size, "l1", "z", "none", "acc", w)[0], size) for size in SIZES]
        P(f"   C {w}: " + "; ".join(f"n={s} {v:+.4f}" for v, s in worst) +
          f"; sizes beyond 0.02: {[s for v, s in worst if v < -0.02] or 'none'}")
    worst_any = [(d(size, rep, "z", "none", "acc", w)[0], size, rep, w)
                 for size in SIZES for rep in REPS for w in ("selected", "default")]
    v, s, r, w = min(worst_any)
    P(f"   largest loss of accuracy under z over all representations and sizes: {v:+.4f} "
      f"({r}, n={s}, C {w})")
    (O / f"{NAME}_numbers.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
