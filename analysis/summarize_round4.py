#!/usr/bin/env python3
"""Numbers of the round-4 analyses E8 and E9 (outputs/prereg_round4.md).

E8: the released InterPLM L1 code against its Top-64 cut (stored outputs of study15).
E9: clipping with positions held out for the seven Top-k SAEs (study25), beside the
random-fold values of studies 13, 22 and 24 and the position-held-out gaps to the dense
input of studies 22 and 24.

Statistics as in summarize_study13.py: median paired difference over assays, 95%
protein-bootstrap interval, sign test over proteins. The tests listed in TESTS form the
third Holm family; the correction over the three families together is also printed.

Output: outputs/round4_numbers.txt, outputs/round4_tests.csv, outputs/round4_study25_wide_r2.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analyze_inference_revision import holm
from make_tables_round3 import layer_frames
from summarize_round3 import STRICT, load, wide
from summarize_study13 import contrast, fmt

O = Path(__file__).resolve().parent / "outputs"
MARGIN = 0.0198
SAES = [("esmc", 20), ("esmc", 40), ("esmc", 60), ("esmc", 70),
        ("interprot", 16), ("interprot", 24), ("interprot", 32)]
NAME = {"esmc": "ESMC-6B block", "interprot": "InterProt layer"}
lines, tests = [], []


def P(s=""):
    print(s)
    lines.append(s)


def test(label, r):
    tests.append((label, r["p"]))
    return fmt(r)


def e8():
    w = pd.read_csv(O / "study15_wide_r2.csv", index_col=0)
    P("== E8: released InterPLM L1 code and its Top-64 cut, random folds, 84 assays")
    for L in (18, 24, 30):
        P(f"-- layer {L}")
        for c in ("z", "zclip", "center", "nested"):
            P(f"  {c:7s} median R2: dense {w[f'{L}|dense|{c}'].median():+.4f}  full code "
              f"{w[f'{L}|sae|{c}'].median():+.4f}  cut code {w[f'{L}|sae_topk|{c}'].median():+.4f}")
            P(f"     dense - full code: {fmt(contrast(w, f'{L}|dense|{c}', f'{L}|sae|{c}'))}")
            P(f"     dense - cut code:  {fmt(contrast(w, f'{L}|dense|{c}', f'{L}|sae_topk|{c}'))}")
            P(f"     full - cut code:   {fmt(contrast(w, f'{L}|sae|{c}', f'{L}|sae_topk|{c}'))}")
        P("  full code, clipped - z: " + fmt(contrast(w, f"{L}|sae|zclip", f"{L}|sae|z")))
        P("  cut code, clipped - z:  " + test(
            f"E8 L1 layer {L}: clipping raises the cut code under z",
            contrast(w, f"{L}|sae_topk|zclip", f"{L}|sae_topk|z")))
        P("  cut code - full code under z: " + test(
            f"E8 L1 layer {L}: the cut code is ahead of the full code under z",
            contrast(w, f"{L}|sae_topk|z", f"{L}|sae|z")))
        g = pd.DataFrame({"gz": w[f"{L}|dense|z"] - w[f"{L}|sae_topk|z"],
                          "gn": w[f"{L}|dense|nested"] - w[f"{L}|sae_topk|nested"]})
        P("  cut code, reduction of its gap to the dense input from z to selected: "
          + fmt(contrast(g, "gz", "gn")))
        P("  cut code, selected - z: " + fmt(contrast(w, f"{L}|sae_topk|nested", f"{L}|sae_topk|z")))
        x = w[f"{L}|sae_topk|zclip"] - w[f"{L}|sae_topk|z"]
        y = w[f"{L}|sae|zclip"] - w[f"{L}|sae|z"]
        P(f"  clipping change of the cut code as a share of that of the full code "
          f"(ratio of medians): {x.median() / y.median():.3f}")


def e9():
    d = load("study25")
    if d is None:
        P("\n== E9: no output yet")
        return
    w = wide(d, ["family", "layer", "rep", "conv"])
    w.to_csv(O / "round4_study25_wide_r2.csv")
    wl, _ = layer_frames()                       # ESMC blocks: 'block|rep|conv|scheme'
    wi = pd.read_csv(O / "round3_study24_wide_r2.csv", index_col=0)   # 'layer|rep|conv|scheme'
    w13 = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    P(f"\n== E9: clipping with positions held out, assays {len(w)} "
      f"(complete rows {int(w.notna().all(axis=1).sum())})")
    over, big = [], []
    for fam, L in SAES:
        ref = (wl if fam == "esmc" else wi).reindex(w.index)
        P(f"-- {NAME[fam]} {L}")
        for rep in ("topk", "preact"):
            k = lambda c: f"{fam}|{L}|{rep}|{c}"
            P(f"  {rep}: median R2 z {w[k('z')].median():+.4f}  clipped "
              f"{w[k('zclip')].median():+.4f}  rare clipped {w[k('zclip_rare')].median():+.4f}")
            stored = ref[f"{L}|{rep}|z|{STRICT}"]
            P(f"     z arm against the stored run: largest |difference| "
              f"{(w[k('z')] - stored).abs().max():.2e}")
            r = contrast(w, k("zclip"), k("z"))
            P("     clipped - z:      " + test(
                f"E9 {NAME[fam]} {L}: clipping raises the {rep} code under z, positions held out", r))
            P("     rare clipped - z: " + fmt(contrast(w, k("zclip_rare"), k("z"))))
            rr = contrast(w, k("zclip_rare"), k("z"))
            if r["med"] != 0:
                P(f"     share of the change given by rare latents alone (ratio of medians): "
                  f"{rr['med'] / r['med']:.2f}")
            if rep == "topk":
                if r["med"] > MARGIN:
                    over.append(f"{NAME[fam]} {L} ({r['med']:+.4f})")
                big.append((r["med"], f"{NAME[fam]} {L}"))
                j = pd.DataFrame({"dense": ref[f"{L}|dense|z|{STRICT}"], "z": w[k("z")],
                                  "clip": w[k("zclip")], "center": ref[f"{L}|topk|center|{STRICT}"],
                                  "dense_c": ref[f"{L}|dense|center|{STRICT}"]})
                P("     dense - Top-k code, z:               " + fmt(contrast(j, "dense", "z")))
                P("     dense - Top-k code, clipped:         " + fmt(contrast(j, "dense", "clip")))
                P("     dense - Top-k code, centring:        " + fmt(contrast(j, "dense_c", "center")))
                g = pd.DataFrame({"gz": j.dense - j.z, "gc": j.dense - j["clip"],
                                  "gcen": j.dense_c - j.center})
                P("     reduction of the gap by clipping:    " + fmt(contrast(g, "gz", "gc")))
                P("     reduction of the gap by centring:    " + fmt(contrast(g, "gz", "gcen")))
                # the same clipping contrast under random folds, from the stored runs
                if fam == "esmc" and L == 60:
                    rnd = contrast(w13, "topk|zclip|random|11", "topk|z|random|11")
                else:
                    src = wl if fam == "esmc" else wi
                    rnd = contrast(src, f"{L}|topk|zclip|random", f"{L}|topk|z|random")
                P("     random folds, clipped - z (stored):  " + fmt(rnd))
                # the gap under random folds, z against centring and against the selected
                # convention, for a like-for-like comparison with the held-out positions
                if fam == "esmc" and L == 60:
                    c = lambda r_, cv: w13[f"{r_}|{cv}|random|11"]
                else:
                    src = wl if fam == "esmc" else wi
                    c = lambda r_, cv, src=src: src[f"{L}|{r_}|{cv}|random"]
                gr = pd.DataFrame({"gz": c("dense", "z") - c("topk", "z"),
                                   "gcen": c("dense", "center") - c("topk", "center"),
                                   "gn": c("dense", "nested") - c("topk", "nested")})
                P("     random folds, reduction of the gap by centring:  " + fmt(contrast(gr, "gz", "gcen")))
                P("     random folds, reduction of the gap by selection: " + fmt(contrast(gr, "gz", "gn")))
            else:
                j = pd.DataFrame({"dense": ref[f"{L}|dense|z|{STRICT}"], "z": w[k("z")],
                                  "clip": w[k("zclip")]})
                P("     dense - pre-Top-k code, z:           " + fmt(contrast(j, "dense", "z")))
                P("     dense - pre-Top-k code, clipped:     " + fmt(contrast(j, "dense", "clip")))
            P(f"     largest |z| in test, median over assays: "
              f"{d[(d.family == fam) & (d.layer == L) & (d.rep == rep) & (d.conv == 'z')].max_test_z.median():,.0f}")
    P("\n-- Decision rule of the plan (released Top-k codes, change under clipping against 0.0198)")
    P("   above the margin: " + ("; ".join(over) if over else "none"))
    m = max(big)
    P(f"   largest change: {m[0]:+.4f} at {m[1]}")
    P("   prediction (at least 0.01 at blocks 60, 70 and layer 32; below 0.01 elsewhere): " +
      "; ".join(f"{n} {v:+.4f}" for v, n in big))


def families():
    t = pd.DataFrame(tests, columns=["test", "p"])
    t["p_holm"] = holm(t.p.values)
    t.to_csv(O / "round4_tests.csv", index=False)
    P(f"\n== Third Holm family: {len(t)} tests, rejected at 0.05: {int((t.p_holm < 0.05).sum())}")
    for _, r in t.iterrows():
        P(f"  {r.test}: p={r.p:.2e} Holm {r.p_holm:.2e}")
    a = pd.read_csv(O / "study13_family.csv")
    b = pd.read_csv(O / "round3_tests.csv")
    p = np.r_[a.p_protein.values, b.p.values, t.p.values]
    sep = np.r_[a.holm.values, b.p_holm.values, t.p_holm.values] < 0.05
    one = holm(p) < 0.05
    P(f"== One Holm family of all tests: {len(p)} ({len(a)}, {len(b)} and {len(t)}); rejected "
      f"with three families {int(sep.sum())}, with one family {int(one.sum())}; decisions "
      f"that differ {int((sep != one).sum())}")


def main():
    e8()
    e9()
    families()
    (O / "round4_numbers.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
