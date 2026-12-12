"""Checks of the round-7 scripts, each with a control that must fail.

Run: python test_audit7.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import audit6_enz_probe as E6
import audit6_np_probe as N6
import audit7_boltz_probe as B
import audit7_enz_confirm as E7
import audit7_itfm as T
import audit7_lown_clip as LN
import audit7_np_grid as N7
import audit7_saffron as S
import summarize_audit7 as Z

FAIL = 0


def check(name: str, ok: bool) -> None:
    global FAIL
    FAIL += not ok
    print(("ok    " if ok else "FAIL  ") + name)


# ----------------------------------------------------------------------------- literal ports
def find_domains(v):
    """`find_domains` of embeddings_concepts_evaluation.py (Boltz-interp): runs of ones, inclusive ends."""
    out, inside, start = [], False, 0
    for i, x in enumerate(v):
        if x == 1 and not inside:
            start, inside = i, True
        elif x == 0 and inside:
            out.append((start, i - 1))
            inside = False
    if inside:
        out.append((start, len(v) - 1))
    return out


def published_f1(prob, y, offsets, respect_proteins=True):
    """Per-domain F1 of benchmark_f1.py written as loops: residue precision, domain recall, best threshold."""
    p = prob.astype(np.float32)
    pos = p[p > 0]
    bounds = list(zip(offsets[:-1], offsets[1:])) if respect_proteins else [(0, len(y))]
    domains = [(a + s, a + e) for a, b in bounds for s, e in find_domains(y[a:b])]
    best = 0.0
    for pct in B.PCTS:
        pred = p >= np.float32(np.percentile(pos, pct))
        n_pred = int(pred.sum())
        precision = float((pred & (y == 1)).sum()) / n_pred if n_pred else 0.0
        recall = sum(bool(pred[s:e + 1].any()) for s, e in domains) / len(domains)
        best = max(best, 2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return best


def published_prepare(Xtv, Xte, scaling):
    """`probe_prepare` of interpretfm/gene_readout.py."""
    mu, sd = Xtv.mean(0), Xtv.std(0)
    keep = sd > 1e-8
    scale = sd[keep] if scaling == "standardize" else 1.0
    Ztv = (Xtv[:, keep] - mu[keep]) / scale
    Zte = (Xte[:, keep] - mu[keep]) / scale
    if Ztv.shape[1] > Ztv.shape[0]:
        _, Sv, Vt = np.linalg.svd(Ztv.astype(np.float64), full_matrices=False)
        r = int((Sv > Sv[0] * 1e-10).sum()) if len(Sv) else 0
        V = Vt[:r].T
        Ztv, Zte = Ztv @ V, Zte @ V
    return np.ascontiguousarray(Ztv, dtype=np.float64), np.ascontiguousarray(Zte, dtype=np.float64)


def published_split(genes, valid_frac, test_frac, seed):
    """`_split_genes` of interp_pipeline/get_annotation/f1_alignment.py."""
    rng = np.random.default_rng(int(seed))
    uniq = np.array(sorted(set(genes)), dtype=object)
    rng.shuffle(uniq)
    n = len(uniq)
    n_test, n_valid = int(round(n * float(test_frac))), int(round(n * float(valid_frac)))
    return set(uniq[n_test + n_valid:].tolist()), set(uniq[n_test:n_test + n_valid].tolist()), set(uniq[:n_test].tolist())


def main() -> None:
    rng = np.random.default_rng(0)

    # ---- stage A: the confirmation runs use the functions of round 6 on new seeds and new N
    check("enzyme confirmation calls the round-6 fit", E7.one_run is E6.one_run and E7.binarize is E6.binarize)
    old = {s for _, s in E6.RUNS}
    check("enzyme confirmation seeds were not used in round 6", not (set(E7.SEEDS) & old) and len(E7.SEEDS) == 20)
    check("control: a round-6 seed is recognised as used", bool({42} & old))
    check("neuropeptide grid calls the round-6 scaling, ranking and folds",
          N7.scale is N6.scale and N7.f1_ranking is N6.f1_ranking and N7.assign_folds is N6.assign_folds and N7.SEED == N6.SEED)
    stored = set(N6.N_FIXED[18]) | set(N6.N_FIXED[60])
    check("neuropeptide grid values are new", not (set(N7.N_NEW) & stored))
    check("control: a stored value is recognised", bool({320} & stored))

    # ---- corrected resampled t interval
    d = rng.normal(1.0, 0.5, 20)
    m, lo, hi = Z.corrected_interval(d, 800, 200)
    se = d.std(ddof=1) * np.sqrt(1 / 20 + 200 / 800)
    check("corrected interval uses sd * sqrt(1/J + n_test/n_train) and t with J - 1 degrees of freedom",
          abs(m - d.mean()) < 1e-12 and abs((hi - lo) / 2 - stats.t.ppf(0.975, 19) * se) < 1e-12)
    naive = stats.t.ppf(0.975, 19) * d.std(ddof=1) / np.sqrt(20)
    check("control: the uncorrected interval is narrower", (hi - lo) / 2 > 2 * naive)

    # ---- decision rules of A2 on constructed means
    def np_frame(layer, acc):
        rows = [dict(layer=layer, fold=f, n_features=n, arm=a, test_accuracy=v + 0.01 * f,
                     published_test_accuracy=acc[n].get("published", np.nan))
                for n in acc for a, v in acc[n].items() if a != "published" for f in range(3)]
        return pd.DataFrame(rows)

    def run_a2(gain_650):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "audit7_np").mkdir()
            (out / "audit6_np").mkdir()
            grid = (100, 200, 320, 450, 650, 800, 1000, 1500, 2000)
            gains = dict(zip(grid, (0.1, 0.2, 0.15, 0.5, gain_650, 0.9, 1.0, 1.5, 2.0)))
            acc = {n: dict(std=90.0 - (2.0 if n >= 800 else 0.0), std_clip=90.0, none=90.0, published=90.0 - (2.0 if n >= 800 else 0.0))
                   for n in grid}
            for n in grid:
                acc[n]["center"] = acc[n]["std"] + gains[n]
            new = {n: acc[n] for n in N7.N_NEW}
            oldn = {n: acc[n] for n in (320, 1000)}
            np_frame(18, new).to_csv(out / "audit7_np" / "grid_results_l18.csv", index=False)
            np_frame(18, oldn).to_csv(out / "audit6_np" / "probe_results.csv", index=False)
            flat = {n: dict(std=92.0 - (1.0 if n >= 1000 else 0.0), std_clip=92.0, none=92.0, published=92.0) for n in grid + (540,)}
            for n in flat:
                flat[n]["center"] = flat[n]["std"] + 0.05
            np_frame(60, {n: flat[n] for n in N7.N_NEW}).to_csv(out / "audit7_np" / "grid_results_l60.csv", index=False)
            np_frame(60, {n: flat[n] for n in (320, 540, 1000)}).to_csv(out / "audit6_np" / "probe_results_l60.csv", index=False)
            keep, Z.OUT = Z.OUT, out
            try:
                _, P = Z.a2()
            finally:
                Z.OUT = keep
        return {p["prediction"]: p["holds"] for p in P}

    one = run_a2(0.6)        # one decrease (200 to 320)
    two = run_a2(0.4)        # a second decrease (450 to 650)
    check("A2 c holds with one decrease between neighbours", one["c"] == "yes" and one["a"] == "yes" and one["d"] == "yes")
    check("control: A2 c does not hold with two decreases", two["c"] == "no")
    check("A2 b does not hold when the centred accuracy falls by more than 0.5 after N = 320", one["b"] == "no")

    # ---- Boltz-1 probe: scoring
    n_prot, L = 12, 60
    offsets = np.arange(0, (n_prot + 1) * L, L)
    y = np.zeros(n_prot * L, dtype=np.uint8)
    for p in range(n_prot):
        for s in rng.choice(L - 8, 2, replace=False):
            y[p * L + s:p * L + s + rng.integers(1, 8)] = 1
    y[L - 3:L + 3] = 1                                    # a run that crosses a protein boundary
    prob = np.clip(0.6 * y + rng.normal(0.2, 0.25, len(y)), 0, 1)
    f1, _ = B.per_domain_f1(prob, y, offsets)
    check("per-domain F1 equals a loop version of the published scoring", abs(f1 - published_f1(prob, y, offsets)) < 1e-12)
    check("control: ignoring protein boundaries gives a different score",
          abs(published_f1(prob, y, offsets, respect_proteins=False) - f1) > 1e-6)
    check("a score that never exceeds zero has F1 zero", B.per_domain_f1(np.zeros(len(y)), y, offsets)[0] == 0.0)

    # ---- Boltz-1 probe: arms
    Xtr, Xte = rng.normal(size=(200, 6)), rng.normal(size=(40, 6))
    Xte[0, 0] = 50.0
    Ztr, Zte, Zc = B.scale(Xtr, Xte, "std")
    ref = StandardScaler().fit(Xtr)
    check("std arm equals StandardScaler fitted on the fitting rows", np.allclose(Ztr, ref.transform(Xtr)) and np.allclose(Zte, ref.transform(Xte)))
    check("the clipped copy is bounded by the fitting range and is otherwise the same",
          Zc[0, 0] <= Ztr[:, 0].max() + 1e-12 and np.array_equal(Zc[1:, 1:][(Zte[1:, 1:] <= Ztr[:, 1:].max(0)) & (Zte[1:, 1:] >= Ztr[:, 1:].min(0))],
                                                                  Zte[1:, 1:][(Zte[1:, 1:] <= Ztr[:, 1:].max(0)) & (Zte[1:, 1:] >= Ztr[:, 1:].min(0))]))
    check("control: the planted value is outside the range without clipping", Zte[0, 0] > Ztr[:, 0].max())
    Ctr, Cte, none = B.scale(Xtr, Xte, "center")
    check("centred arm removes the mean and keeps the scale", none is None and np.allclose(Cte, Xte - Xtr.mean(0)))
    Ntr, Nte, _ = B.scale(Xtr, Xte, "none")
    check("unscaled arm returns the inputs", Ntr is Xtr and Nte is Xte)

    # ---- Boltz-1 probe: out-of-fold probabilities equal the published pipeline
    Xp = rng.normal(size=(n_prot * L, 8)).astype(np.float32)
    Xp[:, 0] += 1.5 * y
    Xp[:, 7] = 0.0                                        # a column of zero variance, dropped by the published code
    Y = y[:, None]
    rows, folds = B.probe(Xp, Y, offsets, ["c"], ("std", "std_clip"), 1, "test raw")
    groups = np.repeat(np.arange(n_prot), L)
    pipe = Pipeline([("s", StandardScaler()), ("m", LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000, solver="lbfgs"))])
    oof = cross_val_predict(pipe, Xp[:, :7], y, groups=groups, cv=GroupKFold(n_splits=5), method="predict_proba")[:, 1]
    got = {r["arm"]: r["f1"] for r in rows}
    check("std arm of the probe gives the F1 of StandardScaler + LogisticRegression under GroupKFold",
          abs(got["std"] - published_f1(oof, y, offsets)) < 1e-9)
    check("the fold description counts five folds and seven columns", len(folds) == 5 and folds[0]["columns"] == 7)
    tr, te = np.arange(L, n_prot * L), np.arange(L)       # protein 0 held out
    Xq = Xp[:, :7].copy()
    planted = te[y[te] == 0][:10]
    Xq[planted, 0] = 400.0                                # extreme held-out values in the informative column
    fit = B.one_fit(Xq, y.astype(np.int64), tr, te, "std")
    pl = np.isin(te, planted)
    check("one fitted model gives two sets of held-out probabilities; clipping lowers them where values were planted",
          bool((fit["std"][pl] > fit["std_clip"][pl]).all()) and bool((fit["std"][pl] > 0.999).all()))
    Xr = Xp[:, :7].copy()
    Xr[te] = Xr[tr][:L]                                   # held-out rows that repeat fitting rows
    fit_r = B.one_fit(Xr, y.astype(np.int64), tr, te, "std")
    check("control: with held-out values inside the fitting range the two sets are identical",
          np.array_equal(fit_r["std"], fit_r["std_clip"]))

    # ---- Boltz-1 probe: negative control and SAE code
    Yl = rng.integers(0, 2, (n_prot * L, 2)).astype(np.uint8)
    sw = B.swap_labels(Yl, offsets)
    moved = [not np.array_equal(sw[a:b], Yl[a:b]) for a, b in zip(offsets[:-1], offsets[1:])]
    check("exchanged labels: every protein receives the labels of another protein", all(moved) and sw.sum() == Yl.sum())
    check("exchanging twice returns the labels (proteins of equal length)", np.array_equal(B.swap_labels(sw, offsets), Yl))
    Ysame = np.tile(Yl[:L], (n_prot, 1))
    check("control: when all proteins carry the same labels the exchange changes nothing",
          np.array_equal(B.swap_labels(Ysame, offsets), Ysame))
    k, d_in, d_lat = 4, 6, 16
    sae = dict(W=torch.randn(d_lat, d_in), b=torch.randn(d_lat) * 0.1, Wd=torch.randn(d_in, d_lat), bd=torch.zeros(d_in),
               mean=torch.randn(d_in), k=k, pre_bias=False, norm_dec=False, published={})
    xr = rng.normal(size=(50, d_in)).astype(np.float32)
    code, chk = B.encode(sae, xr)
    pre = torch.relu((torch.from_numpy(xr) - sae["mean"]) @ sae["W"].T + sae["b"])
    val, idx = torch.topk(pre, k=k, dim=-1)
    ref_code = torch.zeros_like(pre).scatter_(-1, idx, val).numpy()
    check("SAE code equals relu, Top-k and scatter of the encoder output of the demeaned input",
          np.allclose(code, ref_code) and (code > 0).sum(1).max() <= k)
    sae2 = dict(sae, mean=None)
    check("control: without the mean vector the code differs", not np.allclose(B.encode(sae2, xr)[0], ref_code))

    # ---- interpreTFM read-out
    G, D = 60, 200                                        # more columns than genes: the projection branch
    Xg = (rng.random((G, D)) * (rng.random((G, D)) < 0.2)).astype(np.float32)
    Xg[:, 5] = 0.0
    tv, te = np.arange(45), np.arange(45, 60)
    for arm in ("standardize", "center"):
        Ztv, held, _ = T.prepare(Xg[tv], Xg[te], arm)
        Rtv, Rte = published_prepare(Xg[tv], Xg[te], arm)
        check(f"interpreTFM {arm}: fitting and held-out matrices equal the published preparation",
              np.allclose(Ztv, Rtv, atol=1e-6) and np.allclose(held[arm], Rte, atol=1e-6))
    Ztv, held, desc = T.prepare(Xg[tv], Xg[te], "standardize")
    check("the clipped held-out matrix differs from the standardized one when values leave the fitting range",
          desc["share_held_out_outside_range"] > 0 and not np.allclose(held["standardize"], held["standardize_clip"]))
    Xin = Xg.copy()
    Xin[te] = Xin[tv][:15]                                # held-out rows that repeat fitting rows: nothing outside the range
    _, held_in, desc_in = T.prepare(Xin[tv], Xin[te], "standardize")
    check("control: with held-out values inside the range clipping changes nothing",
          desc_in["share_held_out_outside_range"] == 0 and np.allclose(held_in["standardize"], held_in["standardize_clip"]))
    Ntv, held_n, _ = T.prepare(Xg[tv], Xg[te], "none")
    check("unscaled arm keeps the inner products of the fitting rows", np.allclose(Ntv @ Ntv.T, Xg[tv].astype(np.float64) @ Xg[tv].T, atol=1e-4))
    genes = [f"g{i:03d}" for i in range(97)]
    for seed in (0, 3):
        tr, va, tst = published_split(genes, 0.2, 0.1, seed)
        mine_tv, mine_te = T.split_genes(genes, 0.2, 0.1, seed)
        check(f"whole-gene split with seed {seed} equals the published rule", set(mine_tv) == tr | va and set(mine_te) == tst)
    check("control: another seed gives another test set", T.split_genes(genes, 0.2, 0.1, 0)[1] != T.split_genes(genes, 0.2, 0.1, 1)[1])

    # tokenization on a constructed panel: ranks by count / total * 10,000 / median, vocabulary genes only
    dicts = {"token_dictionary_gc104M.pkl": {"<pad>": 0, "<mask>": 1, "<cls>": 2, "<eos>": 3, "ENSG1": 4, "ENSG2": 5, "ENSG3": 6},
             "gene_median_dictionary_gc104M.pkl": {"ENSG1": 10.0, "ENSG2": 1.0, "ENSG3": 2.0},
             "ensembl_mapping_dict_gc104M.pkl": {"ENSG1": "ENSG1", "ENSG2": "ENSG2", "ENSG3": "ENSG3", "ENSG9": "ENSG9"}}
    keep_dictionary, T.dictionary = T.dictionary, lambda name: dicts[name]
    try:
        keys = np.array(["ENSG1", "ENSG2", "ENSG9", "ENSG3"], dtype=object)
        # cell 0: counts ENSG1 50, ENSG2 7, ENSG9 3, ENSG3 6 -> divided by the medians 5, 7, (dropped), 3
        # -> order ENSG2, ENSG1, ENSG3; cell 1: only ENSG9
        indptr = np.array([0, 4, 5])
        indices = np.array([3, 0, 2, 1, 2], dtype=np.int32)
        data = np.array([6, 50, 3, 7, 4], dtype=np.float32)
        cells, row_of_token, info = T.tokenize(indptr, indices, data, keys)
    finally:
        T.dictionary = keep_dictionary
    check("tokens are <cls>, genes by descending count over median, <eos>", cells[0].tolist() == [2, 5, 4, 6, 3])
    by_count = [[4, 5, 6][i] for i in np.argsort(-np.array([50, 7, 6]))]
    check("control: the order by raw count differs", cells[0].tolist()[1:-1] != by_count)
    check("a cell without a vocabulary gene is dropped and the gene outside the vocabulary has no row",
          cells[1] is None and info["genes_in_vocabulary"] == 3 and row_of_token[4] == 0 and row_of_token[6] == 3)

    # ---- SAFFRON arms
    H = (rng.random((120, 5)) * (rng.random((120, 5)) < 0.5)).astype(np.float64)
    Htr, Hte = H[:100], H[100:].copy()
    Hte[0, 2] = 40.0
    Ztr, Zte, info = S.scale_fold(Htr, Hte, "fold")
    ref = StandardScaler().fit(Htr)
    check("SAFFRON per-fold arm equals StandardScaler fitted on the fitting rows", np.allclose(Zte, ref.transform(Hte)) and info["outside"] >= 1)
    _, Zc, _ = S.scale_fold(Htr, Hte, "fold_clip")
    check("SAFFRON clipped arm is bounded by the fitting range", Zc[0, 2] <= Ztr[:, 2].max() + 1e-12 and Zte[0, 2] > Ztr[:, 2].max())
    check("control: the scaler fitted on all rows gives other values", not np.allclose(StandardScaler().fit(H).transform(Hte), Zte))

    # ---- census records of round 7 (constructed frame; no file of the audit is read)
    import audit7_records as R
    P_, O_ = R.PROTEIN, R.OTHER
    rec = lambda i, cls, stratum="", scaling="", short="": dict(
        s2_id=f"id{i}", title="t", identifier="", batch="R01" if cls != "not_recorded" else "R02", stratum=stratum,
        short_name=short, readout="r", rows="pooled", scaling=scaling, repository="", location="", note="n", **{"class": cls})
    rows6 = [rec(1, "inspected", P_, "standardization"), rec(2, "inspected", P_, "none"), rec(3, "no_readout", P_),
             rec(4, "no_sae", P_), rec(5, "duplicate", P_), rec(6, "unclear", P_), rec(7, "inspected", O_, "standardization")]
    rows7 = [rec(8, "no_sae"), rec(9, "no_sae"), rec(10, "not_resolved"), rec(11, "duplicate"), rec(12, "no_readout", P_),
             rec(13, "not_inspectable", P_, "standardization", "Example"), rec(14, "not_recorded")]
    frame = [dict(s2_id=f"id{i}") for i in range(1, 17)]
    text = "\n".join(R.counts(rows7, rows6, frame))
    check("census: frame of 16 = 7 of round 6 + 7 of round 7 + 2 others; 6 of round 7 with a record",
          "entries of the frame: 16" in text and "read in round 6: 7; in the batches of round 7: 7" in text
          and "in round 6: 2" in text and "entries with a record: 6" in text and "R02 (1 entries)" in text)
    check("census: whole frame, protein stratum: 6 works use an SAE, 2 without a read-out, 3 with one (2 with code read), 1 undecided",
          "distinct works that use an SAE: 6" in text and "no supervised read-out on SAE latents: 2" in text
          and "read-out on SAE latents described: 3 (code read: 2); undecided: 1" in text)
    check("census: 1 of 2 pipelines with code read standardizes; with the two earlier studies 2 of 4; the other stratum is not counted",
          "of the 2 with code read: standardization of each latent 1" in text and "4 pipelines with code read, standardization of each "
          "latent 2, share 50%" in text)
    check("census: entries whose use of an SAE is not known = not obtained + without a record",
          "is not known: 2 (1 full text not obtained, 1 without a record)" in text
          and "entries assigned to a reading in the two rounds: 14; of these read: 12" in text)
    moved = [dict(r, stratum=O_) if r["s2_id"] == "id2" else r for r in rows6]
    check("control: moving one pipeline to the other stratum changes the counts",
          "of the 2 with code read" not in "\n".join(R.counts(rows7, moved, frame)))
    try:
        R.counts(rows7 + [rec(1, "no_sae")], rows6, frame)
        overlap = False
    except AssertionError:
        overlap = True
    check("control: an entry in both rounds is refused", overlap)

    # ---- tables and figure of round 7
    import make_fig_pipelines as F
    import make_tables_round7 as M
    check("thousands separator and sign", M.thousands("10505933") == "10{,}505{,}933" and M.thousands("-0.663") == "-0.663"
          and M.thousands("+1,500") == "+1{,}500")
    w = M.words("std_clip minus std +1.54; N = 1500: -0.56; comb_train 84.05%; R2 0.9606; 2,000 and 450, then 3")
    check("outcome strings: arm names in words, numbers as mathematics, N and R2 typeset",
          w == "clipped minus standardized $+1.54$; $N=1{,}500$: $-0.56$; concatenated input with the scaler of the training "
               "proteins $84.05$\\%; $R^2$ $0.9606$; $2{,}000$ and $450$, then $3$")
    check("control: a number inside mathematics is left alone", M.words("at $N=800$ and 320") == "at $N=800$ and $320$")
    r6 = M.round6_predictions()
    check("first audit stage: seven predictions, five held and two failed",
          len(r6) == 7 and sum(h == "yes" for _, _, h in r6) == 5 and sum(h == "no" for _, _, h in r6) == 2)
    check("first audit stage: the two failures are the share of rare latents and the clipped concatenated input",
          [i for i, (_, _, h) in enumerate(r6) if h == "no"] == [1, 5])
    m, lo, hi = F.stat([0.1, 0.3, -0.1])
    check("figure rows: mean and range", abs(m - 0.1) < 1e-12 and lo == -0.1 and hi == 0.3)
    rows = F.rows()
    keys = [r["key"] for r in rows]
    check("figure rows: ordered by the change under clipping; each published pipeline once",
          [r["clip"][0] for r in rows] == sorted((r["clip"][0] for r in rows), reverse=True) and len(set(keys)) == len(keys)
          and {"itfm", "np18", "np60", "lown", "saffron"} <= set(keys))
    it = next(r for r in rows if r["key"] == "itfm")
    per = pd.read_csv(Z.OUT / "audit7_itfm" / "per_split.csv")
    per = per[per.representation == "sae"].pivot_table(index="split", columns="arm", values="mean_auroc")
    check("figure rows: the interpreTFM row is the paired change over splits",
          np.isclose(it["clip"][0], (per["standardize_clip"] - per["standardize"]).mean())
          and np.isclose(it["center"][2], (per["center"] - per["standardize"]).max()))
    check("control: the unpaired difference of ranges is not what is plotted",
          not np.isclose(it["clip"][2], per["standardize_clip"].max() - per["standardize"].min()))
    np18, diff18, nf = Z.np_means(18)
    d18 = pd.concat([pd.read_csv(Z.OUT / "audit7_np" / "grid_results_l18.csv"),
                     pd.read_csv(Z.OUT / "audit6_np" / "probe_results.csv")])
    x = d18[(d18.n_features == 800)].drop_duplicates(["fold", "arm"]).pivot(index="fold", columns="arm", values="test_accuracy")
    check("neuropeptide grid: means and per-fold differences of one N recomputed from the result files",
          nf == 10 and np.isclose(np18.loc[800, "center"], x["center"].mean())
          and np.allclose(diff18.loc[800].to_numpy(), (x["center"] - x["std"]).to_numpy()))
    check("control: the stored fits of round 6 are in the grid", {50, 320, 1000} <= set(np18.index) and len(np18) == 10)
    pub = Z.itfm_published()
    check("published six layers: ranges of the differences", len(pub) == 6
          and np.isclose(min(r["sae_gain"] for r in pub), 0.028) and np.isclose(max(r["sae_gain"] for r in pub), 0.067)
          and np.isclose(min(r["gap_center"] for r in pub), -0.007) and sum(r["gap_center"] < 0 for r in pub) == 1)

    # extraction coverage of the Boltz-1 rebuild, on a constructed log
    tmp = Path(tempfile.mkdtemp())
    d = tmp / "audit7_boltz"
    (d / "act_main").mkdir(parents=True)
    (d / "work" / "processed" / "records").mkdir(parents=True)
    pd.DataFrame(dict(protein=["A", "B", "C", "D", "E"], length=[100, 200, 300, 400, 500])).to_csv(d / "proteins.csv", index=False)
    (d / "act_main" / "log.csv").write_text("A,100,out of memory,,,,4096\nB,200,out of memory,,,,4096\n"
                                            "C,300,ok,2,10.0,3.0,50\nA,100,ok,2,20.0,9.0,4096\n")
    for pid in "ABCD":
        (d / "work" / "processed" / "records" / f"{pid}.json").write_text("{}")
    rawc = pd.DataFrame([dict(layer=47, concept_set="secondary", n_proteins=2, n_residues=400, committed_n_proteins=5,
                              committed_n_residues=1500)])
    keep = Z.OUT
    Z.OUT = tmp
    try:
        lines = Z.boltz_extraction(rawc)
        ext = pd.read_csv(d / "extraction.csv").set_index("protein")
        first = pd.read_csv(d / "act_main" / "log.csv", header=None).drop_duplicates(0, keep="first").set_index(0)[2]
        (d / "act_main" / "log.csv").unlink()
        again = Z.boltz_extraction(rawc)
    finally:
        Z.OUT = keep
    check("extraction: the last attempt of a protein counts; 2 of 5 processed, 400 of 1,500 residues",
          "2 of 5 proteins processed (400 of 1500 residues)" in lines[1] and ext.status["A"] == "ok" and ext.attempts["A"] == 2)
    check("extraction: out of memory, not attempted and no MSA are told apart",
          ext.status["B"] == "out of memory" and ext.status["D"] == "not attempted" and ext.status["E"] == "no MSA")
    check("extraction: the released file alone gives the same lines", again == lines)
    check("control: with the first attempt of each protein one fewer would count as processed",
          first["A"] == "out of memory" and int((first == "ok").sum()) == 1)

    # decision rules of A1 on constructed results: one frame in which all five hold, then one change per rule
    def a1_outcomes(change=None):
        change = change or {}
        top = dict(binary=80.0, std=83.0, std_clip=84.2, center=83.5, none=82.0, comb_all=83.9, comb_train=83.1, comb_train_clip=84.2)
        auc = dict(binary=0.965, std=0.950, std_clip=0.973, center=0.960, none=0.960, comb_all=0.973, comb_train=0.950,
                   comb_train_clip=0.973)
        rtop = dict(binary=81.0, std=81.5, std_clip=83.5, center=82.0)
        rauc = dict(binary=0.980, std=0.953, std_clip=0.981, center=0.970)
        t3 = Path(tempfile.mkdtemp())
        (t3 / "audit7_enz").mkdir()
        for pooling, T1, AU in (("padded", top, auc), ("residues", rtop, rauc)):
            rows = []
            for i, seed in enumerate(range(100, 120)):
                for arm in T1:
                    t, u = T1[arm] + 0.3 * (i % 3), AU[arm]
                    for (pl, ar, what, n_splits), delta in change.items():
                        if pl == pooling and ar == arm and i < n_splits:
                            t, u = (t + delta, u) if what == "top1" else (t, u + delta)
                    # top-5 is constant, so its gain from clipping is zero: rule e holds only if it is read from top-1
                    # and not from the top-5 lines that the summary reports after it.
                    rows.append(dict(pooling=pooling, seed=seed, n=4858, n_classes=164, n_train=3886, n_test=972, arm=arm,
                                     top1=t / 100, top5=0.9, auroc=u, rare_lt1pct=210, nonzero_once=0, n_outside=4000,
                                     max_abs_z_test=3000.0, n_iter=500 if arm == "none" else 70))
            pd.DataFrame(rows).to_csv(t3 / "audit7_enz" / f"confirm_{pooling}.csv", index=False)
        keep = Z.OUT
        Z.OUT = t3
        try:
            lines, preds = Z.a1()
            a1_lines.append(lines)
            return {q["prediction"]: q["holds"] for q in preds}
        finally:
            Z.OUT = keep

    a1_lines = []
    base = a1_outcomes()
    check("A1: the lines without a prediction give the top-5 gain of the frame (zero) and the fits at the iteration limit",
          any("residues, top-5 points, std_clip minus std: mean +0.00" in x for x in a1_lines[0])
          and any("fits at the limit of 500 iterations: none 20" in x for x in a1_lines[0])
          and sum("fits at the limit of 500 iterations: no fit" in x for x in a1_lines[0]) == 1)
    check("A1: all five rules hold on a frame built to satisfy them", list(base) == list("abcde") and all(v == "yes" for v in base.values()))
    cases = {"a": {("padded", "std_clip", "top1", 5): -1.3},            # gain positive in 15 of 20; the mean stays above 0.5
             "b": {("padded", "binary", "auroc", 5): -0.02},            # binary above the standardized input in 15 of 20
             "c": {("padded", "comb_train", "top1", 20): 0.25},         # lead with training statistics 0.35 points
             "d": {("padded", "none", "top1", 1): -2.5},                # the unscaled input below binary in one split
             "e": {("residues", "std_clip", "auroc", 20): 0.003}}       # AUROC of clipped minus binary 0.004
    for rule, change in cases.items():
        got = a1_outcomes(change)
        check(f"control: A1 {rule} fails when its condition is broken, and no other rule changes",
              got[rule] == "no" and all(got[k] == "yes" for k in got if k != rule))

    # decision rules of B1 on constructed results
    def b1_outcomes(change=None):
        """change: {(file, layer, concept set, arm): amount added to the F1 of every concept}."""
        change = change or {}
        sets = {"secondary": ["secondary_structure:helix", "secondary_structure:strand", "secondary_structure:coil"],
                "swissprot": [f"concept{i}" for i in range(12)]}
        t4 = Path(tempfile.mkdtemp())
        d4 = t4 / "audit7_boltz"
        (d4 / "labels").mkdir(parents=True)
        raw_rows, sae_rows, lab, folds = [], [], [], []
        for layer in (20, 47):
            for cs, cc in sets.items():
                for j, c in enumerate(cc):
                    base = dict(layer=layer, concept_set=cs, n_proteins=10, n_residues=1000, committed_n_proteins=10,
                                committed_n_residues=1000, concept=c, threshold_pct=90.0, pos_residues=50, max_iter_reached=0)
                    for arm, add in (("std", 0.0), ("std_clip", 0.001), ("center", 0.01), ("none", -0.01)):
                        raw_rows.append(dict(base, representation="raw", arm=arm, committed_f1=0.6 + 0.01 * j,
                                             f1=0.605 + 0.01 * j + add + change.get(("raw", layer, cs, arm), 0.0)))
                        for seed in (1, 2, 3):
                            if seed == 1 or arm in ("std", "std_clip"):
                                sae_rows.append(dict(base, representation=f"sae_seed{seed}", arm=arm, committed_f1=0.4 + 0.01 * j,
                                                     f1=0.4 + 0.01 * j + 0.002 * seed + add + change.get(("sae", layer, cs, arm), 0.0)))
                    if layer == 20:
                        lab.append(dict(concept_set=cs, concept=c, pos_residues=50, committed_pos_residues=50 + (j == 0)))
                for rep in ("raw", "sae_seed1"):
                    folds += [dict(layer=layer, concept_set=cs, representation=rep, fold=i, n_fit=800, n_held_out=200, columns=384,
                                   rare_lt1pct=0, zero_var_in_fit=0, held_out_outside_range=3, share_outside=1e-4,
                                   max_abs_z_held_out=12.0, max_abs_z_fit=9.0) for i in range(5)]
        pd.DataFrame(raw_rows).to_csv(d4 / "probe_raw.csv", index=False)
        pd.DataFrame(sae_rows).to_csv(d4 / "probe_sae.csv", index=False)
        pd.DataFrame(lab).to_csv(d4 / "labels" / "label_counts.csv", index=False)
        fo = pd.DataFrame(folds)
        fo[fo.representation == "raw"].to_csv(d4 / "folds_raw.csv", index=False)
        fo[fo.representation != "raw"].to_csv(d4 / "folds_sae.csv", index=False)
        pd.DataFrame(dict(protein=["A", "B"], length=[100, 200], status=["ok", "out of memory"], recycling_passes=[2, np.nan],
                          seconds=[5.0, np.nan], peak_gpu_gib=[3.0, np.nan], msa_depth=[50, 4096], attempts=[1, 2])
                     ).to_csv(d4 / "extraction.csv", index=False)
        keep = Z.OUT
        Z.OUT = t4
        try:
            lines, preds = Z.b1()
        finally:
            Z.OUT = keep
        out = {q["prediction"]: q["holds"] for q in preds}
        out["reproduction"] = "yes" if any("criteria met" in x for x in lines) else "no"
        return out

    base = b1_outcomes()
    check("B1: the reproduction criteria and the three predictions hold on a frame built to satisfy them",
          base == dict(a="yes", b="yes", c="yes", reproduction="yes"))
    cases = {"reproduction": {("raw", 47, "secondary", "std"): 0.02},       # raw probe 0.025 from the committed value
             "a": {("sae", 20, "secondary", "std_clip"): 0.005},            # clipping changes the SAE probe by 0.006
             "b": {("sae", 47, "swissprot", "std_clip"): 0.012, ("raw", 47, "swissprot", "std_clip"): 0.012},
             "c": {("raw", 20, "swissprot", "std_clip"): 0.012}}            # the gap moves by 0.012 when both are clipped
    for rule, change in cases.items():
        got = b1_outcomes(change)
        check(f"control: B1 {rule} fails when its condition is broken, and nothing else changes",
              got[rule] == "no" and all(got[k] == "yes" for k in got if k != rule))
    check("control: the reproduction criteria are read at layer 47 only",
          b1_outcomes({("raw", 20, "secondary", "std"): 0.02})["reproduction"] == "yes")

    # table of the 20 further splits of the enzyme classifier, on constructed results
    tmp2, paper = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    (tmp2 / "audit7_enz").mkdir()
    (paper / "SI" / "tables").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for pooling in ("padded", "residues"):
        for seed in range(100, 120):
            base = 0.80 + 0.01 * rng.standard_normal()
            for arm, add in (("binary", -0.03), ("std", 0.0), ("std_clip", 0.01), ("center", 0.002 * rng.standard_normal())):
                rows.append(dict(pooling=pooling, seed=seed, n_train=3886, n_test=972, arm=arm, top1=base + add, auroc=0.95 + add))
    con = pd.DataFrame(rows)
    for pooling, g in con.groupby("pooling"):
        g.to_csv(tmp2 / "audit7_enz" / f"confirm_{pooling}.csv", index=False)
    keep = M.O
    M.O = tmp2
    try:
        M.table_enz_confirm(paper)
        tex = (paper / "SI" / "tables" / "enz_confirm.tex").read_text()
        (paper / "SI" / "tables" / "enz_confirm.tex").unlink()
        con[con.seed < 119].query("pooling == 'padded'").to_csv(tmp2 / "audit7_enz" / "confirm_padded.csv", index=False)
        M.table_enz_confirm(paper)
        short = (paper / "SI" / "tables" / "enz_confirm.tex").exists()
    finally:
        M.O = keep
    x = con[con.pooling == "padded"].pivot(index="seed", columns="arm", values="top1") * 100
    dc = (x["center"] - x["std"]).to_numpy()
    se = dc.std(ddof=1) * np.sqrt(1 / 20 + 972 / 3886)
    lo = dc.mean() - stats.t.ppf(0.975, 19) * se
    check("enzyme confirmation table: a constant paired gain of 1 point has the interval [+1.00, +1.00] in 20 of 20 splits",
          "$+1.00$ [$+1.00$, $+1.00$]; 20/20" in tex and tex.count(r" \\" + "\n") >= 12)
    check("enzyme confirmation table: the interval of a noisy difference is the corrected one",
          f"[${M.sg(lo, 2)}$," in tex)
    check("control: the table is not written from 19 complete splits", not short)

    # ---- low-N probes with every column clipped
    rs = np.random.RandomState(11)
    Xl, Xo = rs.randn(7, 5), rs.randn(40, 5)
    Xo[0, 1] = 50.0
    ref = StandardScaler().fit(Xl)
    plain, clip = LN.Scaled("standard", Xl), LN.Scaled("clip_all", Xl)
    Zl = ref.transform(Xl)
    check("low-N standard arm equals StandardScaler fitted on the training rows",
          np.allclose(plain(Xo), ref.transform(Xo)) and np.allclose(plain(Xl), Zl))
    Zc = clip(Xo)
    inside = (ref.transform(Xo) >= Zl.min(0)) & (ref.transform(Xo) <= Zl.max(0))
    check("low-N clipped arm bounds every column by the training range and leaves the other values",
          bool((Zc <= Zl.max(0) + 1e-12).all() and (Zc >= Zl.min(0) - 1e-12).all()
               and np.allclose(Zc[inside], ref.transform(Xo)[inside]) and np.allclose(clip(Xl), Zl)))
    check("control: the planted value is outside the range under the published scaling", plain(Xo)[0, 1] > Zl[:, 1].max())
    check("share of test values outside the training range is counted over all cells",
          abs(clip.share_outside(Xo) - (~inside).mean()) < 1e-12 and 0 < (~inside).mean() < 1)
    sp = list(LN.splits(1000))
    r0 = np.random.RandomState(0)                          # transcription of the first split of study18_lownsae.probes
    hold0 = r0.choice(1000, 100, replace=False)
    pool0 = np.setdiff1d(np.arange(1000), hold0)
    rr0 = np.random.RandomState(0)
    tr0 = rr0.choice(pool0, 6, replace=False)
    rr0.shuffle(tr0)
    check("low-N splits: 45 per data set, the first equal to the published stream, hold-out apart from the training rows",
          len(sp) == 45 and np.array_equal(sp[0][5], hold0) and np.array_equal(sp[0][4], tr0[:1])
          and np.array_equal(sp[0][3], tr0[1:]) and all(not (set(x[3]) | set(x[4])) & set(x[5]) for x in sp))
    check("low-N splits: training and validation sizes follow the 10% rule",
          sorted({(len(x[3]), len(x[4])) for x in sp}) == [(5, 1), (7, 1), (22, 2), (87, 9), (346, 38)])

    def lown_frame(shift_sae, shift_ft, varying=3000):
        rows = [dict(dataset=ds, seed=sd, rerun=0, train_size=n, model=m, conv=c, share_test_outside=0.1,
                     alpha=0.001, n_train=nt, columns_not_constant=1280 if m == "ft" else varying,
                     test_spearman=base + 0.001 * sd + (shift if c == "clip_all" else 0.0))
                for ds in ("a", "b") for n, nt in ((6, 5), (96, 87)) for sd in range(3)
                for m, base, shift in (("sae", 0.45, shift_sae), ("ft", 0.42, shift_ft)) for c in LN.ARMS]
        return pd.DataFrame(rows)

    def run_b5(shift_sae, shift_ft, varying=3000):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "audit7_lown").mkdir()
            lown_frame(shift_sae, shift_ft, varying).to_csv(out / "audit7_lown" / "results.csv", index=False)
            keep, Z.OUT = Z.OUT, out
            try:
                lines, P = Z.b5()
            finally:
                Z.OUT = keep
        return P[0], lines

    held, lines = run_b5(-0.030, -0.025)
    check("B5 holds when both probes fall and the lead changes by 0.005",
          held["holds"] == "yes" and "change -0.0050" in held["observed"]
          and any("SAE probe, clip_all minus standard over the cells: mean -0.0300" in ln for ln in lines))
    check("control: B5 does not hold when the lead changes by 0.02", run_b5(-0.030, -0.010)[0]["holds"] == "no")
    check("B5 lists the scaler rows, the expected share 2/(n+1), the penalties and the bound over the varying SAE columns",
          any(ln == "6 | 5 | 0.3333 (33.3%) | 0.001; 0.001 | 3000 (3000 to 3000) of 4096 | 0.1365 (13.7%)" for ln in lines)
          and any(ln.startswith("96 | 87 | 0.0227 (2.3%) | 0.001; 0.001 | 3000") for ln in lines)
          and any(ln.endswith("falls on sizes 6 and 8: dense 50%; SAE 50%") for ln in lines))
    check("control: with 2,048 varying SAE columns the bound doubles the share",
          any(ln == "6 | 5 | 0.3333 (33.3%) | 0.001; 0.001 | 2048 (2048 to 2048) of 4096 | 0.2000 (20.0%)"
              for ln in run_b5(-0.030, -0.025, varying=2048)[1]))
    with tempfile.TemporaryDirectory() as tmp:
        keep, LN.SRC = LN.SRC, Path(tmp)
        try:
            full = pd.DataFrame([dict(dataset="a", seed=sd, rerun=rr, train_size=n, model=m, conv=c,
                                      test_spearman=0.3 + 0.01 * sd + 0.001 * rr)
                                 for sd in range(3) for rr in range(3) for n in LN.TRAIN_SIZES
                                 for m in ("sae", "ft") for c in LN.ARMS])
            full[full.conv == "standard"].to_csv(Path(tmp) / "a_results.csv", index=False)
            same = LN.check_against_stored("a", full)
            moved = full.copy()
            moved.loc[moved.index[moved.conv == "standard"][0], "test_spearman"] += 1e-6
            diff = LN.check_against_stored("a", moved)
        finally:
            LN.SRC = keep
    check("low-N check against the stored run: identical values give zero", same == 0.0)
    check("control: a value changed by 1e-6 is reported above the tolerance", diff > LN.TOL)

    print(f"\n{FAIL} failure(s)")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
