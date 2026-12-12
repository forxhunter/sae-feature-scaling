"""Run B2 of outputs/audit_round7_plan.md: the gene-level read-out of interpreTFM, one layer.

The read-out of maiziezhoulab/interpreTFM (commit cbfd673) is rebuilt from public parts for
the CosMx lung section and Geneformer, stored layer `layer_1`. The repository is read and not
executed; its logic is re-implemented from these files:

  src/interp_pipeline/extraction/geneformer_extraction.py   tokenization, hidden states
  src/interp_pipeline/adapters/models/geneformer.py         `layer_1` = hidden_states[2]
  src/interpretfm/sae.py (Encoder)                          relu((x - bias) W_enc^T + b_enc)
  src/interpretfm/concepts.py                               concept universe from g:Profiler
  src/interpretfm/gene_readout.py, stages/gene_readout.py   gene means, splits, probe

Public inputs (see `outputs/audit7_itfm/`): the section `library_key == 7` of
`nanostring_lung_annotated.h5ad` (theislab/SpatialCorpus-110M, the revision pinned in
`interpretfm/hub.py`), the model at the top level of ctheodoris/Geneformer (18 layers, width
1,152; the SAE has input width 1,152), its token and median dictionaries, and the SAE of
YunfeiHu/interpreTFM (`geneformer/cosmx/layer_1`). The rank-value tokenization follows
`geneformer/tokenizer.py` of that repository (`tokenize_anndata`, `create_dataset`).

Differences from the published run that cannot be removed: the gene means use every cell (the
published read-out averaged every second shard of a store that is not distributed), the
concepts come from the current g:Profiler release, and the five whole-gene splits are drawn
with the stage's seeds (the published splits are not distributed). The repository's own test
of this stage allows 0.03 for the same reasons.

Arms: standardize (published), standardize_clip (held-out standardized values clipped to the
range of the fitting genes in each column; same fitted model), center (published sensitivity
analysis), none.

Usage:
  gpuq run --mem 8 --ncpu 2 -- python audit7_itfm.py means
  python audit7_itfm.py concepts
  gpuq run --mem 0 --ncpu 4 -- python audit7_itfm.py probe [--control]
Output: outputs/audit7_itfm/gene_means.npz, universe.npz, per_concept.csv, per_split.csv,
        summary.csv, folds.csv, control.csv
"""
from __future__ import annotations

import importlib
import json
import os
import pickle
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "outputs" / "audit7_itfm"
H5AD = OUT / "src" / "nanostring_lung_annotated.h5ad"
LIBRARY_KEY = 7
LAYER_INDEX = 2                       # `layer_1` of the store is hidden_states[1:][1]
MODEL_INPUT_SIZE = 4096
SOURCES = ["GO:BP", "GO:MF", "GO:CC", "REAC", "KEGG"]
GPROFILER = "https://biit.cs.ut.ee/gprofiler/api/gost/profile/"
ARMS = ("standardize", "standardize_clip", "center", "none")
PUBLISHED = {("hidden", "standardize"): 0.681, ("hidden", "center"): 0.684,
             ("sae", "standardize"): 0.620, ("sae", "center"): 0.659}


# ----------------------------------------------------------------------------- inputs
class _Plain(pickle.Unpickler):
    """Unpickler for the Geneformer dictionaries: dictionaries of strings and numbers only."""

    def find_class(self, module, name):
        if (module, name) in {("builtins", "dict"), ("collections", "OrderedDict")}:
            return getattr(importlib.import_module(module), name)
        if module.split(".")[0] == "numpy" and name in {"scalar", "dtype", "float64", "int64"}:
            return getattr(importlib.import_module(module), name)
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def dictionary(name: str) -> dict:
    with (OUT / "model" / name).open("rb") as f:
        return _Plain(f).load()


def _strings(a) -> np.ndarray:
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a], dtype=object)


def section():
    """Counts (CSR parts), gene keys and cell names of the section used by the audited work."""
    import h5py

    with h5py.File(H5AD, "r") as f:
        lib = f["obs"]["library_key"]
        lib = lib["categories"][:][lib["codes"][:]] if isinstance(lib, h5py.Group) else lib[:]
        rows = np.flatnonzero(lib == LIBRARY_KEY)
        lo, hi = int(rows[0]), int(rows[-1]) + 1
        assert hi - lo == len(rows), "the section is not one block of rows"
        indptr = f["X"]["indptr"][lo:hi + 1].astype(np.int64)
        a, b = int(indptr[0]), int(indptr[-1])
        data, indices = f["X"]["data"][a:b], f["X"]["indices"][a:b]
        keys = _strings(f["var"][f["var"].attrs["_index"]][:])
        cells = _strings(f["obs"][f["obs"].attrs["_index"]][lo:hi])
    assert np.array_equal(data, np.round(data)), "X does not hold counts"
    return indptr - a, indices, data, keys, cells


def tokenize(indptr, indices, data, keys):
    """Rank-value encoding of `TranscriptomeTokenizer.tokenize_anndata` and `create_dataset` (V2)."""
    token, median, mapping = (dictionary(n) for n in ("token_dictionary_gc104M.pkl",
                                                      "gene_median_dictionary_gc104M.pkl",
                                                      "ensembl_mapping_dict_gc104M.pkl"))
    mapping = {k: v for k, v in mapping.items() if v in token}
    collapsed = [mapping.get(str(k).upper()) for k in keys]
    mapped = [c for c in collapsed if c is not None]
    assert len(mapped) == len(set(mapped)), "two panel genes map to one identifier; the summing branch is needed"
    in_vocab = np.array([c is not None for c in collapsed])
    col_token = np.array([token[c] if c is not None else -1 for c in collapsed])
    col_median = np.array([median[c] if c is not None else np.nan for c in collapsed])
    n_cells = len(indptr) - 1
    n_counts = np.add.reduceat(data.astype(np.float64), indptr[:-1])
    n_counts[np.diff(indptr) == 0] = 0
    n_counts = n_counts.astype(np.int64)
    cells = []
    for i in range(n_cells):
        sl = slice(indptr[i], indptr[i + 1])
        cols, vals = indices[sl], data[sl]
        order = np.argsort(cols, kind="stable")
        cols, vals = cols[order], vals[order]
        m = in_vocab[cols]
        cols, vals = cols[m], vals[m]
        if len(cols) == 0:
            cells.append(None)                      # the tokenizer drops cells without a vocabulary gene
            continue
        norm = vals / n_counts[i] * 10_000 / col_median[cols]
        ranked = col_token[cols][np.argsort(-norm)][:MODEL_INPUT_SIZE - 2]
        cells.append(np.concatenate([[token["<cls>"]], ranked, [token["<eos>"]]]).astype(np.int64))
    row_of_token = np.full(max(token.values()) + 1, -1, dtype=np.int64)
    for j, (k, c) in enumerate(zip(keys, collapsed)):
        if c is not None and c == str(k):           # the store names a token by its collapsed identifier
            row_of_token[token[c]] = j
    info = dict(n_cells=n_cells, n_genes=len(keys), genes_in_vocabulary=int(in_vocab.sum()),
                genes_named_by_their_own_id=int((row_of_token >= 0).sum()),
                cells_without_vocabulary_gene=int(sum(c is None for c in cells)))
    return cells, row_of_token, info


# ----------------------------------------------------------------------------- gene means (GPU)
def cmd_means() -> None:
    import torch
    from safetensors.torch import load_file
    from transformers import BertForMaskedLM

    indptr, indices, data, keys, _cells = section()
    cells, row_of_token, info = tokenize(indptr, indices, data, keys)
    print(info, flush=True)
    dev = torch.device("cuda")
    model = BertForMaskedLM.from_pretrained(OUT / "model").eval()
    cfg = model.config
    print(dict(hidden_size=cfg.hidden_size, layers=cfg.num_hidden_layers, vocab=cfg.vocab_size), flush=True)

    # The first two blocks give hidden_states[2]; the check below compares them with the full model.
    valid = [c for c in cells if c is not None]
    probe = sorted(valid, key=len)[len(valid) // 2:len(valid) // 2 + 4]
    ids = torch.zeros((4, max(len(c) for c in probe)), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, c in enumerate(probe):
        ids[i, :len(c)], mask[i, :len(c)] = torch.from_numpy(c), 1
    with torch.no_grad():
        full = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[LAYER_INDEX]
        model.bert.encoder.layer = model.bert.encoder.layer[:LAYER_INDEX]
        short = model.bert(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[LAYER_INDEX]
    diff = float((full - short).abs().max())
    print("largest difference between the full model and its first two blocks:", diff, flush=True)
    assert diff < 1e-5
    bert = model.bert.to(dev)

    sae = {k: v.to(dev) for k, v in load_file(OUT / "sae" / "sae.safetensors").items()}
    W, b_enc, x_bias = sae["encoder.weight"].float(), sae["encoder.bias"].float(), sae["bias"].float()
    G = len(keys)
    sum_h = torch.zeros((G, W.shape[1]), dtype=torch.float64, device=dev)
    sum_z = torch.zeros((G, W.shape[0]), dtype=torch.float64, device=dev)
    count = torch.zeros(G, dtype=torch.int64, device=dev)
    rot = torch.from_numpy(row_of_token).to(dev)
    l0_sum, n_tok, se, var_x = 0.0, 0, 0.0, 0.0
    order = sorted(range(len(valid)), key=lambda i: -len(valid[i]))
    t0, start, n_batch = time.time(), 0, 0
    while start < len(order):
        L = len(valid[order[start]])
        B = max(1, min(256, int(3e7 / L ** 2)))
        batch = [valid[i] for i in order[start:start + B]]
        start += B
        ids = torch.zeros((len(batch), L), dtype=torch.long, device=dev)
        mask = torch.zeros_like(ids)
        for i, c in enumerate(batch):
            ids[i, :len(c)], mask[i, :len(c)] = torch.from_numpy(c).to(dev), 1
        with torch.no_grad():
            hs = bert(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[LAYER_INDEX]
            rows = rot[ids]
            rows[mask == 0] = -1
            sel = rows >= 0
            x = hs[sel].to(torch.float16).float()        # the store of the audited work holds float16 rows
            r = rows[sel]
            count.index_add_(0, r, torch.ones_like(r))
            sum_h.index_add_(0, r, x.double())
            for j in range(0, len(x), 16384):
                xb = x[j:j + 16384]
                z = torch.relu((xb - x_bias) @ W.T + b_enc)
                sum_z.index_add_(0, r[j:j + 16384], z.double())
                l0_sum += float((z > 0).sum())
                se += float(((z @ sae["decoder.weight"].float().T + x_bias - xb) ** 2).sum())
            n_tok += len(x)
        n_batch += 1
        if n_batch % 50 == 0:
            print(f"batch {n_batch}, cells {start}/{len(order)}, tokens {n_tok}, {time.time() - t0:.0f} s", flush=True)
    mean_h = (sum_h / count.clamp_min(1)[:, None]).float().cpu().numpy()
    mean_z = (sum_z / count.clamp_min(1)[:, None]).float().cpu().numpy()
    count = count.cpu().numpy()
    np.savez_compressed(OUT / "gene_means.npz", keys=np.array(keys, dtype=object), count=count, hidden=mean_h, sae=mean_z)
    published = json.loads((OUT / "sae" / "metrics.json").read_text())
    info.update(tokens_of_panel_genes=int(n_tok), genes_observed=int((count > 0).sum()),
                mean_active_latents_per_token=l0_sum / n_tok, sum_squared_error_per_token=se / n_tok,
                seconds=round(time.time() - t0), peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                truncation_check_max_abs_diff=diff)
    (OUT / "means_info.json").write_text(json.dumps(dict(info=info, published_metrics=published), indent=1, default=str))
    print(info, flush=True)


# ----------------------------------------------------------------------------- concepts
def cmd_concepts() -> None:
    """Concept universe of `universe_from_gprofiler`: enrichment of the panel, FDR 0.05, at least two panel genes."""
    _, _, _, keys, _ = section()
    raw_path = OUT / "gprofiler_raw.json"
    if not raw_path.exists():
        body = dict(organism="hsapiens", query=[str(k) for k in keys], sources=SOURCES, user_threshold=0.05,
                    all_results=False, ordered=False, no_evidences=False, combined=False,
                    measure_underrepresentation=False, no_iea=False, domain_scope="annotated", numeric_ns="",
                    significance_threshold_method="fdr", background=[], output="json")
        req = urllib.request.Request(GPROFILER, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=600) as r:
            raw_path.write_bytes(r.read())
    res = json.loads(raw_path.read_text())
    row = {str(k): i for i, k in enumerate(keys)}
    cols, terms = [], []
    for t in res["result"]:
        if t["p_value"] > 0.05:
            continue
        q = res["meta"]["genes_metadata"]["query"][t["query"]]
        back = {}
        for name, ensgs in q["mapping"].items():       # as in gprofiler-official: a one-to-one hit returns the name
            for e in ensgs:
                back[e] = name if len(ensgs) == 1 else e
        col = np.zeros(len(keys), dtype=np.int8)
        for ensg, ev in zip(q["ensgs"], t["intersections"]):
            if ev and back.get(ensg) in row:
                col[row[back[ensg]]] = 1
        if col.sum() >= 2 and t["native"] not in {x["term_id"] for x in terms}:
            cols.append(col)
            terms.append(dict(term_id=t["native"], name=t["name"], source=t["source"], n_genes=int(col.sum()),
                              p_value=t["p_value"]))
    M = np.stack(cols, axis=1)
    np.savez_compressed(OUT / "universe.npz", keys=np.array(keys, dtype=object), membership=M,
                        term_id=np.array([t["term_id"] for t in terms], dtype=object))
    pd.DataFrame(terms).to_csv(OUT / "universe_terms.csv", index=False)
    sizes = M.sum(0)
    version = res["meta"].get("version")
    print(dict(enriched_terms=len(res["result"]), concepts=M.shape[1], published_concepts=5650,
               concepts_5_to_100=int(((sizes >= 5) & (sizes <= 100)).sum()), gprofiler_version=version,
               by_source=pd.Series([t["source"] for t in terms]).value_counts().to_dict()))


# ----------------------------------------------------------------------------- probe
def split_genes(genes, valid_frac, test_frac, seed):
    """`_split_genes` of the audited repository; train and validation genes are used together."""
    rng = np.random.default_rng(int(seed))
    uniq = np.array(sorted(set(genes)), dtype=object)
    rng.shuffle(uniq)
    n_test = int(round(len(uniq) * test_frac))
    return sorted(uniq[n_test:].tolist()), sorted(uniq[:n_test].tolist())


def prepare(Xtv, Xte, arm):
    """`probe_prepare` with two more arms. Returns the fitting matrix and the held-out matrices to score."""
    mu, sd = Xtv.mean(0), Xtv.std(0)
    keep = sd > 1e-8
    if arm == "none":
        Ztv, Zte = Xtv[:, keep], Xte[:, keep]
    else:
        scale = sd[keep] if arm == "standardize" else 1.0
        Ztv, Zte = (Xtv[:, keep] - mu[keep]) / scale, (Xte[:, keep] - mu[keep]) / scale
    held = {arm: Zte}
    desc = dict(columns_kept=int(keep.sum()))
    if arm == "standardize":
        lo, hi = Ztv.min(0), Ztv.max(0)
        held["standardize_clip"] = np.clip(Zte, lo, hi)
        outside = (Zte < lo) | (Zte > hi)
        desc.update(nonzero_in_under_1pct_of_fitting_genes=int(((Xtv[:, keep] != 0).mean(0) < 0.01).sum()),
                    nonzero_in_one_fitting_gene=int(((Xtv[:, keep] != 0).sum(0) == 1).sum()),
                    one_gene_over_half_of_column_sum=int((np.abs(Xtv[:, keep]).max(0) > 0.5 * np.abs(Xtv[:, keep]).sum(0)).sum()),
                    columns_with_fitting_z_above_10=int((np.abs(Ztv).max(0) > 10).sum()),
                    share_held_out_outside_range=float(outside.mean()),
                    max_abs_z_held_out=float(np.abs(Zte).max()), max_abs_z_fitting=float(np.abs(Ztv).max()))
    if Ztv.shape[1] > Ztv.shape[0]:
        _, S, Vt = np.linalg.svd(Ztv.astype(np.float64), full_matrices=False)
        V = Vt[:int((S > S[0] * 1e-10).sum())].T
        Ztv = Ztv @ V
        held = {k: v @ V for k, v in held.items()}
    c = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    return c(Ztv), {k: c(v) for k, v in held.items()}, desc


def fit_block(Xtv, Xte, Ytv, Yte, arm):
    """Test AUROC of every concept for one representation, one split and one fitted arm."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    Ztv, held, desc = prepare(Xtv, Xte, arm)
    out = {k: np.full(Ytv.shape[1], np.nan) for k in held}
    iters = np.zeros(Ytv.shape[1], dtype=np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for c in range(Ytv.shape[1]):
            m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, solver="lbfgs").fit(Ztv, Ytv[:, c])
            iters[c] = m.n_iter_[0]
            for k, Z in held.items():
                out[k][c] = roc_auc_score(Yte[:, c], m.decision_function(Z))
    return out, iters, desc


def cmd_probe(control: bool) -> None:
    from joblib import Parallel, delayed, parallel_config

    gm = np.load(OUT / "gene_means.npz", allow_pickle=True)
    un = np.load(OUT / "universe.npz", allow_pickle=True)
    keys = [str(k) for k in gm["keys"]]
    assert keys == [str(k) for k in un["keys"]]
    sizes = un["membership"].sum(0)
    cmask = (sizes >= 5) & (sizes <= 100)
    terms = un["term_id"][cmask]
    observed = gm["count"] > 0
    uni = [k for k, ok in zip(keys, observed) if ok]
    rows = np.flatnonzero(observed)
    Y = un["membership"][:, cmask][rows].astype(np.int8)
    reps = {"hidden": gm["hidden"][rows], "sae": gm["sae"][rows]}
    index = {g: i for i, g in enumerate(uni)}
    print(dict(genes=len(uni), concepts=int(cmask.sum()), hidden=reps["hidden"].shape, sae=reps["sae"].shape), flush=True)
    if control:                                         # labels of the genes permuted: no gene keeps its concepts
        Y = Y[np.random.default_rng(0).permutation(len(Y))]
    jobs, meta = [], []
    for s in range(1 if control else 5):
        tv, te = split_genes(uni, 0.2, 0.1, 0 + s)
        itv, ite = np.array([index[g] for g in tv]), np.array([index[g] for g in te])
        ytv, yte = Y[itv], Y[ite]
        keep = (yte.sum(0) >= 1) & (ytv.sum(0) >= 2) & (ytv.sum(0) < len(itv))
        for rep, M in reps.items():
            for arm in (("standardize",) if control else ("standardize", "center", "none")):
                jobs.append(delayed(fit_block)(M[itv], M[ite], ytv[:, keep], yte[:, keep], arm))
                meta.append(dict(split=f"s{s}", representation=rep, n_tv=len(itv), n_test=len(ite),
                                 concepts=terms[keep], n_tv_pos=ytv[:, keep].sum(0), n_test_pos=yte[:, keep].sum(0)))
    t0 = time.time()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=int(os.environ.get("OMP_NUM_THREADS", "4")), verbose=5)(jobs)
    frames, folds = [], []
    for m, (out, iters, desc) in zip(meta, res):
        for arm, auc in out.items():
            frames.append(pd.DataFrame(dict(split=m["split"], representation=m["representation"], arm=arm,
                                            concept=m["concepts"], n_tv_pos=m["n_tv_pos"], n_test_pos=m["n_test_pos"],
                                            auroc=auc, n_iter=iters)))
            if "share_held_out_outside_range" in desc or arm != "standardize_clip":
                folds.append(dict(split=m["split"], representation=m["representation"], arm=arm, n_tv=m["n_tv"],
                                  n_test=m["n_test"], n_concepts=len(auc), **desc))
    per = pd.concat(frames, ignore_index=True)
    if control:
        out = per.groupby(["representation", "arm"]).auroc.mean().reset_index()
        out.to_csv(OUT / "control.csv", index=False)
        print(out.to_string(index=False), f"\n{time.time() - t0:.0f} s")
        return
    per.to_csv(OUT / "per_concept.csv", index=False)
    pd.DataFrame(folds).drop_duplicates(["split", "representation", "arm"]).to_csv(OUT / "folds.csv", index=False)
    split = per.groupby(["representation", "arm", "split"]).agg(mean_auroc=("auroc", "mean"), n_concepts=("auroc", "size"),
                                                                 max_iter_reached=("n_iter", lambda x: int((x >= 3000).sum()))).reset_index()
    split.to_csv(OUT / "per_split.csv", index=False)
    summ = split.groupby(["representation", "arm"]).mean_auroc.agg(["mean", "std"]).reset_index()
    summ["published"] = [PUBLISHED.get((r, a), np.nan) for r, a in zip(summ.representation, summ.arm)]
    summ.to_csv(OUT / "summary.csv", index=False)
    print(summ.to_string(index=False), f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"means": cmd_means, "concepts": cmd_concepts, "probe": lambda: cmd_probe("--control" in sys.argv)}[cmd]()
