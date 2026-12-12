"""Records and counts of the wider audit of published pipelines (outputs/audit_round6_protocol.md).

The sampling frame (outputs/audit_round6_frame.csv) is every work that Semantic Scholar listed
on 2026-12-11 as citing one of the three SAE releases evaluated in the manuscript. Works whose
title or abstract names a sparse autoencoder, and 28 further works whose topic made the use of
one possible, were read; the classifications below are the outcome. Every pipeline with code
read (class "inspected") was read a second time in its code at the location given: those
classified as standardizing before the re-runs, the others on 2026-12-11 after them.

Classes of a work:
  no_sae           does not train or use an SAE or transcoder
  not_biological   uses one on a model that is not of biological sequences, structures, cells
                   or molecules (keyword screen only; these works were not read and have no record)
  no_readout       no supervised read-out takes SAE latents as input
  unclear          could not be decided from the accessible text and code
  not_inspectable  a read-out on SAE latents is described; its code is not public
  inspected        the code of the read-out was read

Output: outputs/audit_round6_records.csv, outputs/audit_round6_numbers.txt

The first reading of each work followed outputs/audit_round6_brief.md. This script merges the
records of that reading (outputs/audit_round6_raw/, not part of the public archive) with the
corrections made at the second reading, which are the entries of CURATED below. Without the
raw records it reads outputs/audit_round6_records.csv as released and recomputes the counts
of outputs/audit_round6_numbers.txt from it and from the frame.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
RAW = OUT / "audit_round6_raw"

# Works with a read-out on SAE latents, or where one could not be excluded. Keys are the
# first eight characters of the Semantic Scholar id. Fields: short name, class, read-out,
# rows of the read-out, scaling of the latents, repository at commit, file and lines, note.
CURATED = {
    # protein and nucleic-acid models
    "867845f3": ("Boltz-1 probing", "inspected", "logistic regression", "per residue", "standardization",
                 "EvolvereLabs/Boltz-interp@3f99955", "decodability/linear_probe.py 70-83",
                 "StandardScaler fitted in each fold; held-out values not bounded; Top-k SAE with k = 256 of 2,048"),
    "65458052": ("Neuropeptide classifier", "inspected", "logistic regression", "pooled (maximum)", "standardization",
                 "akulikova64/neuropeptide_SAE_project@d6c9bc8", "src/python/train_log_reg_l18.py 131-135",
                 "InterPLM layer 18 and ESMC-6B layer 60; top N latents by one-latent F1; re-run in this work"),
    "2dcdde5f": ("Enzyme function", "inspected", "logistic regression", "pooled (mean)", "standardization",
                 "YueHuLab/esmc-sae-enzyme-function@3438608", "poc/benchmark_microbial.py 146-153, 182-186",
                 "ESMC-6B layer 60; the magnitude variant is standardized, the binary variant is not"),
    "335aad59": ("ProtGPT2 collapse", "inspected", "random forest", "pooled (mean)", "standardization",
                 "paninishah/plm-steering-audit@4a61381", "notebooks/61-ai4dd-sae-vs-raw-trained-properly.ipynb, cell 9",
                 "a tree model is unchanged by a monotone rescaling of one feature"),
    "0544168c": ("Nanobody thermostability", "inspected", "ridge regression", "pooled (mean)", "maximum absolute value",
                 "matsunagalab/paper_nanobody-thermostability-sae@cf80491", "sparse_autoencoder/analyze_sae.py 256-270",
                 "MaxAbsScaler fitted on the training split"),
    "e106efac": ("Antibody language models", "inspected", "logistic regression", "pooled (mean)", "none; min-max in one path",
                 "Zenodo 10.5281/zenodo.19836471", "scripts/feature_identification_TopK.py 257-282; nested-dropout/feature_identification_nested.py 96-108",
                 "no scaler for the Top-k SAE; MinMaxScaler for the ordered SAE"),
    "2ea70e3f": ("GOLF", "inspected", "ridge regression", "pooled (mean)", "none",
                 "amirgroup-codes/GOLF@5e51158", "SAE/probe_sae.py 79-99", ""),
    "02e080cc": ("VFUSE", "inspected", "logistic regression", "pooled", "none",
                 "michaelwaves/vfuse@27dc75f", "detectors/src/detectors/pipelines/fit.py 18-39",
                 "repository identified from the SAE configuration, not from a link in the paper"),
    "9031e7a3": ("BiRNA-BERT", "inspected", "k nearest neighbours", "pooled (mean)", "none",
                 "SadatHossain01/SPIRAL@00bbcb2", "notebooks/family_alignment_analysis.ipynb, cell 8", ""),
    "d3eb6c3a": ("FoldSAE", "inspected", "logistic regression", "per residue", "none",
                 "wz7475/SAEtoRuleRFDiffusion@2487113", "scripts/structures/probes/train_probes.py 59-71",
                 "a second script, which refers to files absent from the repository, applies MinMaxScaler"),
    "c9a5664f": ("Hidden State Genomics", "inspected", "convolutional network", "per token", "none",
                 "ek775/Hidden-State-Genomics@05bb746", "hsg/cisplatinRNA/CNNtrain.py 129-137", ""),
    "b836b8f0": ("MotifAE", "inspected", "one gate per latent", "per residue", "none",
                 "CHAOHOU-97/MotifAE@8dd6a75", "gate/2_gate_model.ipynb",
                 "three entries of the frame are versions of this work"),
    "b78f2b1b": ("Interaction fingerprints", "not_inspectable", "tabular model", "", "", "", "", "abstract only; no repository found"),
    "92b62ecb": ("Generative latent priors", "not_inspectable", "one-latent logistic and linear probes", "per residue; pooled (mean)", "", "", "",
                 "the paper describes no scaling"),
    "0faa3fe0": ("PairSAE", "not_inspectable", "lasso", "pooled (maximum)", "", "", "", "no scaling stated for the lasso"),
    "a1dc2a0e": ("ProtSAE", "not_inspectable", "linear probes", "", "", "nju-websoft/ProtSAE@d496e44", "",
                 "the repository has no probe script"),
    "3b1387a5": ("Structure tokens", "not_inspectable", "logistic regression", "per residue", "", "", "",
                 "code behind a private link"),
    "cbc37139": ("ESMFold trunk", "not_inspectable", "ridge and logistic regression", "per residue", "", "", "",
                 "its appendix reports that the sign of the difference between two SAE codes in k-nearest-neighbour "
                 "retrieval changes with the pooling and scaling of the descriptor"),
    "ab24d699": ("ESMCapsid", "unclear", "SGD classifier", "per token", "division by the standard deviation",
                 "liusihang/ESMCapsid@e0faccf", "Code/03_sae_faiss_code/train_sae_hybrid.py 1705-1754",
                 "StandardScaler(with_mean=False) on all rows; runs only if a label file exists that no code writes"),
    "65918781": ("Curated annotations", "unclear", "", "", "", "", "", "abstract only"),
    "de72a462": ("Steered variant effects", "unclear", "", "", "", "", "", "abstract only"),
    "20471ce3": ("Validation framework", "unclear", "logistic regression", "pooled (mean)", "", "", "",
                 "not stated whether the probe takes latents or reconstructions"),
    "7812abf7": ("Binding rules", "unclear", "", "per residue", "", "", "", "the fitted model takes reconstructions; code not released"),
    # single-cell, spatial and chemical models
    "14960a43": ("interpreTFM", "inspected", "logistic regression", "pooled (mean over the tokens of a gene)", "standardization",
                 "maiziezhoulab/interpreTFM@cbfd673", "src/interpretfm/gene_readout.py 253-266, 283-285",
                 "its documentation notes that standardization inflates rare activations and reports a centred variant"),
    "a8ef125d": ("SAFFRON", "inspected", "orthogonal matching pursuit; ridge", "per spot", "standardization",
                 "chitra-lab/SAFFRON@c11c6d1", "saffron/omp.py 41-45, 59-70",
                 "StandardScaler fitted on all rows before the folds are made"),
    "386c8236": ("Chemical language model", "inspected", "logistic and ridge regression", "pooled (mean and maximum)", "fixed rescaling",
                 "ckennetha/intermol@48d8df4", "notebooks/probe_latents.ipynb; intermol/main/normalize.py 18-27",
                 "each latent divided once by its maximum activation, as in InterPLM"),
    "9790eb77": ("Molecular transformers", "not_inspectable", "gradient-boosted trees", "pooled (maximum)", "", "", "", ""),
    "a7bfe68f": ("Chemistry language model", "not_inspectable", "logistic regression", "per molecule", "", "", "", ""),
    "01642c96": ("Single-cell concepts", "not_inspectable", "logistic regression", "per cell", "", "", "", ""),
    "ca635ab0": ("Ground-truth evaluation", "unclear", "", "", "", "", "", "abstract only"),
}
DUPLICATE_OF = {"2440db6a": "b836b8f0", "e65bc92e": "b836b8f0", "ac023052": "a644c5ae"}
ALREADY_AUDITED = ("From Mechanistic Interpretability to Mechanistic Biology", "Sparse Autoencoders for Low-N")
FIELDS = ["s2_id", "title", "identifier", "stratum", "class", "short_name", "readout", "rows", "scaling",
          "repository", "location", "note"]


def assemble() -> list[dict]:
    """Merge the first-reading records with CURATED and write the records file."""
    meta, rows = {}, []
    for b in "ABCDE":
        for m in json.load(open(RAW / f"batch_{b}.json")):
            meta[m["s2_id"]] = m
        for r in json.load(open(RAW / f"results_{b}.json")):
            sid = r["s2_id"]
            m = meta[sid]
            ident = m.get("doi") or (f"arXiv:{m['arxiv']}" if m.get("arxiv") else "")
            row = dict(s2_id=sid, title=r["title"], identifier=ident,
                       stratum="other biological or chemical" if b == "D" else "protein or nucleic acid",
                       short_name="", readout="", rows="", scaling="", repository="", location="", note="")
            key = sid[:8]
            if key in DUPLICATE_OF:
                row.update({"class": "duplicate", "note": f"version of {DUPLICATE_OF[key]}"})
            elif key in CURATED:
                c = CURATED[key]
                row.update({"short_name": c[0], "class": c[1], "readout": c[2], "rows": c[3], "scaling": c[4],
                            "repository": c[5], "location": c[6], "note": c[7]})
            elif r.get("uses_sae") != "yes":
                row["class"] = "no_sae"
            else:
                assert r.get("supervised_readout_on_sae_latents") == "no", (key, r["title"])
                row["class"] = "no_readout"
                row["repository"] = (r.get("repo") or "").replace("https://github.com/", "")
            rows.append(row)
    assert len(rows) == 76 and sum(r["short_name"] != "" for r in rows) == len(CURATED)
    with open(OUT / "audit_round6_records.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r[k] for k in FIELDS} for r in rows)
    return rows


def main() -> None:
    have_raw = RAW.exists()
    rows = assemble() if have_raw else list(csv.DictReader(open(OUT / "audit_round6_records.csv")))
    frame = list(csv.DictReader(open(OUT / "audit_round6_frame.csv")))
    scr = Counter(r["keyword_screen"] for r in frame)
    frame_screen = {r["s2_id"]: r["keyword_screen"] for r in frame}
    kw = "SAE term in title or abstract"
    read_kw = [r for r in rows if frame_screen[r["s2_id"]] == kw]
    n_prot = sum(1 for r in read_kw if r["stratum"] == "protein or nucleic acid")
    n_other, n_full = len(read_kw) - n_prot, len(rows) - len(read_kw)
    n_set_aside = scr[kw] - len(read_kw) - len(ALREADY_AUDITED)
    if have_raw:
        size = {b: len(json.load(open(RAW / f"batch_{b}.json"))) for b in "ABCDE"}
        assert (n_prot, n_other, n_full) == (size["A"] + size["B"] + size["C"], size["D"], size["E"])
    L = [f"works in the frame: {len(frame)}",
         f"keyword screen: {scr['SAE term in title or abstract']} with an SAE term in title or abstract, "
         f"{scr['no SAE term']} without, {scr['no abstract in index']} without an abstract in the index",
         f"of the {scr['SAE term in title or abstract']}: {len(ALREADY_AUDITED)} already audited in the manuscript, "
         f"{n_set_aside} on models that are not of biological sequences, structures, cells or molecules (not read), "
         f"{n_prot} on protein or nucleic-acid models, {n_other} on single-cell, spatial or chemical models",
         f"works without an SAE term in title or abstract read in full text: {n_full}",
         f"works read: {len(rows)}",
         f"works of the frame neither read, nor audited earlier, nor set aside on title and abstract: "
         f"{len(frame) - len(rows) - len(ALREADY_AUDITED) - n_set_aside}",
         f"second reading of the code at the location given: all {sum(1 for r in rows if r['class'] == 'inspected')} "
         f"pipelines with code read; classifications changed: 0"]
    for st in ("protein or nucleic acid", "other biological or chemical"):
        sub = [r for r in rows if r["stratum"] == st]
        c = Counter(r["class"] for r in sub)
        uses = len(sub) - c["no_sae"] - c["duplicate"]
        ins = [r for r in sub if r["class"] == "inspected"]
        sc = Counter(r["scaling"] for r in ins)
        std = [r for r in ins if r["scaling"] == "standardization"]
        unpooled = [r for r in std if not r["rows"].startswith("pooled")]
        L += ["", f"== {st}",
              f"entries read: {len(sub)}; duplicates: {c['duplicate']}; no SAE: {c['no_sae']}; distinct works that use an SAE: {uses}",
              f"no supervised read-out on SAE latents: {c['no_readout']}",
              f"read-out on SAE latents described: {c['inspected'] + c['not_inspectable']} "
              f"(code read: {c['inspected']}; code not public: {c['not_inspectable']}); undecided: {c['unclear']}",
              f"of the {len(ins)} with code read: standardization of each latent {len(std)} "
              f"({', '.join(r['short_name'] for r in std)}); another scaling "
              f"{sum(1 for r in ins if r['scaling'] not in ('standardization', 'none'))}; no scaling {sc['none']}",
              f"standardization of latents that are not pooled over the sequence: {len(unpooled)} "
              f"({', '.join(r['short_name'] for r in unpooled)})",
              f"standardization followed by a linear or logistic model: "
              f"{sum(1 for r in std if 'forest' not in r['readout'])}"]
    L += ["", "== with the two protein studies of the frame audited earlier (InterProt: no scaling; low-N SAE probes: standardization, pooled)",
          ]
    prot = [r for r in rows if r["stratum"] == "protein or nucleic acid" and r["class"] == "inspected"]
    n_std = sum(1 for r in prot if r["scaling"] == "standardization") + 1
    L += [f"pipelines with code read: {len(prot) + 2}; standardization of each latent: {n_std}; "
          f"share {100 * n_std / (len(prot) + 2):.0f}%"]
    # The protocol lists linear and logistic regression, lasso, ridge, an MLP and a tree
    # model as read-outs. Three pipelines with other read-outs were also counted.
    listed = ("regression", "forest", "lasso", "MLP", "tree")
    other = [r for r in prot if not any(w in r["readout"] for w in listed)]
    L += [f"read-outs outside the types listed in the protocol: {len(other)} "
          f"({', '.join(r['short_name'] + ': ' + r['readout'] for r in other)}); scaling of these: "
          f"{', '.join(sorted(set(r['scaling'] for r in other)))}",
          f"without them: {len(prot) - len(other)} pipelines with code read, standardization of each latent "
          f"{sum(1 for r in prot if r['scaling'] == 'standardization' and r not in other)}; with the two studies audited "
          f"earlier: {len(prot) - len(other) + 2} pipelines, standardization of each latent "
          f"{sum(1 for r in prot if r['scaling'] == 'standardization' and r not in other) + 1}",
          f"works of the frame without an abstract in the index that were not read: "
          f"{scr['no abstract in index'] - sum(1 for r in rows if frame_screen.get(r['s2_id']) == 'no abstract in index')}"]
    (OUT / "audit_round6_numbers.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
