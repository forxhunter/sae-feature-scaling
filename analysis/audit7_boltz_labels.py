"""Run B1 of outputs/audit_round7_plan.md, step 2: the residue labels of the Boltz-1 probing study.

Two label sets are rebuilt with the logic of the label scripts of EvolvereLabs/Boltz-interp
(commit 3f99955), which are read and not executed:

  swissprot   `decodability/swissprot_annotation_pipeline.py`: UniProt features of the 100
              proteins of `inputs/SwissProtproteins.txt`; a concept is a feature type with
              its cleaned note or ligand; concepts annotated in at least 10 proteins are kept.
  secondary   `decodability/build_structure_secondary_structure_annotations.py`: the first
              500 proteins of `inputs/swissprot_a5_prefixes.txt`; backbone of the AlphaFold DB
              model; `pydssp.assign(..., out_type="c3")` with prolines excluded as donors;
              helix, strand, coil.

A protein enters a set only if it is among the 486 evaluation proteins and its label length
equals the length of the sequence used for the activations, as in
`run_layer_benchmark.load_dual_matrices`. The counts are compared with the committed
`decodability/data/sae_explore/concept_label_stats.csv`.

Usage:  venv_dssp/bin/python audit7_boltz_labels.py /path/to/Boltz-interp
Output: outputs/audit7_boltz/labels/swissprot.npz, secondary.npz, label_counts.csv, uniprot.tsv, cif/
"""
from __future__ import annotations

import csv
import io
import re
import shlex
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "outputs" / "audit7_boltz"
LAB = OUT / "labels"
FIELDS = ["accession", "reviewed", "protein_name", "length", "sequence", "ec", "ft_act_site", "ft_binding",
          "cc_cofactor", "ft_disulfid", "ft_carbohyd", "ft_lipid", "ft_mod_res", "ft_signal", "ft_transit",
          "ft_helix", "ft_turn", "ft_strand", "ft_coiled", "cc_domain", "ft_compbias", "ft_domain", "ft_motif",
          "ft_region", "ft_zn_fing", "xref_alphafolddb"]
FEATURE_COLS = {"Active site": "active_site", "Binding site": "binding_site", "Disulfide bond": "disulfide_bond",
                "Glycosylation": "glycosylation", "Lipidation": "lipidation", "Modified residue": "modified_residue",
                "Signal peptide": "signal_peptide", "Transit peptide": "transit_peptide", "Helix": "helix",
                "Turn": "turn", "Beta strand": "beta_strand", "Coiled coil": "coiled_coil",
                "Compositional bias": "compositional_bias", "Domain [FT]": "domain", "Motif": "motif",
                "Region": "region", "Zinc finger": "zinc_finger"}
SS = ("secondary_structure:helix", "secondary_structure:strand", "secondary_structure:coil")
AF_URL = "https://alphafold.ebi.ac.uk/files/AF-{pid}-F1-model_v{v}.cif"
AF_VERSIONS = (6, 5, 4, 3, 2, 1)
ATOMS = {"N": 0, "CA": 1, "C": 2, "O": 3}
AA3 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L",
           LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")


def get(url: str, tries: int = 3) -> bytes | None:
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2 ** k)
    return None


# ----------------------------------------------------------------------------- SwissProt concepts
def parse_features(text, base: str) -> list[tuple[str, int, int]]:
    """(concept, start, end) of every feature in one UniProt TSV cell, as in `parse_feature_string`."""
    if not isinstance(text, str) or not text:
        return []
    out = []
    for entry in re.split(r";\s*(?=[A-Z])", text):
        entry = entry.strip()
        pos = re.search(r"(\d+)(?:\.\.(\d+))?", entry)
        if not entry or not pos:
            continue
        start = int(pos.group(1))
        end = int(pos.group(2)) if pos.group(2) else start
        desc = ""
        note = re.search(r'/note="([^"]*)"', entry)
        if note:
            desc = note.group(1)
        lig = re.search(r'/ligand="([^"]*)"', entry)
        if lig:
            desc = lig.group(1) if not desc else f"{desc}; {lig.group(1)}"
        name = base
        if desc:
            clean = re.sub(r"[^\w\s-]", "", desc).strip().replace(" ", "_").lower()[:50]
            name = f"{base}:{clean}" if clean else base
        out.append((name, start, end))
    return out


def encode(length: int, feats, concepts: list[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(concepts)}
    enc = np.zeros((length, len(concepts)), dtype=np.uint8)
    for name, start, end in feats:
        if name in idx:
            enc[max(0, start - 1):min(length, end), idx[name]] = 1
    return enc


def swissprot(repo: Path, lengths: dict[str, int]) -> dict:
    ids = [l.strip() for l in (repo / "decodability/inputs/SwissProtproteins.txt").read_text().splitlines() if l.strip()]
    tsv = LAB / "uniprot.tsv"
    if not tsv.exists():
        q = urllib.parse.urlencode({"query": " OR ".join(f"accession:{p}" for p in ids),
                                    "fields": ",".join(FIELDS), "format": "tsv"})
        tsv.write_bytes(get("https://rest.uniprot.org/uniprotkb/stream?" + q))
    df = pd.read_csv(io.StringIO(tsv.read_text()), sep="\t", low_memory=False)
    prot = {}
    for _, row in df.iterrows():
        seq = row.get("Sequence")
        if not isinstance(seq, str) or not seq:
            continue
        feats = [f for col, base in FEATURE_COLS.items() if col in row.index for f in parse_features(row[col], base)]
        prot[str(row["Entry"])] = (len(seq), feats)
    count = defaultdict(int)
    for _, feats in prot.values():
        for name in {f[0] for f in feats}:
            count[name] += 1
    concepts = sorted(c for c, n in count.items() if n >= 10)
    labels = {p: encode(n, feats, concepts) for p, (n, feats) in prot.items() if lengths.get(p) == n}
    print(f"swissprot: {len(ids)} ids, {len(prot)} returned, {len(labels)} with the length of the activations, "
          f"{len(concepts)} concepts")
    return dict(concepts=concepts, labels=labels)


# ----------------------------------------------------------------------------- secondary structure
def backbone(cif_text: str) -> tuple[np.ndarray, str]:
    """N, CA, C, O coordinates of the first chain of the first atom_site loop, as in `parse_cif_backbone`."""
    lines = cif_text.splitlines()
    i, headers, rows = 0, [], []
    while i < len(lines):
        if lines[i].strip() != "loop_":
            i += 1
            continue
        i += 1
        headers = []
        while i < len(lines) and lines[i].strip().startswith("_"):
            headers.append(lines[i].strip())
            i += 1
        if not headers or not headers[0].startswith("_atom_site."):
            continue
        while i < len(lines):
            s = lines[i].strip()
            if not s or s == "#" or s == "loop_" or s.startswith("_"):
                break
            rows.append(["" if t in {".", "?"} else t.strip("\"'") for t in shlex.split(s, posix=False)])
            i += 1
        break
    col = {h.split(".", 1)[1]: k for k, h in enumerate(headers)}
    res, first = {}, ""
    for r in rows:
        if len(r) < len(headers):
            continue
        if "group_PDB" in col and r[col["group_PDB"]] != "ATOM":
            continue
        if "pdbx_PDB_model_num" in col and r[col["pdbx_PDB_model_num"]] not in {"", "1"}:
            continue
        atom = r[col["label_atom_id"]]
        if atom not in ATOMS:
            continue
        chain = r[col["label_asym_id"]]
        first = first or chain
        if chain != first:
            continue
        try:
            sid = int(r[col["label_seq_id"]])
            xyz = [float(r[col["Cartn_x"]]), float(r[col["Cartn_y"]]), float(r[col["Cartn_z"]])]
        except ValueError:
            continue
        d = res.setdefault(sid, dict(aa=AA3.get(r[col["label_comp_id"]].upper(), "X"),
                                     atoms=np.full((4, 3), np.nan, dtype=np.float32)))
        d["atoms"][ATOMS[atom]] = xyz
    keep = [res[k] for k in sorted(res) if not np.isnan(res[k]["atoms"]).any()]
    return np.stack([d["atoms"] for d in keep]), "".join(d["aa"] for d in keep)


def secondary(repo: Path, lengths: dict[str, int]) -> dict:
    import pydssp

    first500, seen = [], set()
    for line in (repo / "decodability/inputs/swissprot_a5_prefixes.txt").read_text().splitlines():
        pid = line.strip().strip("/").split("/")[-1]
        if pid and pid not in seen:
            first500.append(pid)
            seen.add(pid)
        if len(first500) >= 500:
            break
    want = [p for p in first500 if p in lengths]
    (LAB / "cif").mkdir(exist_ok=True)
    labels, versions, order = {}, defaultdict(int), list(AF_VERSIONS)
    for p in want:
        path = next(iter((LAB / "cif").glob(f"{p}_v*.cif")), None)
        if path is None:
            for v in order:
                raw = get(AF_URL.format(pid=p, v=v))
                if raw:
                    path = LAB / "cif" / f"{p}_v{v}.cif"
                    path.write_bytes(raw)
                    order = [v] + [x for x in AF_VERSIONS if x != v]     # same result, fewer requests
                    break
        if path is None:
            continue
        versions[path.stem.split("_v")[1]] += 1
        try:
            coords, seq = backbone(path.read_text())
            ss = np.asarray(pydssp.assign(coords, donor_mask=np.array([a != "P" for a in seq]), out_type="c3")).astype(str).reshape(-1)
        except (AssertionError, ValueError):
            continue
        if len(ss) != len(seq) or lengths[p] != len(seq):
            continue
        enc = np.zeros((len(ss), 3), dtype=np.uint8)
        enc[np.arange(len(ss)), [{"H": 0, "E": 1}.get(s, 2) for s in ss]] = 1
        labels[p] = enc
    print(f"secondary: first 500 of the list {len(first500)}, among the 486 proteins {len(want)}, "
          f"with labels of the right length {len(labels)}; AlphaFold DB versions {dict(versions)}")
    return dict(concepts=list(SS), labels=labels)


def domains(col: np.ndarray) -> int:
    return int((np.diff(np.concatenate([[0], col.astype(np.int8)])) == 1).sum())


def main() -> None:
    repo = Path(sys.argv[1])
    LAB.mkdir(parents=True, exist_ok=True)
    lengths = {r["protein"]: int(r["length"]) for r in csv.DictReader((OUT / "proteins.csv").open())}
    ref = pd.read_csv(repo / "decodability/data/sae_explore/concept_label_stats.csv")
    rows = []
    for name, built in (("swissprot", swissprot(repo, lengths)), ("secondary", secondary(repo, lengths))):
        ids = sorted(built["labels"])
        np.savez_compressed(LAB / f"{name}.npz", ids=np.array(ids), concepts=np.array(built["concepts"]),
                            **{f"y_{p}": built["labels"][p] for p in ids})
        n_res = sum(built["labels"][p].shape[0] for p in ids)
        for j, c in enumerate(built["concepts"]):
            r = ref[(ref.concept_set == name) & (ref.concept == c)]
            rows.append(dict(concept_set=name, concept=c,
                             pos_residues=sum(int(built["labels"][p][:, j].sum()) for p in ids),
                             pos_domains=sum(domains(built["labels"][p][:, j]) for p in ids),
                             n_proteins_with_concept=sum(int(built["labels"][p][:, j].any()) for p in ids),
                             set_n_proteins=len(ids), set_n_residues=n_res,
                             committed_pos_residues=int(r.pos_residues.iloc[0]) if len(r) else np.nan,
                             committed_pos_domains=int(r.pos_domains.iloc[0]) if len(r) else np.nan,
                             committed_set_n_proteins=int(r.set_n_proteins.iloc[0]) if len(r) else np.nan,
                             committed_set_n_residues=int(r.set_n_residues.iloc[0]) if len(r) else np.nan))
        missing = set(ref[ref.concept_set == name].concept) - set(built["concepts"])
        print(f"{name}: concepts of the committed table that were not rebuilt: {sorted(missing)}")
    df = pd.DataFrame(rows)
    df.to_csv(LAB / "label_counts.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
