"""Records and counts of the wider audit for the whole frame (outputs/audit_round7_protocol_addendum.md).

Round 6 read 76 of the 330 entries of the frame (audit6_records.py). The addendum of round 7
has the other 222 entries read in full text, in twelve batches, with the brief of round 6.
This script merges the records of that reading with those of round 6 and writes the counts
for the whole frame.

Classes of an entry read in round 7:
  no_sae        the full text does not train or use an SAE or transcoder
  not_resolved  the full text could not be obtained from two sources
  no_readout    an SAE is used; no supervised read-out takes its latents as input
  inspected     a read-out on SAE latents with public code, read a second time (CURATED)
  not_inspectable, unclear   as in round 6 (CURATED)
  duplicate     a further version of another entry of the frame
  not_recorded  the batch of the entry has no results file

Output: outputs/audit_round7_records.csv, outputs/audit_round7_numbers.txt

The records of the first reading (outputs/audit_round7_raw/) are not part of the public
archive. Without them the script reads outputs/audit_round7_records.csv as released and
recomputes the counts from it, from the records of round 6 and from the frame.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
RAW = OUT / "audit_round7_raw"
BATCHES = [f"R{i:02d}" for i in range(1, 13)]

# Entries of round 7 with a read-out on SAE latents, or where one could not be excluded.
# Keys are the first eight characters of the Semantic Scholar id. Fields: short name,
# class, read-out, rows of the read-out, scaling of the latents, repository at commit,
# file and lines, note.
CURATED: dict[str, tuple] = {
    # Second reading, 2026-12-12: Zenodo record 21269941 (file md5 a28edb4e...). The package holds
    # the data, a settings file and a script that redraws a UMAP plot; the fitted logistic
    # regression is not in it. The matrix of the ten selected features equals the z-score of
    # the raw columns over all 719 peptides (largest difference 9e-16).
    "eea91d82": ("Antifreeze peptides", "not_inspectable",
                 "logistic regression on ten selected features, one of them an SAE latent", "pooled (mean)",
                 "standardization", "zenodo.org/records/21269941", "data/final_model_settings.json",
                 "fitting code not released; the one SAE latent is nonzero in 689 of 719 peptides and its "
                 "largest standardized value is 8.8"),
}
# Entries that are a further version of another entry of the frame.
DUPLICATE_OF = {"45267cf2": "decd919c"}   # preprint and journal version of the same RNA model
# Stratum of the works of round 7 that use an SAE, from the model the SAE is applied to.
OTHER_STRATUM: set[str] = set()
FIELDS = ["s2_id", "title", "identifier", "batch", "class", "stratum", "short_name", "readout", "rows",
          "scaling", "repository", "location", "note"]
PROTEIN = "protein or nucleic acid"
OTHER = "other biological or chemical"


def assemble() -> list[dict]:
    """Merge the first-reading records of round 7 with CURATED and write the records file."""
    rows = []
    for b in BATCHES:
        batch = json.load(open(RAW / f"batch_{b}.json"))
        res_path = RAW / f"results_{b}.json"
        results = json.load(open(res_path)) if res_path.exists() else [None] * len(batch)
        assert len(results) == len(batch), b
        for m, r in zip(batch, results):
            sid, key = m["s2_id"], m["s2_id"][:8]
            ident = m.get("doi") or (f"arXiv:{m['arxiv']}" if m.get("arxiv") else "")
            row = dict(s2_id=sid, title=m["title"], identifier=ident, batch=b, stratum="", short_name="", readout="",
                       rows="", scaling="", repository="", location="", note="")
            if r is None:
                row["class"] = "not_recorded"
            else:
                assert r["s2_id"] == sid, (b, sid)
                uses = r.get("uses_sae")
                assert uses in ("yes", "no", "unclear"), (b, key, uses)
                if key in DUPLICATE_OF:
                    row.update({"class": "duplicate", "note": f"version of {DUPLICATE_OF[key]}"})
                elif key in CURATED:
                    c = CURATED[key]
                    row.update({"short_name": c[0], "class": c[1], "readout": c[2], "rows": c[3], "scaling": c[4],
                                "repository": c[5], "location": c[6], "note": c[7]})
                elif uses == "no":
                    row["class"] = "no_sae"
                elif uses == "unclear":
                    row.update({"class": "not_resolved", "note": "full text not obtained from two sources"})
                else:
                    assert r.get("supervised_readout_on_sae_latents") == "no", (key, r["title"])
                    row["class"] = "no_readout"
                    repo = (r.get("repo") or "").replace("https://github.com/", "")
                    row["repository"] = f"{repo}@{r['commit'][:7]}" if repo and r.get("commit") else repo
                if row["class"] not in ("no_sae", "not_resolved", "duplicate"):
                    row["stratum"] = OTHER if key in OTHER_STRATUM else PROTEIN
            rows.append(row)
    assert sum(r["short_name"] != "" for r in rows) == len(CURATED)
    with open(OUT / "audit_round7_records.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def counts(rows7: list[dict], rows6: list[dict], frame: list[dict]) -> list[str]:
    ids6, ids7, ids = {r["s2_id"] for r in rows6}, {r["s2_id"] for r in rows7}, {r["s2_id"] for r in frame}
    assert not (ids6 & ids7) and ids6 <= ids and ids7 <= ids
    c7 = Counter(r["class"] for r in rows7)
    rest = len(frame) - len(ids6) - len(ids7)
    read7 = len(rows7) - c7["not_recorded"]
    L = [f"entries of the frame: {len(frame)}",
         f"read in round 6: {len(rows6)}; in the batches of round 7: {len(rows7)}; audited earlier in the manuscript or set "
         f"aside on title and abstract in round 6: {rest}",
         f"round 7, entries with a record: {read7}; batches without a results file: "
         f"{', '.join(sorted({r['batch'] for r in rows7 if r['class'] == 'not_recorded'})) or 'none'} "
         f"({c7['not_recorded']} entries)",
         f"round 7, no SAE or transcoder in the full text: {c7['no_sae']}",
         f"round 7, full text not obtained from two sources: {c7['not_resolved']}",
         f"round 7, further versions of another entry: {c7['duplicate']}",
         f"round 7, distinct works that use an SAE: {read7 - c7['no_sae'] - c7['not_resolved'] - c7['duplicate']}"]
    for st in (PROTEIN, OTHER):
        sub = [r for r in rows7 if r["stratum"] == st]
        c = Counter(r["class"] for r in sub)
        ins = [r for r in sub if r["class"] == "inspected"]
        std = [r for r in ins if r["scaling"] == "standardization"]
        L += ["", f"== round 7, {st}",
              f"works that use an SAE: {len(sub)}; no supervised read-out on SAE latents: {c['no_readout']}; read-out "
              f"described: {c['inspected'] + c['not_inspectable']} (code read: {c['inspected']}; code not public: "
              f"{c['not_inspectable']}); undecided: {c['unclear']}",
              f"of the {len(ins)} with code read: standardization of each latent {len(std)}"
              + (f" ({', '.join(r['short_name'] for r in std)})" if std else "")]
    L += ["", "== whole frame, protein or nucleic acid (rounds 6 and 7)"]
    p6 = [r for r in rows6 if r["stratum"] == PROTEIN]
    p7 = [r for r in rows7 if r["stratum"] == PROTEIN]
    k6, k7 = Counter(r["class"] for r in p6), Counter(r["class"] for r in p7)
    uses = len(p6) - k6["no_sae"] - k6["duplicate"] + len(p7)
    ins = [r for r in p6 + p7 if r["class"] == "inspected"]
    std = [r for r in ins if r["scaling"] == "standardization"]
    L += [f"distinct works that use an SAE: {uses}",
          f"no supervised read-out on SAE latents: {k6['no_readout'] + k7['no_readout']}",
          f"read-out on SAE latents described: {len(ins) + k6['not_inspectable'] + k7['not_inspectable']} (code read: {len(ins)}); "
          f"undecided: {k6['unclear'] + k7['unclear']}",
          f"of the {len(ins)} with code read: standardization of each latent {len(std)}",
          f"with the two protein studies audited earlier: {len(ins) + 2} pipelines with code read, standardization of each "
          f"latent {len(std) + 1}, share {100 * (len(std) + 1) / (len(ins) + 2):.0f}%",
          f"entries of the frame whose use of an SAE is not known: {c7['not_resolved'] + c7['not_recorded']} "
          f"({c7['not_resolved']} full text not obtained, {c7['not_recorded']} without a record)",
          f"entries assigned to a reading in the two rounds: {len(rows6) + len(rows7)}; of these read: "
          f"{len(rows6) + len(rows7) - c7['not_resolved'] - c7['not_recorded']}"]
    dup6 = sum(r["class"] == "duplicate" for r in rows6)
    L += ["", f"entries that are further versions of another entry: {dup6} in round 6, {c7['duplicate']} in round 7, "
              f"{dup6 + c7['duplicate']} in all",
          f"entries of round 7 with a second reading: {sum(r['short_name'] != '' for r in rows7)}; "
          f"pipelines of round 6 with a second reading: 15"]
    for r in rows7:
        if r["short_name"]:
            L.append(f"round 7, second reading, {r['short_name']} ({r['class']}): {r['readout']}; rows: {r['rows']}; scaling: "
                     f"{r['scaling']}; {r['repository']}, {r['location']}; {r['note']}")
    return L


def main() -> None:
    rows7 = assemble() if RAW.exists() else list(csv.DictReader(open(OUT / "audit_round7_records.csv")))
    rows6 = list(csv.DictReader(open(OUT / "audit_round6_records.csv")))
    frame = list(csv.DictReader(open(OUT / "audit_round6_frame.csv")))
    L = counts(rows7, rows6, frame)
    (OUT / "audit_round7_numbers.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
