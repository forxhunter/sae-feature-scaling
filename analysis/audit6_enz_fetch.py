"""Rebuild the data set of a published enzyme-function classifier from UniProt.

Run A of outputs/audit_round6_stage3.md. The published pipeline
(YueHuLab/esmc-sae-enzyme-function, commit 3438608) does not list its proteins. This script
follows its `poc/fetch_microbial_enzymes.py` and `poc/select_subset.py` step by step: the
same query, fields, page size, cap per EC class, cleaning, length filter and sampling of at
most 55 proteins per EC subclass with seed 42. UniProt changes between releases, so the
proteins differ from those of the study.

Usage:  python audit6_enz_fetch.py
Output: outputs/audit6_enz/microbial_enzymes.tsv, microbial_enzymes_5k.tsv, fetch_log.txt
"""
from __future__ import annotations

import random
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "audit6_enz"
FIELDS = "accession,id,protein_name,ec,sequence,organism_name,lineage,annotation_score,ft_domain"
BASE = "https://rest.uniprot.org/uniprotkb/search"
BASE_Q = ("(reviewed:true) AND (ec:*) AND (taxonomy_name:Bacteria OR taxonomy_name:Archaea) "
          "AND (length:[80 TO 1000])")
EC1 = [("EC1", "1.*", 1500), ("EC2", "2.*", 2500), ("EC3", "3.*", 2500), ("EC4", "4.*", 1500),
       ("EC5", "5.*", 1500), ("EC6", "6.*", 1500), ("EC7", "7.*", 1500)]


def fetch_page(query: str, cursor_url: str | None):
    url = cursor_url or BASE + "?" + urllib.parse.urlencode(
        {"query": query, "format": "tsv", "fields": FIELDS, "size": "500"})
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read().decode("utf-8")
                link = r.headers.get("Link", "")
                release = r.headers.get("x-uniprot-release", ""), r.headers.get("x-uniprot-release-date", "")
                total = r.headers.get("x-total-results", "")
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
    m = re.search(r'<([^>]+)>\s*;\s*rel="next"', link) if link else None
    return body, (m.group(1) if m else None), release, total


def fetch_all(query: str, max_count: int):
    rows, cursor, info = [], None, None
    while True:
        body, cursor, release, total = fetch_page(query, cursor)
        info = info or (release, total)
        lines = body.strip().split("\n")          # as published: the page is stripped, its lines are not
        if not rows:
            rows.append(lines[0])
        rows += [ln for ln in lines[1:] if ln.strip()]
        if not cursor or len(rows) - 1 >= max_count:
            break
        time.sleep(0.3)
    return rows, info


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log = [f"fetched (UTC): {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}"]
    all_rows = []
    for name, pattern, cap in EC1:
        rows, (release, total) = fetch_all(f"{BASE_Q} AND (ec:{pattern})", cap)
        if not all_rows:
            all_rows.append(rows[0])
        all_rows += rows[1:]
        log.append(f"{name}: available {total}, fetched {len(rows) - 1} (cap {cap}); UniProt release {release[0]} {release[1]}")
        print(log[-1], flush=True)

    header = all_rows[0].split("\t")
    acc_i, ec_i, seq_i = header.index("Entry"), header.index("EC number"), header.index("Sequence")
    seen, clean, stats = set(), [all_rows[0]], Counter()
    for line in all_rows[1:]:
        stats["total"] += 1
        f = line.split("\t")
        if len(f) < len(header):
            stats["short_row"] += 1
            continue
        acc, ec, seq = f[acc_i], f[ec_i], f[seq_i]
        if acc in seen:
            stats["duplicate"] += 1
            continue
        parts = ec.split(".")
        if len(parts) < 4 or parts[2] == "-":
            stats["short_ec"] += 1
            continue
        if "X" in seq or "U" in seq:
            stats["x_or_u"] += 1
            continue
        seen.add(acc)
        clean.append(line)
        stats["kept"] += 1
    (OUT / "microbial_enzymes.tsv").write_text("\n".join(clean) + "\n")
    log.append("cleaning: " + ", ".join(f"{k} {v}" for k, v in stats.items()))

    # select_subset.py
    random.seed(42)
    with open(OUT / "microbial_enzymes.tsv") as fh:
        head = fh.readline().strip()
        lines = [ln.strip() for ln in fh if ln.strip()]
    cols = head.split("\t")
    ec_i, seq_i = cols.index("EC number"), cols.index("Sequence")
    filtered = [ln for ln in lines if 80 <= len(ln.split("\t")[seq_i]) <= 700]
    groups: dict[str, list[str]] = {}
    for ln in filtered:
        groups.setdefault(".".join(ln.split("\t")[ec_i].split(".")[:3]), []).append(ln)
    balanced = []
    for ec3, items in sorted(groups.items()):
        balanced += random.sample(items, min(55, len(items)))
    (OUT / "microbial_enzymes_5k.tsv").write_text(head + "\n" + "\n".join(balanced) + "\n")
    log.append(f"after the length filter: {len(filtered)}; EC subclasses: {len(groups)}; selected: {len(balanced)} "
               f"(published: 4,868 proteins in 161 subclasses with at least five proteins)")
    (OUT / "fetch_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log[-2:]))


if __name__ == "__main__":
    main()
