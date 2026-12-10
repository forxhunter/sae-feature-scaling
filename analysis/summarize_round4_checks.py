#!/usr/bin/env python3
"""Collect the result lines of the pilot checks of the round-4 runs.

The checks of study25_position_clipping.py and study26_residue_probes.py print lines that
start with "[check]". The logs also hold warnings with the paths of the machine they ran
on and are not released; this script copies the result lines to one text file.

Output: outputs/round4_checks.txt
"""
from __future__ import annotations

from pathlib import Path

O = Path(__file__).resolve().parent / "outputs"
LOGS = (("study25_check_4cores.log", "E9 pilot with 4 threads (criterion missed; kept as a record)"),
        ("study25_check.log", "E9 pilot with 5 threads, the thread count of the stored runs"),
        ("study26_check_v1.log", "E10 first check, each convention fitted on uncentred features "
                                 "(criterion missed; kept as a record)"),
        ("study26_check.log", "E10 check, every convention fitted on centred features"))


def main() -> None:
    out = []
    for name, title in LOGS:
        lines = [x.rstrip() for x in (O / name).read_text().splitlines() if x.startswith("[check]")]
        assert lines, name
        assert not any("/home/" in x or "/mnt/" in x for x in lines), name
        out += [f"== {name}: {title}"] + lines + [""]
    (O / "round4_checks.txt").write_text("\n".join(out))
    print(f"wrote outputs/round4_checks.txt ({len(out)} lines)")


if __name__ == "__main__":
    main()
