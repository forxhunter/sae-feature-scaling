#!/usr/bin/env python3
"""Shared pieces of the round-3 runs (studies 21 to 24).

strict_position_inner
    The position-held-out folds of study13_main.py take as validation set the last 15% of
    each training split in store order. The stores are ordered by position in 56 of the 84
    assays and nearly so in the others, and the cut can fall inside a site, so a median of
    3% (at most 27%) of validation variants lie at a site that also occurs in the fitting
    set. The split below orders the training rows by position and moves the cut to the
    nearest site boundary, so that validation sites, like test sites, never occur in the
    fitting set.
"""
from __future__ import annotations

import numpy as np

STRICT = "position_strict"


def strict_position_inner(positions):
    pos = np.asarray(positions)

    def inner(rest, f, scheme):
        order = rest[np.argsort(pos[rest], kind="stable")]
        p = pos[order]
        cut = max(2, int(0.85 * len(order)))
        starts = np.flatnonzero(np.diff(p) != 0) + 1          # first row of each later site
        if len(starts) == 0:
            raise ValueError("a training split with a single site cannot be split by site")
        b = int(starts[np.argmin(np.abs(starts - cut))])
        return np.sort(order[:b]), np.sort(order[b:])

    return inner
