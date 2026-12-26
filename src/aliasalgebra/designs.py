"""Well-known designs, and choosing columns from them."""

from __future__ import annotations

import itertools

import numpy as np

from .words import coded, less_aberration, wordlength_pattern

PB = {
    12: "++-+++---+-",
    20: "++--++++-+-+----++-",
    24: "+++++-+-++--++--+-+----",
}


def plackett_burman(n: int) -> np.ndarray:
    """Cyclic Plackett-Burman design with n = 12, 20 or 24 runs and n - 1 columns (-1, 1)."""
    if n not in PB:
        raise ValueError(f"n must be one of {sorted(PB)}")
    row = np.array([1 if c == "+" else -1 for c in PB[n]])
    return np.vstack([[np.roll(row, i) for i in range(n - 1)], -np.ones(n - 1, int)]).astype(int)


def full_factorial(*levels: int) -> np.ndarray:
    return np.array(list(itertools.product(*(range(s) for s in levels))))


def fraction(k: int, *generators: str) -> np.ndarray:
    """Regular two-level fraction: fraction(3, 'ABC') has D = ABC and 8 runs."""
    X = 2 * full_factorial(*[2] * k) - 1
    more = [np.prod([X[:, ord(c) - 65] for c in g], axis=0) for g in generators]
    return np.column_stack([X, *more])


def l9() -> np.ndarray:
    a = full_factorial(3, 3)
    return np.column_stack([a, a.sum(1) % 3, (a[:, 0] + 2 * a[:, 1]) % 3])


def l18() -> np.ndarray:
    """Taguchi's L18 with one factor at two levels and seven at three."""
    rows = """00000000 00111111 00222222 01001122 01112200 01220011 02010212 02121020 02202101
              10022110 10100221 10211002 11012021 11120102 11201210 12021201 12102012 12210120"""
    return np.array([[int(c) for c in r] for r in rows.split()])


def half_hadamard(n: int, branch: int = 0) -> np.ndarray:
    """Supersaturated design of Lin (1993): the runs of a Plackett-Burman design at the high
    level of one column, without this column. n / 2 runs and n - 2 factors."""
    D = plackett_burman(n)
    return np.delete(D[D[:, branch] == 1], branch, axis=1)


def column_classes(D, k: int) -> list[dict]:
    """All choices of k columns, grouped by their generalised wordlength pattern, best first."""
    D = coded(D)
    groups: dict[tuple, dict] = {}
    for S in itertools.combinations(range(D.shape[1]), k):
        A = wordlength_pattern(D[:, S])
        key = tuple(np.round(A, 8))
        groups.setdefault(key, dict(pattern=A, columns=S, count=0))["count"] += 1
    out = list(groups.values())
    from functools import cmp_to_key

    return sorted(out, key=cmp_to_key(lambda a, b: less_aberration(a["pattern"], b["pattern"])))
