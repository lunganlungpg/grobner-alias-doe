"""Numbers that describe partial aliasing, for any mixture of levels."""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from math import comb

import numpy as np


def coded(D) -> np.ndarray:
    """Level numbers 0, 1, ... of every factor (rows are runs)."""
    D = np.asarray(D)
    return np.stack([np.unique(c, return_inverse=True)[1].ravel() for c in D.T], 1)


def contrasts(levels: int) -> np.ndarray:
    """Orthonormal contrasts for equally likely levels: levels x (levels - 1)."""
    x = np.arange(levels, dtype=float)
    Q = np.linalg.qr(np.vander(x - x.mean(), increasing=True))[0]
    return Q[:, 1:] * np.sign(Q[-1, 1:]) * levels**0.5


def words(D, size: int) -> Iterator[tuple[tuple[int, ...], float]]:
    """(factors, length) of all generalised words with `size` factors.

    The length is the sum of squares of the coefficients of the indicator function that
    belong to these factors, relative to the constant. 0 means that the projection onto
    them is balanced as far as smaller words allow, 1 that a two-level word is complete.
    """
    D = coded(D)
    F = [contrasts(D[:, j].max() + 1)[D[:, j]] for j in range(D.shape[1])]
    for S in itertools.combinations(range(D.shape[1]), size):
        A = F[S[0]]
        for j in S[1:]:
            A = (A[:, :, None] * F[j][:, None, :]).reshape(len(D), -1)
        a = float((A.mean(0) ** 2).sum())
        yield S, a if a > 1e-12 else 0.0


def wordlength_pattern(D, largest: int | None = None) -> list[float]:
    """Generalised wordlength pattern (A1, A2, ...) of Xu and Wu.

    Uses the distances between runs and Krawtchouk polynomials if all factors have the same
    number of levels, and the words themselves otherwise.
    """
    D = coded(D)
    n, k = D.shape
    top = min(largest or k, k)
    s = D.max(0) + 1
    if np.all(s == s[0]):
        q = int(s[0])
        d = (D[:, None] != D[None]).sum(2)
        B = np.bincount(d.ravel(), minlength=k + 1) / n**2
        kraw = lambda j, x: sum(  # noqa: E731
            (-1) ** i * (q - 1) ** (j - i) * comb(x, i) * comb(k - x, j - i) for i in range(j + 1)
        )
        A = [float(sum(B[x] * kraw(j, x) for x in range(k + 1))) for j in range(1, top + 1)]
    else:
        A = [sum(a for _, a in words(D, j)) for j in range(1, top + 1)]
    return [0.0 if abs(a) < 1e-9 else a for a in A]


def less_aberration(a: Sequence[float], b: Sequence[float]) -> int:
    """-1 if pattern a is better than b (generalised minimum aberration), 1 if worse, 0 if equal."""
    for x, y in zip(a, b):
        if abs(x - y) > 1e-8:
            return -1 if x < y else 1
    return 0


def strength(D) -> int:
    """Largest t such that all combinations of any t factors occur equally often."""
    t = 0
    for a in wordlength_pattern(D):
        if a > 0:
            break
        t += 1
    return t


def generalized_resolution(D) -> float:
    """Resolution of Deng and Tang for two-level designs: r + 1 - max |J| / n."""
    D = coded(D)
    if np.any(D.max(0) > 1):
        raise ValueError("generalised resolution is defined for two-level designs")
    for r in range(1, D.shape[1] + 1):
        top = max(a for _, a in words(D, r)) ** 0.5
        if top > 0:
            return r + 1 - top
    return float("inf")


def projectivity(D) -> int:
    """Largest p such that every set of p factors contains all level combinations."""
    D = coded(D)
    s = D.max(0) + 1
    for p in range(1, D.shape[1] + 1):
        for S in itertools.combinations(range(D.shape[1]), p):
            if len(np.unique(D[:, S], axis=0)) < np.prod(s[list(S)]):
                return p - 1
    return D.shape[1]


def indicator(D) -> dict[tuple[int, ...], float]:
    """Indicator function of a two-level design: {factors: coefficient relative to b0}.

    F(x) = b0 (1 + sum of c_S prod_{i in S} x_i) counts how often the point x is in the design.
    """
    D = coded(D)
    if np.any(D.max(0) > 1):
        raise ValueError("the simple indicator function needs two levels coded -1 and 1")
    X = 2.0 * D - 1
    out = {}
    for j in range(1, D.shape[1] + 1):
        for S in itertools.combinations(range(D.shape[1]), j):
            c = float(X[:, S].prod(1).mean())
            if abs(c) > 1e-12:
                out[S] = c
    return out


def alias_table(D) -> np.ndarray:
    """Two-level designs: bias of each main effect (rows) per unit of each interaction."""
    X = 2.0 * coded(D) - 1
    pairs = list(itertools.combinations(range(X.shape[1]), 2))
    M = np.column_stack([np.ones(len(X)), X])
    Z = np.column_stack([X[:, i] * X[:, j] for i, j in pairs])
    return (np.linalg.pinv(M) @ Z)[1:]


# --- supersaturated designs -------------------------------------------------------------


def es2(D) -> float:
    """Average squared inner product between columns, E(s^2)."""
    X = 2.0 * coded(D) - 1
    S = X.T @ X
    i, j = np.triu_indices(len(S), 1)
    return float((S[i, j] ** 2).mean())


def es2_bound(n: int, m: int) -> float:
    """Lower bound of Nguyen (1996) and Tang and Wu (1997) for m > n - 1 balanced columns.

    With fewer columns they can all be orthogonal, and the bound is 0.
    """
    if m <= n - 1:
        return 0.0
    return n * n * (m - n + 1) / ((m - 1) * (n - 1))


def spark(D, most: int = 6) -> int:
    """Smallest number of effects (with the mean) that depend on each other, if at most `most`.

    Models with fewer than half as many active effects are always told apart without noise.
    """
    X = np.column_stack([np.ones(len(np.asarray(D))), 2.0 * coded(D) - 1])
    for k in range(2, min(most, len(X) + 1) + 1):
        for S in itertools.combinations(range(X.shape[1]), k):
            if np.linalg.matrix_rank(X[:, S], tol=1e-9) < k:
                return k
    return most + 1
