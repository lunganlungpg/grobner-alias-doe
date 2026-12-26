"""Which models can a design estimate?"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .ideal import Ideal, Monomial, is_hierarchical, vanishing_ideal, weighted


def identifiable(points, terms: Sequence[Monomial]) -> bool:
    """Can these monomials be fitted together?"""
    P = np.asarray(points, float)
    X = np.column_stack([np.prod(P ** np.array(m), axis=1) for m in terms])
    return np.linalg.matrix_rank(X, tol=1e-9) == len(terms)


def fan(points, tries: int = 300, seed: int = 0, factors=None) -> dict[tuple[Monomial, ...], Ideal]:
    """Saturated models found by random weighted term orders (part of the algebraic fan)."""
    rng, out = np.random.default_rng(seed), {}
    k = len(points[0])
    for _ in range(tries):
        I = vanishing_ideal(points, factors, weighted(rng.exponential(size=k) + 1e-6))
        out.setdefault(tuple(sorted(I.standard)), I)
    return out


def hierarchical_models(points) -> list[tuple[Monomial, ...]]:
    """All saturated hierarchical models that the design can estimate, by enumeration.

    Grows sets of monomials that contain all their divisors. Only for small designs.
    """
    pts = np.array(list(dict.fromkeys(tuple(map(float, p)) for p in points)))
    n, k = pts.shape
    level = {frozenset([(0,) * k])}
    for _ in range(n - 1):
        nxt = set()
        for s in level:
            for m in s:
                for i in range(k):
                    up = m[:i] + (m[i] + 1,) + m[i + 1 :]
                    if up in s:
                        continue
                    t = s | {up}
                    if t not in nxt and is_hierarchical(t) and identifiable(pts, list(t)):
                        nxt.add(t)
        level = nxt
    return [tuple(sorted(s)) for s in level]
