"""The design as a set of points: its vanishing ideal, by the Buchberger-Moeller algorithm.

All arithmetic is exact (fractions), so an alias is an equality and not a small number.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import prod

Monomial = tuple[int, ...]


def lex(a: Monomial):
    """x1 > x2 > ...; powers of early factors are avoided last."""
    return a


def grlex(a: Monomial):
    """Total degree first, then lex."""
    return (sum(a), a)


def grevlex(a: Monomial):
    """Total degree first, then the smallest power of the last factor wins."""
    return (sum(a), tuple(-x for x in reversed(a)))


def weighted(w: Sequence[float]) -> Callable[[Monomial], tuple]:
    """Order by a weighted degree. Different weights give different sets of model terms."""
    return lambda a: (sum(x * y for x, y in zip(w, a)), a)


def name(m: Monomial, factors: Sequence[str]) -> str:
    out = [f if e == 1 else f"{f}^{e}" for f, e in zip(factors, m) if e]
    return "*".join(out) or "1"


@dataclass(frozen=True)
class Ideal:
    """All polynomials that vanish on the design.

    standard: monomials that form a saturated model. Together they fit any data exactly.
    basis: Groebner basis as (leading monomial, coefficients on the standard monomials);
    each entry says that the leading monomial is aliased with this combination.
    """

    points: tuple[tuple[Fraction, ...], ...]
    factors: tuple[str, ...]
    standard: tuple[Monomial, ...]
    basis: tuple[tuple[Monomial, tuple[Fraction, ...]], ...]
    _inverse: tuple[tuple[Fraction, ...], ...]

    def values(self, m: Monomial) -> list[Fraction]:
        return [prod((x**e for x, e in zip(p, m) if e), start=Fraction(1)) for p in self.points]

    def normal_form(self, m: Monomial | str) -> dict[Monomial, Fraction]:
        """The combination of standard monomials that equals m on every design point."""
        y = self.values(self.parse(m) if isinstance(m, str) else m)
        c = [sum(a * b for a, b in zip(row, y)) for row in self._inverse]
        return {s: x for s, x in zip(self.standard, c) if x}

    def parse(self, text: str) -> Monomial:
        """'A*B^2' becomes the exponents (1, 2, ...)."""
        e = [0] * len(self.factors)
        for part in filter(lambda t: t not in ("", "1"), text.replace(" ", "").split("*")):
            f, _, k = part.partition("^")
            if f not in self.factors:
                raise ValueError(f"unknown factor '{f}'")
            e[self.factors.index(f)] += int(k or 1)
        return tuple(e)

    def show(self, m: Monomial | str) -> str:
        """An alias in words, such as 'D = A*B*C'."""
        left = m if isinstance(m, str) else name(m, self.factors)
        return f"{left} = {polynomial(self.normal_form(m), self.factors)}"

    def equations(self) -> list[str]:
        """The Groebner basis as rewriting rules: generalised defining relations."""
        return [
            f"{name(m, self.factors)} = "
            + polynomial({s: x for s, x in zip(self.standard, c) if x}, self.factors)
            for m, c in self.basis
        ]


def polynomial(c: dict[Monomial, Fraction], factors: Sequence[str]) -> str:
    out = ""
    for m, x in c.items():
        size = abs(x)
        term = name(m, factors)
        text = term if size == 1 else (f"{size}" if term == "1" else f"{size} {term}")
        out += (" - " if x < 0 else " + " if out else "") + text
    return out.strip() or "0"


def exact(x) -> Fraction:
    """The number that was meant: 0.1 is 1/10 and 0.3333333333333333 is 1/3.

    A float is not exactly 0.1, so 0.1 + 0.2 + 0.7 = 1 would not hold and the alias would be
    missed. Fractions with a denominator up to 10000 are recognised, everything else is taken as
    the decimal number that is printed.
    """
    if isinstance(x, (Fraction, int, str)):
        return Fraction(x)
    x = float(x)
    near = Fraction(x).limit_denominator(10_000)
    return near if abs(float(near) - x) <= 4e-16 * max(1.0, abs(x)) else Fraction(repr(x))


def vanishing_ideal(
    points: Sequence[Sequence], factors: Sequence[str] | None = None, order=grevlex
) -> Ideal:
    """Buchberger-Moeller: walk through the monomials from small to large.

    A monomial whose values on the design are new becomes a standard monomial. One whose
    values depend on earlier ones gives an alias, and its multiples are skipped.
    """
    pts = tuple(dict.fromkeys(tuple(exact(x) for x in p) for p in points))
    k = len(pts[0])
    factors = tuple(factors or [chr(65 + i) if k <= 26 else f"x{i + 1}" for i in range(k)])
    n = len(pts)
    start = (0,) * k
    queue, waiting = [(order(start), start)], {start}
    standard: list[Monomial] = []
    leading: list[tuple[Monomial, tuple[Fraction, ...]]] = []
    # rows: reduced values, their pivot, and the combination of standard monomials they are
    rows: list[tuple[list[Fraction], int, list[Fraction]]] = []
    while queue:
        _, m = heapq.heappop(queue)
        if any(all(a >= b for a, b in zip(m, lead)) for lead, _ in leading):
            continue
        y = [prod((x**e for x, e in zip(p, m) if e), start=Fraction(1)) for p in pts]
        c = [Fraction(0)] * len(standard)  # m - sum(c * standard) has the values y
        for r, pivot, combo in rows:
            f = y[pivot]
            if f:
                y = [a - f * b for a, b in zip(y, r)]
                for i, x in enumerate(combo):
                    c[i] += f * x
        pivot = next((i for i, x in enumerate(y) if x), None)
        if pivot is None:
            leading.append((m, tuple(c)))
            continue
        d = y[pivot]
        rows.append(([x / d for x in y], pivot, [-x / d for x in c] + [1 / d]))
        standard.append(m)
        for i in range(k):
            up = m[:i] + (m[i] + 1,) + m[i + 1 :]
            if up not in waiting:
                waiting.add(up)
                heapq.heappush(queue, (order(up), up))
    leading = [(m, c + (Fraction(0),) * (n - len(c))) for m, c in leading]
    return Ideal(pts, factors, tuple(standard), tuple(leading), _invert(pts, standard))


def _invert(pts, standard) -> tuple[tuple[Fraction, ...], ...]:
    n = len(pts)
    A = [
        [prod((x**e for x, e in zip(p, m) if e), start=Fraction(1)) for m in standard]
        + [Fraction(int(i == j)) for j in range(n)]
        for i, p in enumerate(pts)
    ]
    for c in range(n):
        q = next(r for r in range(c, n) if A[r][c])
        A[c], A[q] = A[q], A[c]
        d = A[c][c]
        A[c] = [x / d for x in A[c]]
        for r in range(n):
            f = A[r][c]
            if r != c and f:
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return tuple(tuple(row[n:]) for row in A)


def is_hierarchical(terms: Sequence[Monomial]) -> bool:
    """Every divisor of a term is in the set, too."""
    s = set(terms)
    return all(m[:i] + (m[i] - 1,) + m[i + 1 :] in s for m in s for i in range(len(m)) if m[i] > 0)
