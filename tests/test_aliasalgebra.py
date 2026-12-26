import itertools
from fractions import Fraction

import numpy as np
import pytest
import sympy

import aliasalgebra as A

PB12 = A.plackett_burman(12)


def test_regular_fraction_gives_the_defining_relation():
    I = A.vanishing_ideal(A.fraction(3, "ABC"), order=A.lex)
    assert set(I.equations()) == {"A = B*C*D", "B^2 = 1", "C^2 = 1", "D^2 = 1"}
    J = A.vanishing_ideal(A.fraction(3, "ABC"))
    assert J.normal_form("A*B*C*D") == {(0, 0, 0, 0): 1}
    assert J.show("A*B") == "A*B = C*D"


@pytest.mark.parametrize(
    "points",
    [
        A.fraction(3, "AB"),
        A.l9()[:, :3],
        PB12[:, :4],
        [(0, 0), (1, 1), (2, 2), (0, 1), (1, 3), (3, 0)],
    ],
)
def test_against_the_groebner_basis_of_sympy(points):
    k = len(points[0])
    x = sympy.symbols(f"x1:{k + 1}")
    # the vanishing ideal from an elimination ideal: sum of indicators t_i = 1, t_i (x - p_i) = 0
    mine = A.vanishing_ideal(points, order=A.lex)
    polys = []
    for m, c in mine.basis:
        lead = sympy.prod(v**e for v, e in zip(x, m))
        rest = sum(sympy.Rational(q.numerator, q.denominator) * sympy.prod(v**e for v, e in zip(x, s))
                   for q, s in zip(c, mine.standard))  # fmt: skip
        polys.append(sympy.expand(lead - rest))
    G = sympy.groebner(polys, *x, order="lex")
    assert set(G.exprs) == set(polys)  # already a reduced Groebner basis
    for p in mine.points:  # and every polynomial vanishes on the design
        assert all(q.subs(dict(zip(x, p))) == 0 for q in polys)
    # the quotient has as many dimensions as there are points
    assert len(mine.standard) == len(mine.points) and A.is_hierarchical(mine.standard)


def test_normal_forms_are_exact_equalities_on_the_design():
    I = A.vanishing_ideal(PB12[:, :5])
    rng = np.random.default_rng(0)
    for _ in range(30):
        m = tuple(int(e) for e in rng.integers(0, 4, 5))
        left = I.values(m)
        right = [Fraction(0)] * len(I.points)
        for s, c in I.normal_form(m).items():
            right = [a + c * b for a, b in zip(right, I.values(s))]
        assert left == right


def test_wordlength_patterns_from_the_literature():
    assert A.wordlength_pattern(A.fraction(4, "ABC", "BCD")) == pytest.approx([0, 0, 0, 3, 0, 0])
    assert A.wordlength_pattern(A.l9())[:3] == pytest.approx([0, 0, 8])
    classes = A.column_classes(PB12, 5)  # designs 12.5.1 and 12.5.2 of Lin and Draper
    assert [c["count"] for c in classes] == [396, 66]
    assert classes[0]["pattern"] == pytest.approx([0, 0, 10 / 9, 5 / 9, 0])
    assert classes[1]["pattern"] == pytest.approx([0, 0, 10 / 9, 5 / 9, 4 / 9])


def test_three_ways_to_the_wordlength_pattern():
    rng = np.random.default_rng(1)
    for s in (2, 3):
        D = rng.integers(0, s, (14, 4))
        D[:s] = np.arange(s)[:, None]  # every level occurs
        A1 = A.wordlength_pattern(D)
        A2 = [sum(a for _, a in A.words(D, j)) for j in range(1, 5)]
        assert A1 == pytest.approx(A2, abs=1e-9)
        # total: number of coincident pairs of runs
        same = (D[:, None] == D[None]).all(2).sum()
        assert 1 + sum(A1) == pytest.approx(s**4 * same / 14**2)
    mixed = A.l18()
    P = A.wordlength_pattern(mixed)
    assert P[:2] == [0, 0] and 1 + sum(P) == pytest.approx(2 * 3**7 / 18)


def test_indicator_function_counts_the_points():
    D = PB12[:, [0, 1, 2, 3, 9]]
    f = A.indicator(D)
    b0 = len(D) / 2**5
    for x in itertools.product((-1, 1), repeat=5):
        value = b0 * (1 + sum(c * np.prod([x[i] for i in S]) for S, c in f.items()))
        assert value == pytest.approx((D == x).all(1).sum())


def test_strength_projectivity_and_resolution():
    assert A.projectivity(PB12) == 3 and A.strength(PB12) == 2
    assert A.generalized_resolution(PB12[:, :6]) == pytest.approx(3 + 2 / 3)
    assert A.projectivity(A.fraction(3, "AB")) == 2
    assert A.generalized_resolution(A.fraction(4, "ABCD")) == 5
    assert A.strength(A.l18()) == 2 and A.projectivity(A.l18()) == 2
    with pytest.raises(ValueError, match="two-level"):
        A.generalized_resolution(A.l9())


def test_words_of_length_three_are_the_bias_of_the_main_effects():
    for D in (PB12[:, :6], A.plackett_burman(20)[:, :7], A.fraction(3, "AB", "AC")):
        T = A.alias_table(D)
        assert (T**2).sum() == pytest.approx(3 * A.wordlength_pattern(D, 3)[2])
    assert np.abs(A.alias_table(PB12[:, :5])).max() == pytest.approx(1 / 3)


def test_fan_is_part_of_all_hierarchical_models():
    points = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 3)]
    found, every = set(A.fan(points)), set(A.hierarchical_models(points))
    assert found < every and len(every) == 4
    for m in every:
        assert A.identifiable(points, m)


def test_supersaturated_designs_reach_the_bound():
    for n, shape in ((12, (6, 10)), (24, (12, 22))):
        S = A.half_hadamard(n)
        assert S.shape == shape and np.all(S.sum(0) == 0)
        assert A.es2(S) == pytest.approx(A.es2_bound(*shape))
    assert A.spark(A.half_hadamard(12)) == 4


def test_bad_input():
    with pytest.raises(ValueError, match="n must be"):
        A.plackett_burman(16)
    with pytest.raises(ValueError, match="unknown factor"):
        A.vanishing_ideal([(0, 1), (1, 0)]).normal_form("Z")


def test_decimal_levels_are_exact():
    """0.1 + 0.2 + 0.7 is not 1 in floating point, so the most important alias was missed."""
    mixture = [(0.1, 0.2, 0.7), (0.2, 0.3, 0.5), (0.6, 0.1, 0.3), (0.3, 0.3, 0.4)]
    I = A.vanishing_ideal(mixture)
    assert I.show("A") == "A = 1 - C - B"
    assert A.vanishing_ideal([[str(x) for x in p] for p in mixture]).equations() == I.equations()
    centroid = [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1 / 3, 1 / 3, 1 / 3),
        (0.5, 0.5, 0),
        (0.5, 0, 0.5),
    ]
    J = A.vanishing_ideal(centroid)
    assert J.show("A") == "A = 1 - C - B"
    assert all(max(m) <= 2 for m in J.standard)


def test_numbers_are_read_as_they_were_meant():
    assert [A.exact(x) for x in (0.1, 1 / 3, 2.5, 7, "2/7", np.float64(0.7))] == [
        Fraction(1, 10), Fraction(1, 3), Fraction(5, 2), Fraction(7), Fraction(2, 7), Fraction(7, 10),
    ]  # fmt: skip
    assert A.exact(0.33333) == Fraction(33333, 100000)  # five digits are not a third


def test_bound_for_few_columns():
    assert A.es2_bound(12, 5) == 0 == A.es2(A.plackett_burman(12)[:, :5])
