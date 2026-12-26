![grobner-alias-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/grobner-alias-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/grobner-alias-doe/actions/workflows/tests.yml)

A regular fraction has a defining relation such as I = ABCD, and all aliases follow from it. Plackett–Burman designs, mixed-level arrays, supersaturated designs and designs with lost runs have none. This package treats any design as a set of points, computes its Gröbner basis in exact fractions, and reads off what is aliased with what, how strongly, and which models can be fitted.

**[Ask for an alias in the browser](https://lunganlungpg.github.io/grobner-alias-doe/)** · [Maths](docs/methods.md)

![Partial aliasing in 12 runs, and which models can be fitted](assets/aliasing.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/grobner-alias-doe
cd grobner-alias-doe
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/
```

```python
import aliasalgebra as A

half = A.vanishing_ideal(A.fraction(3, "ABC"))  # D = ABC
print(half.show("A*B"))  # A*B = C*D

D = A.plackett_burman(12)[:, :5]
print(A.vanishing_ideal(D).show("A*B*C"))  # exact, in thirds
print(A.wordlength_pattern(D))  # [0, 0, 1.11, 0.56, 0]
print(A.projectivity(D), A.generalized_resolution(D))  # 3 3.67

lost = [r for r in A.full_factorial(3, 3).tolist() if r != [2, 2]]  # a run is missing
print(A.vanishing_ideal(lost).equations())  # A^2*B^2 is now aliased with smaller terms
print(A.identifiable(lost, [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2)]))  # True
```

## What came out

| Design | Runs | Factors | Projectivity | Resolution | $A_3$ | $A_4$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $2^{5-2}$ | 8 | 5 | 2 | 3 | 2 | 1 |
| Plackett–Burman, best 5 columns | 12 | 5 | 3 | 3.67 | 1.11 | 0.56 |
| $2^{5-1}$ | 16 | 5 | 4 | 5 | 0 | 0 |
| L9 | 9 | 4 (3 levels) | 2 | – | 8 | 0 |
| L18 | 18 | 1 at 2, 7 at 3 levels | 2 | – | 28 | 52.5 |

- **Partial aliasing is an advantage if few interactions are active.** With 5 factors in 12 runs every model with all main effects and up to 3 interactions can be fitted, and 95 % of those with 4. The regular fraction with 8 runs manages 40 % with one interaction and 9 % with two.
- **The choice of columns matters, but not always at the first words.** The 462 ways to choose 5 of the 11 columns fall into two classes that differ only in $A_5$ (396 and 66 choices). With 20 runs there are nine classes, and $A_3$ varies from 0.40 to 1.04. `column_classes` finds them.
- **$A_3$ is a bias.** The squared biases of all main effects by all two-factor interactions add up to exactly $3A_3$ in two-level designs (tested).
- **Gröbner bases do not find every model.** Each term order gives one saturated model. For 5 scattered points random orders found 3 of the 4 possible hierarchical models, for a Latin hypercube with 6 points 7 of 11. For the half fraction they found all 12.
- **Supersaturated designs:** the half designs of Lin reach the lower bound of $E(s^2)$ for 10 factors in 6 runs and for 22 in 12. In the first one, 4 effects can already depend on each other; in the second any 6 are independent.
- **Exact and still fast.** 23 factors in 24 runs give 276 rules in 0.3 seconds.

```mermaid
flowchart LR
  D[Design points] --> B[Buchberger-Möller, exact fractions]
  B --> S[Standard monomials: a model that fits]
  B --> G[Gröbner basis: alias rules]
  G --> N[Normal form of any product]
  D --> F[Indicator function]
  F --> W[Generalised word lengths, resolution]
  D --> P[Projectivity, strength]
  W --> C[Best columns: minimum aberration]
```

## Limits

- Enumerations over sets of factors grow quickly. Word lengths of designs with equal levels use a fast formula, `projectivity` and `spark` do not.
- Generalised minimum aberration ranks designs before the experiment. It does not say which effects are active afterwards.
- Factors with more than two levels are treated as quantitative in the ideal (powers of the level) and without order in the word lengths. The word lengths do not depend on the coding, the alias rules do.
- `hierarchical_models` lists all models only for small designs (about ten points).

## References

- Deng, L.-Y. and Tang, B. (1999). Generalized resolution and minimum aberration criteria for Plackett–Burman and other nonregular factorial designs. *Statistica Sinica* 9, 1071–1082.
- Lin, D. K. J. (1993). A new class of supersaturated designs. *Technometrics* 35, 28–31.
- Lin, D. K. J. and Draper, N. R. (1992). Projection properties of Plackett and Burman designs. *Technometrics* 34, 423–428.
- Pistone, G., Riccomagno, E. and Wynn, H. P. (2001). *Algebraic Statistics: Computational Commutative Algebra in Statistics*. Chapman & Hall/CRC.
- Pistone, G. and Wynn, H. P. (1996). Generalised confounding with Gröbner bases. *Biometrika* 83, 653–666.
- Xu, H. and Wu, C. F. J. (2001). Generalized minimum aberration for asymmetrical fractional factorial designs. *Annals of Statistics* 29, 1066–1077.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
