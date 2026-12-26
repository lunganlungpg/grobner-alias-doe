# Methods

## A design as the zeros of polynomials

Let $\mathcal D \subset \mathbb Q^k$ be the set of distinct runs. All polynomials that are zero on every run form an ideal $I(\mathcal D)$. Two models that differ by an element of $I(\mathcal D)$ predict the same values for all runs, so no data from this design can tell them apart. **Aliasing is equality modulo the ideal.**

A term order $\prec$ ranks the monomials $x^\alpha = x_1^{\alpha_1}\cdots x_k^{\alpha_k}$. The Gröbner basis of the ideal for this order has two uses:

- The monomials that are not multiples of a leading monomial are the *standard monomials*. There are as many as distinct runs, they contain all their divisors, and together they form a saturated model that the design can estimate.
- Every other monomial has a unique *normal form*, a combination of standard monomials with the same values on the design. These are the alias rules. For a regular fraction they are the consequences of its defining relation.

**Algorithm.** Buchberger–Möller goes through the monomials from small to large and evaluates each on the runs. If the vector of values is linearly independent of the earlier ones, the monomial is standard, and its products with $x_1, \dots, x_k$ join the queue. If not, the dependency is an element of the basis, and all multiples are skipped. Everything is done in fractions. The default order compares total degrees first (`grevlex`), so a term is expressed through simpler ones.

The normal form of any function follows from its values: if $Z$ holds the values of the standard monomials on the runs, the coefficients of $x^\alpha$ are $Z^{-1} x^\alpha(\mathcal D)$.

**The fan.** Other orders give other saturated models. `fan` draws weighted orders $\alpha \prec \beta \iff w^\top\alpha < w^\top\beta$ with random weights. `hierarchical_models` enumerates all sets of monomials that contain their divisors and are linearly independent on the design. The first is always a subset of the second.

## Indicator function and word lengths

The indicator function counts how often a point of the full factorial is in the design. In orthonormal contrasts $\chi$ of each factor,

$$F(x) = \sum_{\alpha} b_\alpha \chi_\alpha(x), \qquad b_\alpha = \frac{1}{N} \sum_{x \in \mathcal D} \chi_\alpha(x), \qquad \frac{b_\alpha}{b_0} = \frac1n \sum_{x\in\mathcal D} \chi_\alpha(x),$$

with $N$ points in the full factorial and $n$ runs. For two levels coded $\pm1$ the ratio is $J_S/n$ with $J_S = \sum_x \prod_{i\in S} x_i$. The generalised wordlength pattern is

$$A_j = \sum_{|\alpha| = j} \left(\frac{b_\alpha}{b_0}\right)^2 ,$$

where $|\alpha|$ counts the factors involved. It does not depend on the choice of contrasts. If all factors have $s$ levels it follows from the distances between runs with the Krawtchouk polynomials $P_j$, where $B_i$ is the share of ordered pairs of runs that differ in $i$ factors:

$$A_j = \sum_{i=0}^k B_i P_j(i), \qquad P_j(i) = \sum_{h} (-1)^h (s-1)^{j-h} \binom{i}{h} \binom{k-i}{j-h}.$$

- **Strength** $t$: $A_1 = \dots = A_t = 0$.
- **Generalised minimum aberration**: compare $(A_1, A_2, \dots)$ from the left; smaller is better.
- **Generalised resolution** (two levels): $r + 1 - \max_{|S| = r} |J_S|/n$ for the smallest $r$ with $A_r > 0$.
- **Projectivity** $p$: every set of $p$ factors contains all level combinations.

**$A_3$ and bias.** Fit the main effects of a two-level design of strength 2, while the interactions $\beta_{ij}$ exist but are left out. The effect of factor $l$ is biased by $\sum J_{lij}/n \cdot \beta_{ij}$. Every triple of factors occurs three times, so the squares of all these coefficients add up to $3A_3$.

## Supersaturated designs

With $m \ge n$ factors the columns cannot all be orthogonal. $E(s^2)$ is the mean of the squared inner products of two columns. For balanced columns

$$E(s^2) \ge \frac{n^2 (m-n+1)}{(m-1)(n-1)} .$$

`spark` is the size of the smallest linearly dependent set of effects, the mean included. Two different models with $a$ and $b$ effects can only be confused without noise if $a + b$ is at least this number.

## Checks

- The basis is a reduced Gröbner basis according to `sympy`, for regular, three-level, Plackett–Burman and scattered designs, and all its polynomials vanish on the design.
- Normal forms agree with the monomial on every run, exactly.
- Word lengths: values from the literature; the two formulas agree; $1 + \sum_j A_j$ equals $N/n^2$ times the number of coinciding pairs of runs.
- The indicator function returns the number of times each of the 32 points occurs in a design with a repeated run.
- $\sum$ of squared biases equals $3A_3$ for three designs.
- Lin's supersaturated designs reach the bound.
