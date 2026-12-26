"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import itertools
import sys
import time

import figstyle as fs
import numpy as np

import aliasalgebra as A

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])


def capacity(D, most, draws, rng):
    """Share of the models 'all main effects and g two-factor interactions' that can be fitted."""
    X = np.asarray(D, float)
    k = X.shape[1]
    pairs = list(itertools.combinations(range(k), 2))
    M = np.column_stack([np.ones(len(X)), X])
    Z = np.column_stack([X[:, i] * X[:, j] for i, j in pairs])
    out = []
    for g in range(1, most + 1):
        if g > len(pairs):
            break
        every = list(itertools.combinations(range(len(pairs)), g))
        if len(every) > draws:
            every = [rng.choice(len(pairs), g, replace=False) for _ in range(draws)]
        ok = [
            np.linalg.matrix_rank(np.column_stack([M, Z[:, list(s)]]), tol=1e-9) == k + 1 + g
            for s in every
        ]
        out.append(100 * float(np.mean(ok)))
    return out


def main():
    rng = np.random.default_rng(0)
    pb12, pb20 = A.plackett_burman(12), A.plackett_burman(20)
    best12 = pb12[:, list(A.column_classes(pb12, 5)[0]["columns"])]
    designs = {
        "2^(5-2), 8 runs": A.fraction(3, "AB", "AC"),
        "Plackett-Burman, 12 runs": best12,
        "2^(5-1), 16 runs": A.fraction(4, "ABCD"),
        "2^(6-2), 16 runs": A.fraction(4, "ABC", "BCD"),
        "Plackett-Burman, 12 runs, 6 factors": pb12[:, [0, 1, 2, 3, 4, 6]],
        "Plackett-Burman, 12 runs, 11 factors": pb12,
        "L9, 4 factors at 3 levels": A.l9(),
        "L18, 1 at 2 and 7 at 3 levels": A.l18(),
    }
    rows = []
    for name, D in designs.items():
        p = A.wordlength_pattern(D, 5)
        two = len(np.unique(D)) == 2
        rows.append(dict(design=name, runs=len(D), factors=D.shape[1], strength=A.strength(D), projectivity=A.projectivity(D),
                         resolution=A.generalized_resolution(D) if two else "", A3=p[2], A4=p[3] if len(p) > 3 else 0.0, A5=p[4] if len(p) > 4 else 0.0))  # fmt: skip
    fs.table("designs", rows, 4)

    most = 4 if QUICK else 8
    caps = {k: capacity(designs[k], most, 30 if QUICK else 500, rng) for k in list(designs)[:3]}
    fs.table("capacity", [dict(interactions=g + 1, **{k: v[g] if g < len(v) else 0.0 for k, v in caps.items()}) for g in range(most)], 4)  # fmt: skip

    rows = []
    for n, X in ((12, pb12), (20, pb20)):
        for k in (3, 4) if QUICK else (3, 4, 5, 6):
            if n == 20 and k == 6:
                continue
            for i, c in enumerate(A.column_classes(X, k)):
                rows.append(dict(runs=n, factors=k, rank=i + 1, choices=c["count"], A3=c["pattern"][2], A4=c["pattern"][3] if k > 3 else 0.0,
                                 columns=" ".join(str(j + 1) for j in c["columns"])))  # fmt: skip
    fs.table("column_classes", rows, 5)

    rows = []
    for label, points in {
        "5 scattered points, 2 factors": [(0, 0), (1, 1), (2, 2), (0, 1), (1, 3)],
        "Latin hypercube, 6 points, 2 factors": [(0, 2), (1, 5), (2, 0), (3, 3), (4, 1), (5, 4)],
        "2^(4-1), 8 runs": A.fraction(3, "ABC").tolist(),
        "Plackett-Burman, 3 columns, 8 distinct runs": pb12[:, :3].tolist(),
        "Box-Behnken-like, 7 points, 3 factors": [(0, 0, 0), (1, 1, 0), (-1, 1, 0), (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1)],
    }.items():  # fmt: skip
        if QUICK and len(points) > 6:
            continue
        a, b = A.fan(points, 50 if QUICK else 2000), A.hierarchical_models(points)
        rows.append(
            dict(
                design=label,
                points=len(set(map(tuple, points))),
                found_by_term_orders=len(a),
                all_hierarchical=len(b),
            )
        )
    fs.table("fan", rows)

    rows = []
    for n in (12, 24):
        S = A.half_hadamard(n)
        rows.append(
            dict(
                runs=S.shape[0],
                factors=S.shape[1],
                es2=A.es2(S),
                bound=A.es2_bound(*S.shape),
                smallest_dependent_set=A.spark(S, 4 if QUICK else 6),
            )
        )
    fs.table("supersaturated", rows, 4)

    rows = []
    for n, k in ((12, 11), (20, 8)) if QUICK else ((12, 11), (20, 10), (20, 19), (24, 23)):
        t = time.perf_counter()
        I = A.vanishing_ideal(A.plackett_burman(n)[:, :k])
        rows.append(
            dict(runs=n, factors=k, equations=len(I.basis), seconds=time.perf_counter() - t)
        )
    fs.table("time", rows, 2)

    fig, ax = fs.plt.subplots(1, 2, figsize=(10.5, 3.7), width_ratios=[1.25, 1])
    T = A.alias_table(best12)
    pairs = ["".join(p) for p in itertools.combinations("ABCDE", 2)]
    ax[0].imshow(np.abs(T), cmap="Blues", vmin=0, vmax=0.9)
    for i, j in np.ndindex(*T.shape):
        if abs(T[i, j]) > 1e-9:
            ax[0].text(j, i, "+⅓" if T[i, j] > 0 else "−⅓", ha="center", va="center", fontsize=10)
    ax[0].set_xticks(range(10), pairs)
    ax[0].set_yticks(range(5), list("ABCDE"))
    ax[0].set_title("12 runs: bias of each main effect per unit of an interaction", fontsize=10)
    ax[0].grid(False)
    ax[0].tick_params(length=0)
    ax[0].spines[:].set_visible(False)
    for (label, v), color, style in zip(
        caps.items(), (fs.GREY, fs.BLUE, fs.GREEN), ("x-", "o-", "s-")
    ):
        ax[1].plot(range(1, len(v) + 1), v, style, color=color, label=label, ms=5)
    ax[1].set(
        xlabel="interactions in the model, besides 5 main effects",
        ylabel="models that can be fitted (%)",
        ylim=(-3, 104),
    )
    ax[1].legend(fontsize=9, loc="center right")
    fs.save(fig, "aliasing")


if __name__ == "__main__":
    main()
