"""Multiplicity and finite-frequency tests for the order-32 example and its subfields.
Run the tensor, quadratic, and zeta certificate checks before this file.
"""

from itertools import product
from math import prod
from pathlib import Path
from flint import arb, acb, ctx
from arithmetic2 import require
from quadratic32 import DISCS, special, HALF

BASE = Path(__file__).resolve().parent
UNIT = 2**65


def rows(name):
    return [
        tuple(map(int, l.split()))
        for l in (BASE / name).read_text(encoding="ascii").splitlines()
    ]


def groups():
    # Tuple entries are the effects on the four square roots 2,3,-1,30.
    yield (1, 1, 1, 1), list(DISCS), 4
    for x, y, i, z in product((1, -1), repeat=4):
        if (x, y, i, z) == (1, 1, 1, 1):
            continue
        if (x == y == 1) != (i == -1 or z == 1):
            continue
        five = x * y * z
        use = []
        for q in DISCS:
            a = (
                (i if q < 0 else 1)
                * (x if q % 8 == 0 else 1)
                * (y if q % 3 == 0 else 1)
                * (five if q % 5 == 0 else 1)
            )
            if a == 1:
                use.append(q)
        require(len(use) == 7, "subgroup")
        yield (x, y, i, z), use, 2


def run():
    ctx.prec = 224
    tensor = rows("zeros-23040000.txt")
    zeta = rows("zeros-1.txt")
    require(all(k + 1 < 32 * 2**64 or k > 32 * 2**64 for k, a, b in zeta), "zeta height")
    heights = {q: [] for q in DISCS}
    heights[1] = [k for k, a, b in zeta if k < 32 * 2**64]
    for q, k, a, b in rows("quadratic-32.txt"):
        heights[q].append(k)
    allk = sorted([k for k, a, b in tensor] + [k for data in heights.values() for k in data])
    gap = min(v - u for u, v in zip(allk, allk[1:]))
    require(
        len(allk) == 374
        and (gap - 1) * 10**10 > 9251416 * 2**64
        and (gap + 1) * 10**10 < 9251417 * 2**64,
        "coincidence",
    )
    print("union, gap", len(allk), (arb(gap) / 2**64).str(14), flush=True)
    cases = list(groups())
    require(len(cases) == 6 and len(set(tuple(z) for _, z, _ in cases)) == 6, "group count")
    chars = {q: special(q) for q in DISCS}
    values = {g: [] for g, _, _ in cases}
    for j, (k, a, b) in enumerate([(0, 0, 0)] + tensor):
        if j:
            t = arb(arb(2 * k + 1) / UNIT, arb(1) / UNIT)
            derivative = acb(arb(a, 1), arb(b, 1)) / 2**34
        else:
            t = arb(0)
            derivative = acb(arb(arb(30397100324484519095) / 10**19, arb(5) / 10**19))
        s = acb(HALF, t)
        z = s.zeta()
        aux = {q: s.dirichlet_l(c) for q, c in chars.items()}
        for g, fields, r in cases:
            w = 1 / (s * z * prod(aux[q] for q in fields) * derivative**r)
            require(w.is_finite() and not w.contains(0), "leading term")
            if not j:
                require(w.imag.contains(0) and w.real < 0, "negative centre")
                values[g].append(w.real)
            else:
                values[g].append(abs(w))

    specs = {
        (1, 1, 1, 1): (275, 26, 3),
        (1, 1, -1, 1): (138, 26, 3),
        (1, 1, -1, -1): (138, 0, 31),
        (1, -1, 1, -1): (116, 90, 2),
        (-1, 1, 1, -1): (110, 90, 2),
        (-1, -1, 1, -1): (137, 34, 3),
    }
    # Reported comparisons, scaled by 10^4. For inconclusive cases, also
    # verify an upper bound on every Rayleigh quotient of bandwidth 32.
    bounds = {
        (1, 1, 1, 1): (None, 268, -114),
        (1, 1, -1, 1): (None, 52963, -30646),
        (1, 1, -1, -1): (3861, 7131, None),
        (1, -1, 1, -1): (None, 13013, -3179),
        (-1, 1, 1, -1): (6883, 33662, None),
        (-1, -1, 1, -1): (1750, 3559, None),
    }
    for g, fields, r in cases:
        simple = len(heights[1]) + sum(len(heights[q]) for q in fields)
        vals = values[g]
        centre = vals[0]
        expected, target, m = specs[g]
        require(simple == expected, "simple count")
        mid = 2 * tensor[target][0] + 1
        for j in range(1, m):
            require(j * (mid + 1) < 32 * UNIT, "bandwidth")
            require(
                [k for k in allk if abs(2 * k + 1 - j * mid) <= j + 1]
                == ([tensor[target][0]] if j == 1 else []),
                "multiple",
            )
        scale = 6 if r == 4 else 1
        contribution = 2 * (arb.pi() / (m + 1)).cos() * vals[1 + target]
        up = (contribution + centre) / scale
        down = (contribution - centre) / scale
        cap = (2 * sum(vals[1:]) + centre) / scale
        top, bottom, barrier = bounds[g]
        require(down * 10000 > bottom, "down")
        if top is not None:
            require(up * 10000 > top, "up")
        if barrier is not None:
            require(cap * 10000 < barrier, "spectral obstruction")
        print(
            g,
            "simple, total",
            simple,
            2 * simple + 199 * r,
            "c0, idx, |c|, up, down, cap",
            centre.str(12),
            target,
            vals[1 + target].str(12),
            up.str(12),
            down.str(12),
            cap.str(12),
            flush=True,
        )


if __name__ == "__main__":
    run()
