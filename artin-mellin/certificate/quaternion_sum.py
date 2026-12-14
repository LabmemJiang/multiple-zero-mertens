"""The ideal Moebius sum for the octic quaternion field.
Requires the zero and central derivative checks in signed_zeros.py first.
"""

from fractions import Fraction
from itertools import combinations
from pathlib import Path
from flint import acb, arb, ctx, dirichlet_char
from arithmetic2 import quadratic, require

UNIT = 2**65
BASE = Path(__file__).resolve().parent


def table(n):
    lines = (BASE / f"zeros-{n}.txt").read_text(encoding="ascii").splitlines()
    return [tuple(map(int, row.split())) for row in lines]


def coefficients(data):
    chars = []
    for n in (5, 41, 205):
        c = dirichlet_char(n, n - 1)
        chi = quadratic(n, n)
        require(c.is_primitive() and c.parity() == 0 and c.order() == 2, "quadratic")
        require(all(c(j) == chi[j] for j in range(n)), "Conrey convention")
        chars.append(c)

    def principal(s, d):
        a = s * s.zeta()
        for c in chars:
            a *= s.dirichlet_l(c)
        return 1 / (a * d**2)

    # Use the open interval certified by both central computations.
    d0 = arb(arb(165218679617368964) / 10**17, arb(1) / 10**17)
    c0 = principal(acb(arb(1) / 2), d0)
    require(c0.imag.contains(0) and -165847 < c0.real * 100000 < -165846, ("bias", c0))
    print("central coefficient", c0.real.str(16))
    for i, lower in ((650, 146618), (72, 91631)):
        k, a, b = data[42025][i]
        rho = acb(arb(1) / 2, arb(arb(2 * k + 1) / UNIT, arb(1) / UNIT))
        d = acb(arb(a, 1), arb(b, 1)) / 2**34
        c = abs(principal(rho, d))
        require(lower < 100000 * c < lower + 1, ("principal part", i, c))
        print("frequency, absolute principal coefficient", rho.imag.str(15), c.str(13))


def differences(data):
    # Physical points are i*A + j*B. The second chain runs backwards.
    heights = [2 * k + 1 for rows in data.values() for k, _, _ in rows]
    require(len(set(heights)) == len(heights) == 1528, "positive heights")
    A, B = (2 * data[42025][i][0] + 1 for i in (650, 72))
    points = [(0, k) for k in range(7)] + [(1, -k) for k in range(7)]
    hits = []
    for (x, y), (u, v) in combinations(points, 2):
        i, j = u - x, v - y
        h, rad = abs(i * A + j * B), abs(i) + abs(j)
        require(rad < h and h + rad < 256 * UNIT, "bandwidth and distinctness")
        candidates = [w for w in heights if abs(h - w) <= rad + 1]
        if i == 1 and j == 0:
            want = [A]
        elif i == 0 and abs(j) == 1:
            want = [B]
        else:
            want = []
        require(candidates == want, ("unexpected frequency", i, j))
        hits.extend(candidates)
    require(hits.count(A) == 1 and hits.count(B) == 12, "chain edges")
    r = Fraction(5, 8)
    Q = (146618 + 2 * 91631 * sum(r ** (2 * j + 1) for j in range(6))) / (
        100000 * sum(r ** (2 * j) for j in range(7))
    )
    require(Q > Fraction(203759, 100000), "Rayleigh")
    require(
        Q - Fraction(165847, 100000) > Fraction(3791, 10000)
        and Q + Fraction(165846, 100000) > Fraction(36960, 10000),
        "bounds",
    )
    print("91 differences, 13 edges, strict lower bound", Q)


if __name__ == "__main__":
    ctx.prec = 288
    data = {n: table(n) for n in (1, 5, 41, 205, 42025)}
    differences(data)
    coefficients(data)
    print("Quaternion field oscillation checks passed.")
