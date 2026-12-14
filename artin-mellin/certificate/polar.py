"""Polar control case. Apply s(s-1) to completed zeta before rotation."""

import argparse
from math import factorial
from pathlib import Path
from flint import arb, acb, acb_series, ctx
from gaussian import check
from engine import certify, HALF, serialize, validate

P, T, J, D, B, LIM = 384, 256, 224, 60, 112, 16


def compute(verbose):
    pi = arb.pi()
    gap = arb(1) / 4
    alpha, beta = pi / 4 - gap, pi / 4 - arb(1) / 256
    h = 2 * pi / P
    X, M, gain = arb(4), arb(10) ** 10, (gap * T).exp()
    c = arb(7) / 1000
    check(3 < pi and J * h < X and (2 * beta).cos() > c and (2 * alpha).cos() / 2 > c, "angles")
    check((4 / arb(1).exp()) ** 4 < 5 and 60 * arb(4).zeta() / (pi * pi * c**4) < M, "majorant")
    ap, am = beta - alpha, beta + alpha
    alias = (
        2
        * M
        * (2 + 2 * beta)
        * (
            ((gap - ap) * T - ap * P).exp() / (1 - (-ap * P).exp())
            + gain * (-am * (P - T)).exp() / (1 - (-am * P).exp())
        )
    )
    check(
        pi * (2 * alpha).cos() * (LIM + 1) ** 2 / 2 > 210
        and pi * (2 * alpha).cos() * (2 * J * h).exp() / 2 > 210,
        "tails",
    )
    trunc = gain * 2 * M * h * arb(-210).exp() / (1 - (-h).exp())
    u, v = X * arb(126) / 1000, X * 3 / 2
    line = gain * 10**12 * X * u.exp() * u**D / factorial(D)
    edge = gain * 10**12 * v.exp() * v ** (B + 1) / factorial(B + 1)
    check(alias + trunc + line + edge < arb(10) ** -26, ("errors", alias, trunc, line, edge))

    def phase(s):
        return (acb(0, alpha) * (s - HALF) + s * pi.log() / 2 - (s / 2).lgamma()).exp() / (
            s * (s - 1)
        )

    xs, weights = [], []
    for j in range(J + 1):
        z = acb(j * h, alpha)
        a = pi * (2 * z).exp()
        vals = [a * n * n for n in range(1, LIM + 1)]
        v = 2 * sum(y * (4 * y - 6) * (-y).exp() for y in vals)
        xs.append(j * h)
        weights.append(h * (z / 2).exp() * v / (1 if j else 2))
    check(2 * sum(abs(w) for w in weights) < 10**12, "norm")
    angle, pieces, centre, rows = certify(xs, weights, phase, 1, T, P, D, B, 1, gap)
    validate(rows, T)
    theta = (acb(HALF, T) / 2).lgamma().imag - T * pi.log() / 2
    count = 1 + (theta + angle) / pi
    check(abs(2 * count - 2 * len(rows)) < arb(1) / 4, "count")
    if verbose:
        print(
            "zeta",
            "Hardy(0)",
            centre.str(18),
            "arg, pieces, positive",
            angle.str(16),
            pieces,
            count.str(15),
        )
    return rows


def independent(rows):
    ctx.cap = 2
    check(arb(T).zeta_nzeros() == len(rows), "FLINT count")
    zeros = acb.zeta_zeros(1, len(rows))
    check(len(zeros) == len(rows), "FLINT list")
    for z, (k, a, b) in zip(zeros, rows):
        check(z.real == HALF and k < 2**64 * z.imag < k + 1, ("FLINT zero", k))
        d = acb_series([z, 1]).zeta()[1] * 2**34
        check(abs(d.real - a) < 1 and abs(d.imag - b) < 1, ("FLINT slope", k))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    ctx.prec = 224
    rows = compute(not args.emit)
    independent(rows)
    if args.emit:
        print(serialize(rows), end="")
    else:
        path = Path(__file__).with_name("zeros-1.txt")
        check(serialize(rows) == path.read_text(encoding="ascii"), path)
        print("Polar and FLINT checks passed.")
