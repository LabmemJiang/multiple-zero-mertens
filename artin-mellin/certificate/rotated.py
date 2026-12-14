"""Regenerate and check the certificates for the CM representations of 52 and 68.

Use --emit N to print the canonical rows on stdout without consulting the files.
All intervals, including the analytic error budgets, are checked with Arb.
"""

import argparse
from math import factorial
from pathlib import Path
from flint import arb, acb, ctx
from gaussian import DATA, check, euler, lattice, embed, parameters
from engine import HALF, certify, serialize, validate

T, P, J, LIMIT = 256, 360, 420, 1024
D, B = 54, 136


def budgets(lam):
    pi = arb.pi()
    alpha = pi / 2 - arb(1) / 4
    beta = pi / 2 - arb(1) / 256
    h = 2 * pi / P
    X = arb(15) / 2
    r = arb(18) / 100
    c = arb(29) / 10000
    check(lam * alpha.cos() > r and lam * beta.cos() > c, "strip")
    check(J * h < X and r * (J * h).exp() > 260 and LIMIT * r > 184, "cutoffs")
    # All five bounds below are for e^(t/4) times the absolute error.
    gain = (arb(T) / 4).exp()
    mass = 20 * (2 + pi) / c**3
    ap, am = beta - alpha, beta + alpha
    alias = mass * (
        (arb(T) / 256 - ap * P).exp() / (1 - (-ap * P).exp())
        + gain * (-am * (P - T)).exp() / (1 - (-am * P).exp())
    )
    d = 1 - (-r).exp()
    grid = gain * 2 * h * (1 + X) * (2 * X - 260).exp() / d**2 / (1 - (-257 * h).exp())
    trunc = (
        gain * (2 * J + 1) * h * (1 + X) * (2 * X - 184).exp() * ((LIMIT + 1) / d + 1 / d**2)
    )
    M = (h + arb(4) / 3) / r**2
    u = X * arb(126) / 1000
    line = gain * M * X * u.exp() * u**D / factorial(D)
    v = X * 3 / 2
    edge = gain * M * v.exp() * v ** (B + 1) / factorial(B + 1)
    check(u < 1 and M < 50, "Taylor inputs")
    for amount, power in [(alias, 27), (grid, 60), (trunc, 37), (line, 34), (edge, 37)]:
        check(amount < arb(10) ** (-power), ("budget", amount, power))
    check(alias + grid + trunc + line + edge < arb(10) ** -26, "total budget")
    return h, alpha


def samples(coeffs, lam, q, h, alpha):
    active = [(n, c) for n, c in enumerate(coeffs) if not c.is_zero()]
    xs, weights = [], []
    for j in range(J + 1):
        x = j * h
        z = acb(x, alpha)
        a = lam * z.exp()
        nmax = int((184 / a.real).ceil().unique_fmpz())
        check(nmax <= LIMIT and nmax * a.real >= 184, "theta cutoff")
        val = sum(c * (-n * a).exp() for n, c in active if n <= nmax)
        xs.append(x)
        weights.append(h * q * (z / 2).exp() * val / (1 if j else 2))
    return xs, weights


def side(N, direction, coeffs):
    lam, _, q = parameters(N)
    if direction < 0:
        coeffs = [z.conjugate() for z in coeffs]
        q = q.conjugate()
    h, alpha = budgets(lam)

    def phase(s):
        return (acb(0, alpha) * (s - HALF) + s * lam.log() - s.lgamma()).exp() / q

    xs, weights = samples(coeffs, lam, q, h, alpha)
    return certify(xs, weights, phase, direction, T, P, D, B, 2, arb(1) / 4)


def compute(N, verbose=True):
    coeffs = euler(N, LIMIT)
    check(coeffs == lattice(N, LIMIT), "Euler / lattice")
    co = embed(N, coeffs)
    lam, eps, _ = parameters(N)
    plus, u, cp, pos = side(N, 1, co)
    minus, v, cm, neg = side(N, -1, co)
    check(cp.overlaps(cm) and not cp.contains(0), "centre")
    rows = neg[::-1] + pos
    validate(rows, T)
    theta = acb(HALF, T).lgamma().imag - T * lam.log()
    count = (2 * theta + plus + minus) / arb.pi()
    check(abs(count - len(rows)) < arb(1) / 4, ("count", count, len(rows)))
    if verbose:
        print(N, "root number", eps.str(18), "Hardy(0)", cp.str(18))
        print("arg(+), arg(dual), pieces", plus.str(16), minus.str(16), u, v)
        print("negative, positive, total", len(neg), len(pos), count.str(15))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", type=int, choices=DATA)
    args = parser.parse_args()
    ctx.prec = 224
    if args.emit:
        print(serialize(compute(args.emit, False)), end="")
    else:
        for N in DATA:
            rows = compute(N)
            path = Path(__file__).with_name(f"zeros-{N}.txt")
            check(serialize(rows) == path.read_text(encoding="ascii"), path)
        print("Rotated Mellin checks passed.")
