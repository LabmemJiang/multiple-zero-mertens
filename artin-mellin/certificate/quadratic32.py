"""Auxiliary quadratic zeros for the order-32 field, to height 32."""

import argparse
from pathlib import Path
from math import factorial, gcd
from flint import arb, acb, ctx, dirichlet_char
from arithmetic2 import require
from engine import transforms, round_int, positive_or_negative, pack, validate
from signed_zeros import edge_angle
from real_sections import HALF, character, quadratic_weights

T, D, B = 32, 80, 180
DISCS = tuple(
    s if s % 4 == 1 else 4 * s for t in (1, 2, 3, 5, 6, 10, 15, 30) for s in (t, -t) if s != 1
)


def special(q):
    n = abs(q)
    chi = character(q)
    for j in range(1, n):
        if gcd(j, n) != 1:
            continue
        c = dirichlet_char(n, j)
        if c.is_primitive() and c.order() == 2 and c.parity() == int(q < 0):
            require(all(c(t) == v for t, v in enumerate(chi)), "character")
            return c
    raise ArithmeticError(q)


def zeros(q):
    w, h, P, beta, lam, odd = quadratic_weights(q)
    J = len(w) - 1
    X = arb(12)
    M = 10**18
    require(3 < J * h < X and 2 * sum(map(abs, w)) < 10**10, "mass")
    alias = 4 * M * (2 + 2 * beta) * (-beta * (P - T)).exp() / (1 - (-beta * P).exp())
    outer = 2 * h * M * arb(-260).exp() / (1 - (-h / 2).exp())
    cuts = (2 * J + 1) * h * (1 + X) * M * arb(-195).exp()
    u, v = X * 126 / 1000, X * 3 / 2
    line = 10**10 * X * u.exp() * u**D / factorial(D)
    edge = 10**10 * v.exp() * v ** (B + 1) / factorial(B + 1)
    eps = arb(10) ** -39
    require(
        alias + outer + cuts + line + edge < eps,
        ("analytic error", q, alias, outer, cuts, line, edge),
    )
    e = arb(0, eps)
    polys, top = transforms([j * h for j in range(J + 1)], [acb(z) for z in w], T, P, D, B)

    def logG(s):
        return ((s + odd) / 2).lgamma() - s * lam.log() / 2

    def value(u):
        return (top(acb(0, -u)) + acb(e, e)) / logG(acb(HALF + u, T)).exp()

    arg, _ = edge_angle(value, 1)
    count = 2 * (logG(acb(HALF, T)).imag + arg) / arb.pi()

    def H(t, prime=False):
        j = round_int(4 * t)
        z = t - arb(j) / 4
        require(0 <= j <= 4 * T and abs(z) < arb(126) / 1000, "Taylor domain")
        f = polys[j]
        return (f.derivative() if prime else f)(z) + e

    def sign(k, j):
        return positive_or_negative(H(arb(k) / 2**j))

    c = special(q)
    require(
        (H(arb(0)) / logG(acb(HALF)).exp().real).overlaps(acb(HALF).dirichlet_l(c).real),
        "centre",
    )
    rows = []
    prev = sign(0, 6)
    for i in range(1, 64 * T + 1):
        curr = sign(i, 6)
        if curr != prev:
            k = i - 1
            for j in range(7, 65):
                k *= 2
                if sign(k + 1, j) == prev:
                    k += 1
            require(sign(k, 64) == prev and sign(k + 1, 64) == curr, "cell")
            t = arb(arb(2 * k + 1) / 2**65, arb(1) / 2**65)
            slope = acb(0, -H(t, True)) / logG(acb(HALF, t)).exp()
            rows.append(pack(k, slope))
        prev = curr
    validate(rows, T)
    require(abs(count - 2 * len(rows)) < arb(1) / 8, ("total", q, count, len(rows)))
    return rows


def run(verbose):
    rows = {q: zeros(q) for q in DISCS}
    if verbose:
        print("positive counts", [(q, len(v)) for q, v in rows.items()], flush=True)
    return "".join(f"{q} {k} {a} {b}\n" for q in DISCS for k, a, b in rows[q])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    ctx.prec = 256
    data = run(not args.emit)
    if args.emit:
        print(data, end="")
    else:
        src = Path(__file__).with_name("quadratic-32.txt")
        require(data == src.read_text(encoding="ascii"), src)
        print("All quadratic checks passed.")
