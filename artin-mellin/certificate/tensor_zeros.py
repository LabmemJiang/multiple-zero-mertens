"""A conductor 23040000 symplectic Artin L-function. No input tables needed to generate."""

import argparse
from math import factorial
from pathlib import Path
from flint import arb, acb, ctx
from arithmetic2 import require
from tensor_field import N, LIMIT, coefficients
from engine import transforms, round_int, pack, positive_or_negative, validate, serialize
from signed_zeros import edge_angle, corner
from log_convolution import grouped

T, D, B = 32, 96, 216
HALF = arb(1) / 2


def sign_check(co, lam, verbose):
    # Here the true epsilon has not yet been used.
    def raw(y):
        def arg(n):
            return 2 * (n * lam * y).sqrt()

        limit = 500000
        require(arg(1) > arb(1) / 8 and arg(limit) > 90, "K0 argument")
        require((4 * 16 / arb(1).exp()) ** 4 * arb(2).zeta() ** 4 < 10**7, "K0 sum")
        tail = 8 * 10**7 * arb(-45).exp()
        theta = 2 * sum(co[n] * arg(n).bessel_k(0) for n in range(1, limit + 1) if co[n])
        return y.sqrt() * (theta + arb(0, tail))

    a, b = raw(arb(2)), raw(HALF)
    require(a > 1 and b < -1 and (a + b).contains(0), ("sign", a, b))
    if verbose:
        print("unphased real kernels", a.str(11), b.str(11), flush=True)


def grid(co, lam, rotate):
    # Independent choices of the angle, steps and truncation.
    P, J, L, R, K = (112, 300, -800, 464, 260) if rotate else (128, 344, -912, 520, 300)
    pi = arb.pi()
    delta = arb(2) if rotate else pi
    alpha, beta = pi - delta, pi - arb(1) / 4
    c = (alpha / 2).cos()
    eta = (beta - alpha) / 2
    h = 2 * pi / P
    tau = h / 4
    m = arb(1) / 10
    X = arb(18)
    M = 10**14
    require(3 < J * h < X and c / 4 > m and (beta / 2).cos() > m, "strip")
    require((3 / arb(1).exp()) ** 3 < 2 and arb(3).zeta() ** 4 < 3, "majorant")
    require(6 * (2 / m**3 + tau * (3 / (m * arb(1).exp())) ** 3) / (lam * m) ** 3 < M, "mass")
    require(c * (lam * (J * h).exp()).sqrt() > K, "outer cut")
    require(c * (R * tau).exp() > K and c * lam * (-L * tau).exp() > K, "inner cut")
    require(2 * c * (lam * (LIMIT + 1)).sqrt() > K, "n cut")
    gain = (delta * T).exp()
    amp = gain * (2 * J + 1) * h * (1 + X)
    p = beta - alpha
    q = beta + alpha
    alias = (
        2
        * M
        * (2 + 2 * beta)
        * (
            ((delta - p) * T - p * P).exp() / (1 - (-p * P).exp())
            + gain * (-q * (P - T)).exp() / (1 - (-q * P).exp())
        )
    )
    inner = 2 * amp * M / ((4 * P * eta).exp() - 1)
    outer = 2 * gain * h * M * arb(-K).exp() / (1 - (-h / 2).exp())
    cuts = amp * M * (-arb(3) * K / 4).exp()
    bins = (
        amp
        * (2 * X).exp()
        * tau
        * (R - L + 1)
        * sum(map(abs, co))
        * (arb(1) / 64) ** 54
        * 64
        / 63
    )
    u, v = X * 126 / 1000, X * 3 / 2
    line = gain * 10**10 * X * u.exp() * u**D / factorial(D)
    edge = gain * 10**10 * v.exp() * v ** (B + 1) / factorial(B + 1)
    errors = [alias, inner, outer, cuts, bins, line, edge]
    require(sum(errors) < arb(10) ** -28, ("errors", errors))

    angle = acb(0, alpha / 2).exp()
    values, ops = grouped(co, 1, lam, angle, tau, J, L, R)
    # Direct inner products after the finite convolutions for the coefficient sums.
    factors = [(k, (-angle * (k * tau).exp()).exp()) for k in range(L, R + 1)]
    xs = [j * h for j in range(J + 1)]
    weights = []
    for j, x in enumerate(xs):
        theta = tau * sum(a * values[4 * j - k] for k, a in factors)
        weights.append(acb(0, -1) * h * (acb(x, alpha) / 2).exp() * theta / (1 if j else 2))
    require(2 * sum(abs(w) for w in weights) < 10**10, "Taylor mass")
    polys, top = transforms(xs, weights, T, P, D, B)
    return polys, top, delta, ops, errors


def certify(co, lam, rotate, verbose):
    polys, top, delta, ops, errors = grid(co, lam, rotate)
    if verbose:
        print("rotated", rotate, "ops", ops, "errors", [e.str(4) for e in errors], flush=True)
    err = arb(0, arb(10) ** -28)
    alpha = arb.pi() - delta

    def logG(s):
        return 2 * s.lgamma() - s * lam.log()

    def multiplier(s):
        return (acb(0, alpha) * (s - HALF) - logG(s)).exp() * acb(0, 1)

    def value(u):
        r = err * (-delta * T).exp()
        return (top(acb(0, -u)) + acb(r, r)) * multiplier(acb(HALF + u, T))

    tail = corner(co[:160001], 4, T, value(arb(3) / 2))
    phi, pieces = edge_angle(value, 4)
    count = 2 * (logG(acb(HALF, T)).imag + phi) / arb.pi()
    nn = count.unique_fmpz()
    require(nn is not None and abs(count - int(nn)) < arb(1) / 8, ("count", count))

    def H(t, prime=False):
        j = round_int(4 * t)
        v = t - arb(j) / 4
        require(0 <= j <= 4 * T and abs(v) < arb(126) / 1000, "Taylor range")
        f = polys[j]
        return (f.derivative() if prime else f)(v) + err * (-delta * t).exp()

    require(H(arb(0)).contains(0), "forced root")
    slope = H(arb(0), True) / logG(acb(HALF)).exp().real
    if verbose:
        print("central slope", slope.str(28), "count", count.str(13), flush=True)
    require(H(arb(arb(1) / 256, arb(1) / 256), True) > 0, ("near centre", slope))

    rows = []

    def sign(k, j):
        return positive_or_negative(H(arb(k) / 2**j))

    prev = sign(1, 7)
    for i in range(2, T * 128 + 1):
        curr = sign(i, 7)
        if curr != prev:
            k = i - 1
            for j in range(8, 65):
                k = 2 * k
                if sign(k + 1, j) == prev:
                    k += 1
            require(sign(k, 64) == prev and sign(k + 1, 64) == curr, "root box")
            t = arb(arb(2 * k + 1) / 2**65, arb(1) / 2**65)
            deriv = multiplier(acb(HALF, t)) * acb(0, -H(t, True))
            rows.append(pack(k, deriv))
        prev = curr
    validate(rows, T)
    require(2 * len(rows) + 1 == int(nn), ("complete", nn, len(rows)))
    if verbose:
        print(
            "positive", len(rows), "edge", phi.str(13), pieces, "tail", tail.str(6), flush=True
        )
    return rows, slope


def run(verbose):
    co = coefficients()
    lam = 4 * arb.pi() ** 2 / arb(N).sqrt()
    with ctx.workprec(152):
        sign_check(co, lam, verbose)
    rows, first = certify(co, lam, True, verbose)
    other, second = certify(co, lam, False, verbose)
    require(rows == other and first.overlaps(second), "rotated vs unrotated")
    for derivative in (first, second):
        require(3039710032448451909 < derivative * 10**18 < 3039710032448451910, "central box")
    require(len(rows) == 99, "reported count")
    for k, a, b in rows:
        x, y = max(0, abs(a) - 1), max(0, abs(b) - 1)
        require(
            10000 * (x * x + y * y) > (274 * 2**34) ** 2
            and (abs(a) + 1) ** 2 + (abs(b) + 1) ** 2 < (42 * 2**34) ** 2,
            ("derivative", k),
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    ctx.prec = 352
    rows = run(not args.emit)
    if args.emit:
        print(serialize(rows), end="")
    else:
        path = Path(__file__).with_name(f"zeros-{N}.txt")
        require(serialize(rows) == path.read_text(encoding="ascii"), path)
        print("Symplectic degree-four checks passed.")
