"""Three-dimensional S4 standard representation, conductor 283.

Both log-convolution orders are checked, using distinct arithmetic for the
Euler coefficients. Use --emit to print the canonical positive-height rows.
"""

from math import factorial, isqrt
from pathlib import Path
import argparse
from flint import arb, acb, ctx, nmod_poly
from gaussian import check
from engine import HALF, certify, serialize, validate

T, P, J, D, B = 96, 192, 320, 68, 160
LIMIT = 19000
WINDOWS = ((-832, 384), (-440, 768))


def residues(p):
    if p == 2:
        return [4]
    roots = sum((x * x * x * x - x - 1) % p == 0 for x in range(p))
    if p == 283:
        check(roots == 3, "ramified prime")
        return [1, 1, 1]
    if not roots:
        return [2, 2] if pow(-283, (p - 1) // 2, p) == 1 else [4]
    return {1: [1, 3], 2: [1, 1, 2], 4: [1] * 4}[roots]


def coefficients():
    a, b = [0] * (LIMIT + 1), [0] * (LIMIT + 1)
    a[1] = b[1] = 1
    for p in range(2, LIMIT + 1):
        if any(p % j == 0 for j in range(2, isqrt(p) + 1)):
            continue
        fac = nmod_poly([-1, -1, 0, 0, 1], p).factor()[1]
        deg = sorted(g.degree() for g, _ in fac)
        alt = residues(p)
        check(deg == alt and sum(g.degree() * k for g, k in fac) == 4, ("degrees", p))
        for d in deg:
            m = p**d
            for j in range(m, LIMIT + 1, m):
                a[j] += a[j // m]
        for j in range((LIMIT // p) * p, 0, -p):
            a[j] -= a[j // p]
        # Independent recurrence from den(X) * sum c_k X^k = 1-X.
        den = [1]
        for d in alt:
            den += [0] * d
            for j in range(len(den) - 1, d - 1, -1):
                den[j] -= den[j - d]
        local, power = [1], p
        while power <= LIMIT:
            k = len(local)
            c = -int(k == 1) - sum(u * local[k - j] for j, u in enumerate(den[1 : k + 1], 1))
            local.append(c)
            for j in range(1, LIMIT // power + 1):
                if j % p:
                    b[j * power] = b[j] * c
            power *= p
    check(a == b and a[283] == 2, "coefficient mismatch")
    return a


def budgets(lam):
    pi = arb.pi()
    gap = arb(3) / 4
    alpha = 3 * pi / 4 - gap
    beta = 3 * pi / 4 - arb(1) / 64
    h, tau = 2 * pi / P, 2 * pi / (4 * P)
    X, scale = arb(11), (gap * T).exp()
    c = (2 * alpha / 3).cos()
    check(alpha > pi / 2 and J * h < X and c > arb(47) / 100, "angles")
    check(lam * c > arb(31) / 100 and lam**2 * c > arb(20) / 100, "lambda")
    shift = arb(15) / 64
    check(
        (2 * beta / 3).cos() > arb(1) / 100 and 2 * alpha / 3 + 2 * shift <= 2 * beta / 3,
        "inner strip",
    )
    # A common absolute majorant M exp(-5x/2), including the inner sum.
    m = arb(1) / 100
    check((3 / arb(1).exp()) ** 3 < 2 and arb(3).zeta() ** 3 < 2, "Dirichlet")
    integral = pi.sqrt() / (4 * m * m.sqrt())
    peak = (3 / (2 * m * arb(1).exp())) ** (arb(3) / 2)
    M = arb(10) ** 11
    check(8 * (integral + tau * peak) / (lam * m) ** 3 < M, "mass")
    ap, am = beta - alpha, beta + alpha
    alias = (
        2
        * M
        * (2 + 2 * beta)
        * (
            ((gap - ap) * T - ap * P).exp() / (1 - (-ap * P).exp())
            + scale * (-am * (P - T)).exp() / (1 - (-am * P).exp())
        )
    )
    # Omitted x nodes. Half the real exponent suffices by AM-GM.
    q = 3 * c / 2 * (lam / 2) ** (arb(2) / 3)
    check(q * (2 * J * h / 3).exp() > 330, "x cutoff")
    grid = scale * 2 * h * M * (1 + X) * arb(-330).exp() / (1 - (-h / 2).exp())
    (l0, r0), (l1, r1) = WINDOWS
    check(
        all(
            bound > 240
            for bound in (
                (2 * r0 * tau).exp() * c,
                (-l0 * tau).exp() * lam * c,
                (r1 * tau).exp() * c,
                (-2 * l1 * tau).exp() * lam**2 * c,
                (-r0 * tau).exp() * lam * c * LIMIT,
                (-2 * r1 * tau).exp() * lam**2 * c * LIMIT**2,
            )
        ),
        "v/n cutoffs",
    )
    amp = scale * (2 * J + 1) * h * (1 + X) * M
    inner = amp * 2 / ((4 * P * shift).exp() - 1)
    trunc = amp * arb(-180).exp()
    u, v = X * arb(126) / 1000, X * 3 / 2
    line = scale * 10**12 * X * u.exp() * u**D / factorial(D)
    edge = scale * 10**12 * v.exp() * v ** (B + 1) / factorial(B + 1)
    for val, power in zip((alias, grid, inner, trunc, line, edge), (45, 85, 31, 31, 40, 39)):
        check(val < arb(10) ** -power, ("budget", val, power))
    check(alias + grid + inner + trunc + line + edge < arb(10) ** -26, "total")
    return h, tau, alpha, gap


def samples(co, reverse, lam, h, tau, alpha):
    left, right = WINDOWS[reverse]
    p, r = (2, 1) if reverse else (1, 2)
    angle = acb(0, 2 * alpha / 3).exp()
    values = {}
    # j*h - k*tau = (4*j-k)*tau. Reuse this complete inner series.
    for m in range(-right, 4 * J - left + 1):
        a = angle * (lam * (m * tau).exp()) ** p
        b = 240 / a.real
        nmax = int((b.sqrt() if reverse else b).ceil().unique_fmpz())
        check(nmax <= LIMIT and nmax**p * a.real >= 240, "n cutoff")
        values[m] = sum(co[n] * (-a * (n**p)).exp() for n in range(1, nmax + 1) if co[n])
    other = [(k, (-angle * (r * k * tau).exp()).exp()) for k in range(left, right + 1)]
    xs, weights = [], []
    for j in range(J + 1):
        x = j * h
        v = 2 * tau * sum(w * values[4 * j - k] for k, w in other)
        xs.append(x)
        weights.append(h * (acb(x, alpha) / 2).exp() * v / (1 if j else 2))
    check(2 * sum(abs(w) for w in weights) < 10**12, "finite norm")
    return xs, weights


def right_edge(co):
    """Direct Dirichlet polynomial on Re s = 2. No gamma factors here."""
    d2, d3 = [0] * (LIMIT + 1), [0] * (LIMIT + 1)
    for j in range(1, LIMIT + 1):
        for n in range(j, LIMIT + 1, j):
            d2[n] += 1
    for j in range(1, LIMIT + 1):
        for n in range(j, LIMIT + 1, j):
            d3[n] += d2[j]
    tail = arb(2).zeta() ** 3 - sum(arb(d3[n]) / n**2 for n in range(1, LIMIT + 1))
    check(0 < tail < arb(1) / 200, ("Dirichlet tail", tail))
    values = [acb(0)] * (T + 1)
    for n, a in enumerate(co):
        if a:
            z, step = acb(a) / n**2, acb(0, -arb(n).log()).exp()
            for t in range(T + 1):
                values[t] += z
                z *= step
    return values, tail


def compute(co, direct, reverse, verbose):
    lam = 2 * arb.pi() * arb.pi().sqrt() / arb(283).sqrt()
    h, tau, alpha, gap = budgets(lam)

    def phase(s):
        return (
            acb(0, alpha) * (s - HALF) + s * lam.log() - s.lgamma() - (s / 2).lgamma()
        ).exp()

    xs, weights = samples(co, reverse, lam, h, tau, alpha)
    values, tail = direct
    for t, reference in enumerate(values):
        s = acb(2, t)
        z = acb(0)
        for x, w in zip(xs, weights):
            e = ((s - HALF) * x).exp()
            z += w * e + w.conjugate() / e
        err = arb(0, arb(10) ** -26) * (-gap * t).exp()
        check(abs((z + acb(err, err)) * phase(s) - reference) < tail, ("Euler", t))
    angle, pieces, centre, rows = certify(xs, weights, phase, 1, T, P, D, B, 3, gap)
    validate(rows, T)
    s = acb(HALF, T)
    theta = (s.lgamma() + (s / 2).lgamma()).imag - T * lam.log()
    half_count = (theta + angle) / arb.pi()
    check(abs(2 * half_count - 2 * len(rows)) < arb(1) / 4, ("count", half_count, len(rows)))
    if verbose:
        print("right-edge comparisons", len(values), "tail", tail.str(10))
        print(283, "reversed" if reverse else "forward", "Hardy(0)", centre.str(18))
        print("arg, pieces, positive", angle.str(16), pieces, half_count.str(15))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    ctx.prec = 240
    co = coefficients()
    direct = right_edge(co)
    rows = compute(co, direct, False, not args.emit)
    check(compute(co, direct, True, not args.emit) == rows, "reversed kernel")
    if args.emit:
        print(serialize(rows), end="")
    else:
        path = Path(__file__).with_name("zeros-283.txt")
        check(serialize(rows) == path.read_text(encoding="ascii"), path)
        print("S4 checks passed.")
