"""Round two: Q8, the three real characters of its abelian quotient, and F20.
Uses the first round's ball DFT and output format. No external tables.
"""

import argparse
from math import factorial
from pathlib import Path
from flint import arb, acb, ctx
from arithmetic2 import require, quaternion, quintic, quadratic, primes
from engine import transforms, round_int, pack, positive_or_negative, validate, serialize

HALF = arb(1) / 2
M = 10**16
D, B = 78, 184
CONFIG = {
    # degree, T, P, J, inner left/right, max coefficient
    42025: (2, 256, 480, 900, -2352, 1072, 35000),
    50000: (4, 64, 144, 360, -744, 584, 420000),
    **{q: (1, 256, 480, 480, 0, 0, 200) for q in (5, 41, 205)},
}


def scales(N):
    d, T, P, J, left, right, limit = CONFIG[N]
    degree4 = d == 4
    lam = (
        4 * arb.pi() ** 2 / arb(N).sqrt()
        if degree4
        else arb.pi() / (arb(N).sqrt() if d == 2 else N)
    )
    gap = arb(1) if degree4 else arb(1) / 4
    safety = arb(1) / (32 if degree4 else 64)
    h = 2 * arb.pi() / P
    A = d * arb.pi() / 4
    return lam, A - gap, A - safety, gap, h


def budget(N):
    d, T, P, J, left, right, limit = CONFIG[N]
    lam, alpha, beta, gap, h = scales(N)
    tau = h / 4
    X = arb(16)
    m = arb(1) / 100
    ap, am = beta - alpha, beta + alpha
    require(0 < alpha < beta and 10 < M and J * h < X and gap * T == 64, "parameters")
    scale = (gap * T).exp()
    alias = (
        2
        * M
        * (2 + 2 * beta)
        * (
            ((gap - ap) * T - ap * P).exp() / (1 - (-ap * P).exp())
            + scale * (-am * (P - T)).exp() / (1 - (-am * P).exp())
        )
    )
    amp = scale * (2 * J + 1) * h * (1 + X) * M
    if d == 1:
        require((2 * beta).cos() > m and (2 * alpha).cos() > 4 * m, "theta strip")
        require(4 * arb(3).zeta() / (m * lam) ** (arb(3) / 2) < M, "theta bound")
        require(
            lam * (2 * alpha).cos() * limit**2 > 260
            and lam * (2 * alpha).cos() * (2 * J * h).exp() > 520,
            "theta tails",
        )
        inner = arb(0)
    else:
        l = 4 // d
        b = arb(3) / l
        c = (l * alpha / 2).cos()
        eta = ap / 2
        require((l * beta / 2).cos() > m and c > 4 * m, "double strip")
        require((b / arb(1).exp()) ** b < 2 and arb(3).zeta() ** d < 3, "majorant")
        integral = b.gamma() / (l * m**b)
        peak = (b / (m * arb(1).exp())) ** b
        require(6 * l * l * (integral + tau * peak) / (lam**3 * m**b) < M, "mass")
        require(c * (lam * (J * h).exp()) ** (arb(l) / 2) > 260, "outer truncation")
        require(
            c * (l * right * tau).exp() > 260 and c * (lam * (-left * tau).exp()) ** l > 260,
            "inner truncation",
        )
        inner = 2 * amp / ((4 * P * eta).exp() - 1)
    grid = 2 * scale * h * M * arb(-260).exp() / (1 - (-h / 2).exp())
    cuts = amp * arb(-195).exp()
    u, v = X * 126 / 1000, X * 3 / 2
    line = scale * 10**10 * X * u.exp() * u**D / factorial(D)
    edge = scale * 10**10 * v.exp() * v ** (B + 1) / factorial(B + 1)
    for val, k in zip((alias, inner, grid, cuts, line, edge), (29, 44, 60, 35, 48, 36)):
        require(val < arb(10) ** -k, ("budget", N, val, k))
    require(
        alias + inner + grid + cuts + line + edge + arb(10) ** -32 < arb(10) ** -28,
        "total error",
    )


def central_box(derivative):
    return 165218679617368963 < derivative * 10**17 < 165218679617368965


def bessel_real_check(co, lam, verbose):
    """Determine the sign without using it. Recheck the central derivative."""
    v = arb(15) / 1000
    r0 = 2 * lam
    den = 1 - (-v).exp()
    tail = 44 * arb(-124).exp() * (9001 / den + 1 / den**2)
    require(lam > v and (arb.pi() / (2 * v)).sqrt() < 11, "K0 bound")

    def theta(y):
        r = r0 * y
        cutoff = int((124 / r).ceil().unique_fmpz())
        require(r > v and cutoff <= 9000 and r * cutoff >= 124, "real series cutoff")
        z = 4 * sum(co[n] * (r * n).bessel_k(0) for n in range(1, cutoff + 1) if co[n])
        return y.sqrt() * (z + arb(0, tail))

    a, b = theta(arb(2)), theta(HALF)
    require(a > 4 and b < -4 and (a + b).contains(0), ("sign", a, b))
    require(r0 * arb(10).exp() > 600, "real grid")
    err = 8 * M / ((32 * arb.pi()).exp() - 1) + 2 * M * arb(-300).exp() / 16 / (
        1 - (-HALF / 16).exp()
    )
    require(err < arb(10) ** -24, ("central error", err))
    val = arb(0)
    for j in range(1, 161):
        x = arb(j) / 16
        val += x * theta(x.exp()) / 8
    derivative = (val + arb(0, err)) / (lam ** (-HALF) * arb("0.25").gamma() ** 2)
    require(central_box(derivative), ("real central derivative", derivative))
    if verbose:
        print("Q8 sign test", a.str(15), b.str(15), "L'(1/2)", derivative.str(24), flush=True)
    return derivative


def build(N, co, mode=0):
    d, T, P, J, left, right, limit = CONFIG[N]
    lam, alpha, beta, gap, h = scales(N)
    xs = [j * h for j in range(J + 1)]
    weights = []
    if d == 1:
        for j, x in enumerate(xs):
            z = acb(x, alpha)
            r = lam * (2 * z).exp()
            last = int((260 / r.real).sqrt().ceil().unique_fmpz())
            require(last <= limit and last**2 * r.real >= 260, "quadratic cutoff")
            theta = 2 * sum(co[n] * (-n * n * r).exp() for n in range(1, last + 1) if co[n])
            weights.append(h * (z / 2).exp() * theta / (1 if j else 2))
        return xs, weights, (0, 0, 0)
    l = 4 // d
    phase = acb(0, -1) if d == 2 else acb(1)
    angle = acb(0, l * alpha / 2).exp()
    tau = h / 4
    offset = int(mode == 1)
    shift = arb(offset) / 2
    require(mode in (0, 1, 2), "quadrature mode")
    # The extra left index puts both omitted tails outside the same bounds.
    low = left - offset
    if mode == 2:
        from log_convolution import grouped

        values, ops = grouped(co, l, lam, angle, tau, J, left, right)
    else:
        active = [(n, n**l, a) for n, a in enumerate(co) if a]
        values = {}
        terms, largest = 0, 0
        for u in range(-right, 4 * J - low + 1):
            x = (u - shift) * tau
            r = angle * (lam * x.exp()) ** l
            # For fixed x=j*h-v, we have v >= -x.
            floor = angle.real * (-l * x).exp()
            if floor >= 260:
                values[u] = acb(0)
                continue
            bound = (260 - floor) / r.real
            last = int((bound if l == 1 else bound.sqrt()).ceil().unique_fmpz())
            require(last <= limit and last**l * r.real + floor >= 260, "combined cutoff")
            largest = max(largest, last)
            z = acb(0)
            for n, nl, a in active:
                if n > last:
                    break
                z += a * (-r * nl).exp()
                terms += 1
            values[u] = z
        ops = (len(values), largest, terms)
    factors = [
        (k, (-angle * (l * (k + shift) * tau).exp()).exp()) for k in range(low, right + 1)
    ]
    if mode:
        size = 1 << (len(factors) + len(values) - 2).bit_length()

        def padded(seq):
            return acb.dft(seq + [acb(0)] * (size - len(seq)))

        a = padded([w for k, w in factors])
        b = padded([values[u] for u in range(-right, 4 * J - low + 1)])
        convolution = acb.dft([x * y for x, y in zip(a, b)], inverse=True)
    for j, x in enumerate(xs):
        if mode:
            raw = convolution[4 * j + right - low]
        else:
            raw = sum(w * values[4 * j - k] for k, w in factors)
        theta = l * l * tau * raw
        weights.append(phase * h * (acb(x, alpha) / 2).exp() * theta / (1 if j else 2))
    return xs, weights, ops


def edge_angle(value, degree):
    # The Euler logarithm at 2 stays on the principal branch even in degree four.
    pi = arb.pi()
    require(degree * arb(2).zeta().log() < pi, "Euler branch")

    def walk(a, b, left, right, depth):
        mid = (a + b) / 2
        z = value(arb(mid, (b - a) / 2))
        if z.is_finite() and (not z.real.contains(0) or not z.imag.contains(0)):
            delta = (left * right.conjugate()).arg()
            require(abs(delta) < pi, "argument increment")
            return delta, 1
        require(depth > 0, ("horizontal", a, b, z))
        central = value(mid)
        x, n = walk(a, mid, left, central, depth - 1)
        y, m = walk(mid, b, central, right, depth - 1)
        return x + y, n + m

    a, b = arb(0), arb(3) / 2
    left, right = value(a), value(b)
    require(abs(right.arg()) < pi, "Euler endpoint")
    delta, n = walk(a, b, left, right, 22)
    return right.arg() + delta, n


def corner(co, d, T, actual):
    # Direct series at 2+iT. Bound the tail by the d-fold divisor majorant.
    R = len(co) - 1
    divisors = [0, 1] + [0] * (R - 1)
    for p in primes(R):
        for _ in range(d):
            for j in range(p, R + 1, p):
                divisors[j] += divisors[j // p]
    lower = 0
    direct = acb(0)
    for n, a in enumerate(co[1:], 1):
        lower += (divisors[n] << 72) // (n * n)
        require(abs(a) <= divisors[n], "coefficient majorant")
        if a:
            direct += a * acb(0, -T * arb(n).log()).exp() / (n * n)
    tail = arb(2).zeta() ** d - arb(lower) / 2**72
    require(abs(actual - direct) < tail < arb(1) / 100, ("corner", actual, direct, tail))
    return tail


def certify(N, co, central=None, mode=0, verbose=True):
    budget(N)
    d, T, P, J, left, right, limit = CONFIG[N]
    lam, alpha, beta, gap, h = scales(N)
    xs, weights, ops = build(N, co, mode)
    require(2 * sum(abs(w) for w in weights) < 10**10, "Taylor mass")
    polys, top = transforms(xs, weights, T, P, D, B)
    error = arb(0, arb(10) ** -28)
    phase = acb(0, -1) if d == 2 else acb(1)

    def logG(s):
        if d == 1:
            return (s / 2).lgamma() - s * lam.log() / 2
        return 2 * (s / (4 // d)).lgamma() - s * lam.log()

    def multiplier(s):
        return (acb(0, alpha) * (s - HALF) - logG(s)).exp() / phase

    def value(u):
        err = error * (-gap * T).exp()
        return (top(acb(0, -u)) + acb(err, err)) * multiplier(acb(HALF + u, T))

    if not mode:
        tail = corner(co, d, T, value(arb(3) / 2))
        if verbose:
            print("direct series check", N, "tail bound", tail.str(7), flush=True)
    angle, pieces = edge_angle(value, d)
    theta = logG(acb(HALF, T)).imag
    count = 2 * (theta + angle) / arb.pi()
    nn = count.unique_fmpz()
    require(nn is not None and abs(count - int(nn)) < arb(1) / 8, ("count", count))

    def H(t, prime=False):
        j = round_int(4 * t)
        v = t - arb(j) / 4
        require(0 <= j <= 4 * T and abs(v) < arb(126) / 1000, "Taylor radius")
        poly = polys[j]
        return (poly.derivative() if prime else poly)(v) + error * (-gap * t).exp()

    centre = H(arb(0))
    order = int(d == 2)
    if order:
        require(centre.contains(0) and central is not None, "forced zero")
        deriv = H(arb(0), True) / logG(acb(HALF)).exp().real
        require(central_box(deriv) and deriv.overlaps(central), "central agreement")
        require(H(arb(arb(1) / 256, arb(1) / 256), True) > 0, "first interval")
    else:
        positive_or_negative(centre)
    base = 7
    prev = positive_or_negative(H(arb(order) / 2**base))
    rows = []
    for i in range(order + 1, T * 2**base + 1):
        curr = positive_or_negative(H(arb(i) / 2**base))
        if curr != prev:
            k = i - 1
            for j in range(base + 1, 65):
                k *= 2
                if positive_or_negative(H(arb(k + 1) / 2**j)) == prev:
                    k += 1
            require(
                positive_or_negative(H(arb(k) / 2**64)) == prev
                and positive_or_negative(H(arb(k + 1) / 2**64)) == curr,
                "bracket",
            )
            t = arb(arb(2 * k + 1) / 2**65, arb(1) / 2**65)
            deriv = multiplier(acb(HALF, t)) * acb(0, -H(t, True))
            rows.append(pack(k, deriv))
        prev = curr
    validate(rows, T)
    require(2 * len(rows) + order == int(nn), ("missing roots", N, len(rows), count))
    if verbose:
        print(
            N,
            "mode",
            mode,
            "ops",
            ops,
            "angle",
            angle.str(14),
            "pieces",
            pieces,
            "Order, positive, total",
            order,
            len(rows),
            nn,
            flush=True,
        )
    return rows


def compute(N, verbose=True):
    d, T, P, J, left, right, limit = CONFIG[N]
    co = {1: lambda k: quadratic(N, k), 2: quaternion, 4: quintic}[d](limit)
    centre = None
    if d == 2:
        with ctx.workprec(448):
            centre = bessel_real_check(co, scales(N)[0], verbose)
    rows = certify(N, co, centre, 0, verbose)
    if d != 1:
        require(certify(N, co, centre, 1, verbose) == rows, "shifted mesh")
        require(certify(N, co, centre, 2, verbose) == rows, "log bins")
    return rows


def joint(data):
    import polar

    data[1] = polar.compute(False)
    polar.independent(data[1])
    zeta_table = Path(__file__).with_name("zeros-1.txt")
    require(serialize(data[1]) == zeta_table.read_text(encoding="ascii"), zeta_table)
    expected = {1: 111, 5: 176, 41: 261, 205: 327, 42025: 653, 50000: 164}
    require({n: len(rows) for n, rows in data.items()} == expected, "positive counts")
    bounds = {42025: (229, 42), 50000: (351, 33), 5: (98, 11), 41: (99, 20), 205: (113, 28)}
    for N, (lo, hi) in bounds.items():
        for k, a, b in data[N]:
            x, y = max(abs(a) - 1, 0), max(abs(b) - 1, 0)
            require(
                10000 * (x * x + y * y) > (lo * 2**34) ** 2
                and (abs(a) + 1) ** 2 + (abs(b) + 1) ** 2 < (hi * 2**34) ** 2,
                ("derivative", N, k),
            )
    for height, labels, n, low, total in (
        (256, (1, 5, 41, 205, 42025), 1528, 9660520, 4364),
        (64, (1, 50000), 178, 4528167420, 356),
    ):
        cap = 2**64 * height
        all_rows = [(k, N) for N in labels for k, _, _ in data[N]]
        require(all(k > 0 and (k + 1 < cap or k > cap) for k, _ in all_rows), "height cut")
        part = sorted((k, N) for k, N in all_rows if k < cap)
        gap, pair = min((v - u, (n1, n2)) for (u, n1), (v, n2) in zip(part, part[1:]))
        require(set(pair) == ({41, 42025} if height == 256 else {1, 50000}), "gap pair")
        require(
            len(part) == n
            and low * 2**64 < (gap - 1) * 10**12
            and (gap + 1) * 10**12 < (low + 1) * 2**64,
            ("separation", labels, gap),
        )
        multiple = sum(1 + (N == 42025) for k, N in part) + (42025 in labels)
        require(2 * multiple == total, "weighted count")
        print(
            "zeta product T, distinct positive, total multiplicity, gap floor x10^12, pair",
            height,
            n,
            total,
            low,
            pair,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", type=int, choices=CONFIG)
    args = parser.parse_args()
    ctx.prec = 288
    if args.emit:
        print(serialize(compute(args.emit, False)), end="")
    else:
        data = {}
        for N in CONFIG:
            rows = data[N] = compute(N)
            path = Path(__file__).with_name(f"zeros-{N}.txt")
            require(serialize(rows) == path.read_text(encoding="ascii"), path)
        joint(data)
        print("Second round zero checks passed.")
