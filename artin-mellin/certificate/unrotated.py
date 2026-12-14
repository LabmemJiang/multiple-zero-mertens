"""Verify the integer certificates without rotation, sampling, DFT or explicit log-gamma."""

from math import factorial
from pathlib import Path
from flint import acb, acb_poly, acb_series, arb, ctx
from gaussian import check, lattice

HEIGHT, NS, K, DEG = 256, 700, 2048, 54
DEN = 2**64
DER_DEN = 2**34
MAX_L = 8 * 270**3


def errors(lam):
    y = arb(620)
    lo = arb(76) / 100
    check(lam > lo and lam < 1 and NS * lam < y, "scale")
    check(2 * arb(2).zeta().log() < arb.pi() / 2, "Euler branch")
    check(arb(2).zeta() ** 2 / lam**3 < 8, "PL")
    check(y < K - 1 and 2 * 265**2 * (2 + 129 * arb.pi()).exp() < arb(422).exp(), "gamma")
    tail_n = 2 * (-lo * NS).exp() / (1 - (-lo).exp())
    tail_k = NS**2 * (-y).exp() * y ** (K + 1) / factorial(K - 2) / (1 - y / (K - 1))
    check(2 * arb(422).exp() * (tail_n + tail_k) < arb(10) ** -46, "moment error")


def both(e):
    r = arb(0, e)
    return acb(r, r)


def prepare(N):
    # No use of the Gauss sum, Euler product or field table in the main check.
    lam = arb.pi() / arb(N // 4).sqrt()
    errors(lam)
    w = acb(0, 2 * arb.pi() / (3 if N == 52 else 4)).exp()
    data = lattice(N, 1024)
    coeff = [(j, u + w * v) for j, (u, v) in enumerate(data) if u or v]
    x = (-lam).exp()
    tail = x**1025 * (1025 / (1 - x) + x / (1 - x) ** 2)
    f = sum(a * x**j for j, a in coeff) + both(tail)
    check(abs(f) > arb(1) / 10, "theta(1)")
    eps = f / f.conjugate()
    q = f.conjugate() / abs(f)
    moments = [acb(0)] * (K + 1)
    terms = []
    for j, a in coeff:
        if j <= NS:
            y = j * lam
            terms.append((a, y.log()))
            u = a * (-y).exp()
            for k in range(K + 1):
                moments[k] += u
                u *= y
    return lam, eps, q, terms, moments


def point(data, t):
    """L and L' at the exact midpoint, from the upper gamma integral."""
    lam, eps, q, terms, moments = data
    s = acb(arb(1) / 2, t)
    v, dv = acb(0), acb(0)
    for k in range(K, -1, -1):
        v = (moments[k] + v) / (s + k)
        dv = (dv - v) / (s + k)
    z, dz = acb(0), acb(0)
    for a, logy in terms:
        term = a * (-s * logy).exp()
        z += term
        dz -= logy * term
    gamma, psi = s.gamma(), s.digamma()
    b = gamma * z - v
    db = gamma * (psi * z + dz) - dv
    g = gamma * (-s * lam.log()).exp()
    value = (b + eps * b.conjugate()) / g
    deriv = (db - eps * db.conjugate()) / g - (psi - lam.log()) * value
    err = arb(10) ** -46
    return value + both(err), deriv + both(4 * err)


def cell(data, row):
    k, a, b = row
    t = arb(2 * k + 1) / (2 * DEN)
    h = arb(1) / (2 * DEN)
    val, der = point(data, t)
    err = MAX_L * h * h / (1 - h)
    vary = 2 * MAX_L * h / (1 - h) ** 2
    lam, _, q, *_ = data
    signs = []
    for u in (-h, h):
        s = acb(arb(1) / 2, t + u)
        z = q * s.gamma() * (-s * lam.log()).exp() * (val + acb(0, u) * der + both(err))
        check(z.imag.contains(0) and not z.real.contains(0), ("endpoint", k, z))
        signs.append(z.real > 0)
    check(signs[0] != signs[1], ("no change", k))
    d = (der + both(vary)) * DER_DEN
    check(
        abs(d.real - a) < 1 and abs(d.imag - b) < 1 and not d.contains(0), ("slope", k, d, a, b)
    )


def edge(data, sign):
    lam, eps, _, terms, moments = data

    def half(s):
        z = sum((-s * logy).exp() * a for a, logy in terms)
        v = acb_series([0])
        for k in range(K, -1, -1):
            v = (v + moments[k]) / (s + k)
        return s.gamma() * z - v

    ctx.cap = DEG + 1
    s = acb_series([acb(arb(5) / 4, sign * HEIGHT), 1])
    other = half(acb_series([acb(-arb(1) / 4, sign * HEIGHT), -1]))
    rev = acb_series([other[j].conjugate() for j in range(DEG + 1)])
    L = (half(s) + rev * eps) / (s.gamma() * (-s * lam.log()).exp())
    check(L.prec >= DEG + 1, "order")
    poly = acb_poly([L[j] for j in range(DEG + 1)])
    ratio = arb(3) / 8
    err = both((MAX_L * ratio ** (DEG + 1) + arb(10) ** -46) / (1 - ratio))
    for i in range(512):
        z = arb(arb(3 * (2 * i + 1 - 512)) / 2048, arb(3) / 2048)
        check((poly(z) + err).real > 0, ("horizontal edge", sign, i, poly(z)))
    return (poly(-arb(3) / 4) + err).arg()


def count(data):
    a, b = edge(data, 1), edge(data, -1)
    s = acb(arb(1) / 2, HEIGHT)
    z = s + 32
    # Binet error on Re z = 32.5. No log-gamma branch from a library.
    theta = ((z - arb(1) / 2) * z.log() - z).imag - sum((s + j).arg() for j in range(32))
    theta += arb(0, 1 / (12 * z.real)) - HEIGHT * data[0].log()
    return (2 * theta + a - b) / arb.pi()


def verify(N):
    lines = Path(__file__).with_name(f"zeros-{N}.txt").read_text(encoding="ascii")
    rows = [tuple(map(int, line.split())) for line in lines.splitlines()]
    data = prepare(N)
    total = count(data)
    check(abs(total - len(rows)) < arb(1) / 500, ("count", total, len(rows)))
    print(N, "independent phase", data[1].str(18), "count", total.str(12), flush=True)
    last, neg = -HEIGHT * DEN, 0
    for row in rows:
        k, a, b = row
        check(last < k and k + 1 < HEIGHT * DEN and (k > 0 or k < -1), ("interval", k))
        cell(data, row)
        last, neg = k + 1, neg + int(k < 0)
    check((neg, len(rows) - neg) == {52: (381, 382), 68: (393, 392)}[N], "signed counts")
    print(N, "cells and slopes checked", neg, len(rows) - neg, flush=True)


if __name__ == "__main__":
    ctx.prec = 832
    for N in (52, 68):
        verify(N)
