"""Ball transforms, continuous argument and root isolation shared by the three kernels."""

from flint import arb, acb, arb_poly
from gaussian import check

BITS, SLOPE = 64, 34
HALF = arb(1) / 2


def transforms(xs, weights, T, P, D, B):
    J = len(xs) - 1
    size = 4 * P
    check(J < size and 4 * T < size, "DFT length")
    check(acb.dft([0, 1, 0, 0])[1].imag < 0, "DFT convention")
    cols = [[] for _ in range(4 * T + 1)]
    edge = []
    powers = weights
    ix = [acb(0, x) for x in xs]
    at_T = [(T * x).exp() for x in ix]
    for r in range(B + 1):
        if r <= D:
            vals = acb.dft(powers + [acb(0)] * (size - len(powers)))
            for k, col in enumerate(cols):
                col.append(2 * vals[-k].real)
        edge.append(2 * sum((u * v).real for u, v in zip(powers, at_T)))
        powers = [y * x / (r + 1) for y, x in zip(powers, ix)]
    return [arb_poly(col) for col in cols], arb_poly(edge)


def positive_or_negative(x):
    if x > 0:
        return 1
    if x < 0:
        return -1
    raise ArithmeticError(("indeterminate sign", x))


def arg_on_edge(value, degree):
    # Lift from the right-hand Euler branch. A segment inside a coordinate
    # half-plane has change strictly between -pi and pi.
    def walk(left, right, zl, zr, depth):
        mid = (left + right) / 2
        z = value(arb(mid, (right - left) / 2))
        if z.is_finite() and (not z.real.contains(0) or not z.imag.contains(0)):
            inc = (zl * zr.conjugate()).arg()
            check(abs(inc) < arb.pi(), "argument branch")
            return inc, 1
        check(depth > 0, ("edge", left, right, z))
        zm = value(mid)
        b, n = walk(mid, right, zm, zr, depth - 1)
        a, m = walk(left, mid, zl, zm, depth - 1)
        return a + b, m + n

    left, right = arb(0), arb(3) / 2
    zl, zr = value(left), value(right)
    check(zr.real > 0 and degree * arb(2).zeta().log() < arb.pi() / 2, "Euler branch")
    change, pieces = walk(left, right, zl, zr, 22)
    return zr.arg() + change, pieces


def round_int(x):
    return int((x.mid() + HALF).floor().unique_fmpz())


def pack(k, deriv):
    check(deriv.is_finite() and not deriv.contains(0), ("L prime", k, deriv))
    xy = [round_int(x * 2**SLOPE) for x in (deriv.real, deriv.imag)]
    check(
        all(abs(x * 2**SLOPE - y) < 1 for x, y in zip((deriv.real, deriv.imag), xy)),
        ("derivative box", k, deriv),
    )
    return k, xy[0], xy[1]


def certify(xs, weights, phase, direction, T, P, D, B, degree, gap):
    polys, top = transforms(xs, weights, T, P, D, B)
    error = arb(0, arb(10) ** -26)

    def val(u):
        err = error * (-gap * T).exp()
        return (top(acb(0, -u)) + acb(err, err)) * phase(acb(HALF + u, T))

    angle, pieces = arg_on_edge(val, degree)

    def H(t, derivative=False):
        j = round_int(4 * t)
        u = t - arb(j) / 4
        check(0 <= j <= 4 * T and abs(u) < arb(126) / 1000, "local Taylor")
        poly = polys[j]
        return (poly.derivative() if derivative else poly)(u) + error * (-gap * t).exp()

    c = H(arb(0))
    prev = positive_or_negative(c)
    base = 7
    cells = []
    for i in range(1, T * 2**base + 1):
        curr = positive_or_negative(H(arb(i) / 2**base))
        if curr != prev:
            k = i - 1
            for j in range(base + 1, BITS + 1):
                k *= 2
                if positive_or_negative(H(arb(k + 1) / 2**j)) == prev:
                    k += 1
            check(
                positive_or_negative(H(arb(k) / 2**BITS)) == prev
                and positive_or_negative(H(arb(k + 1) / 2**BITS)) == curr,
                "cell",
            )
            t = arb(arb(2 * k + 1) / 2 ** (BITS + 1), arb(1) / 2 ** (BITS + 1))
            der = phase(acb(HALF, t)) * acb(0, -H(t, True))
            cells.append(pack(k, der) if direction > 0 else pack(-k - 1, der.conjugate()))
        prev = curr
    return angle, pieces, c, cells


def validate(rows, T):
    check(
        rows
        and all(-T * 2**BITS < k < T * 2**BITS - 1 and (k > 0 or k < -1) for k, _, _ in rows),
        "height",
    )
    check(all(x[0] + 1 < y[0] for x, y in zip(rows, rows[1:])), "separation")
    check(all(max(abs(a), abs(b)) > 1 for _, a, b in rows), "derivative")


def serialize(rows):
    return "".join(f"{k} {a} {b}\n" for k, a, b in rows)
