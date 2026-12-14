"""Re-evaluate the leading terms via finite Hurwitz zeta sums.
Run after the zero tables and central derivatives have been certified.
"""
from math import prod, factorial
from pathlib import Path
from flint import arb, acb, ctx

ctx.prec = 192
base = Path(__file__).resolve().parent


def need(ok):
    if not ok:
        raise ArithmeticError("comparison failed")


def zeta_bounds():
    rows = (base / "zeros-1.txt").read_text(encoding="ascii").splitlines()
    need(len(rows) == 111)
    for line in rows:
        _, a, b = map(int, line.split())
        lo = sum(max(0, abs(c)-1)**2 for c in (a, b))
        hi = sum((abs(c)+1)**2 for c in (a, b))
        need(10000*lo > (79*2**34)**2 and hi < (6*2**34)**2)


def symbol(D, n):
    v = 1
    while n % 2 == 0:
        if D % 2 == 0:
            return 0
        v *= 1 if D % 8 in (1, 7) else -1
        n //= 2
    a = D % n
    while a:
        if a % 2 == 0:
            a //= 2
            v *= 1 if n % 8 in (1, 7) else -1
        else:
            if a % 4 == n % 4 == 3:
                v = -v
            n, a = a, n % a
    return v if n == 1 else 0


def quadratic(D, s):
    q = abs(D)
    return acb(q)**(-s) * sum(c * s.zeta(acb(j) / q) for j in range(1, q)
                               if (c := symbol(D, j)))


def make_table(N, discriminants, slope, radius):
    rows = (base / f"zeros-{N}.txt").read_text(encoding="ascii").splitlines()
    for index, line in enumerate([None] + rows):
        if N == 42025 and index not in (0, 73, 651):
            continue
        if line:
            k, a, b = map(int, line.split())
            s = acb(arb(1)/2, arb(2*k+1, 1) / 2**65)
            der = acb(arb(a, 1), arb(b, 1)) / 2**34
        else:
            s = acb(arb(1)/2)
            der = acb(arb(slope, radius))
        vals = {d: quadratic(d, s) for d in discriminants}
        z = s.zeta()
        need(all(abs(x) > 0 for x in [z, der, *vals.values()]))
        yield s*z, der, vals


def leading(record, ds, r):
    z, der, values = record
    return 1 / (z * der**r * prod(values[d] for d in ds))


def octic():
    ds = [5, 41, 205]
    seq = make_table(42025, ds, "1.65218679617368964", "1.0001e-17")
    vals = [leading(rec, ds, 2) for rec in seq]
    c, b, a = vals[0].real, abs(vals[1]), abs(vals[2])
    need(-165847 < c*10**5 < -165846)
    need(146618 < a*10**5 < 146619 and 91631 < b*10**5 < 91632)
    t = arb(5)/8
    v = (a + 2*b*sum(t**(2*j+1) for j in range(6))) / sum(t**(2*j) for j in range(7))
    need(10**4 * (v+c) > 3791 and 10**4 * (v-c) > 36960)
    print("F", (v+c).str(11), (v-c).str(11))


def tensor():
    # Generate the quadratic fields directly from the square classes.
    chars = {}
    for mask in range(1, 16):
        m = prod(d for i, d in enumerate((2, 3, -1, 5)) if mask & (1 << i))
        chars[m if m % 4 == 1 else 4*m] = mask
    data = list(make_table(23040000, chars, "3.0397100324484519095", "5.001e-19"))
    need(len(data) == 100)
    for tag, j, m, lo, neg, cap in [
        ("++++", 26, 3, None, 268, -114),
        ("++-+", 26, 3, None, 52963, -30646),
        ("++--", 0, 31, 3861, 7131, None),
        ("+-+-", 90, 2, None, 13013, -3179),
        ("-++-", 90, 2, 6883, 33662, None),
        ("--+-", 34, 3, 1750, 3559, None),
    ]:
        x, y, i, z = (1 if t == "-" else 0 for t in tag)
        g = x + 2*y + 4*i + 8*(x ^ y ^ z)
        ds = [d for d, mask in chars.items() if (g & mask).bit_count() % 2 == 0]
        r = 2 if g else 4
        need(len(ds) == 4*r-1)
        u = [leading(row, ds, r)/factorial(r-1) for row in data]
        c = u[0].real
        w = [((a+1)*arb.pi()/(m+1)).sin() for a in range(m)]
        v = 2*sum(a*b for a, b in zip(w, w[1:]))*abs(u[1+j])/sum(a*a for a in w)
        need(10000*(v-c) > neg)
        if lo is not None:
            need(10000*(v+c) > lo)
        if cap is not None:
            need(10000*(c+2*sum(map(abs, u[1:]))) < cap)
        print(tag, (v+c).str(10), (v-c).str(10))


if __name__ == "__main__":
    zeta_bounds()
    octic()
    tensor()
    print("Hurwitz comparisons passed.")
