"""Degree 24: cyclic cubic base change of the Serre quaternion example.
Uses the conductor-42025 certificate and the double-pole intervals in quaternion_sum.py.
"""

from pathlib import Path
from math import prod, gcd
from flint import arb, acb, fmpz, ctx, dirichlet_char
from arithmetic2 import require, quaternion
from log_convolution import grouped

HALF = arb(1) / 2
RAD = arb(1) / 2**65
M = 10**18
CASES = (31, 67, 103)


def cubic(q):
    require(fmpz(q).is_prime() and q % 3 == 1 and gcd(205, q) == 1, "prime")
    g = next(t for t in range(2, q) if len({pow(t, j, q) for j in range(q - 1)}) == q - 1)
    table = [(0, 0)] * q
    for i in range(q - 1):
        table[pow(g, i, q)] = ((2, 0), (-1, 1), (-1, -1))[i % 3]
    require(table[1] == table[-1] == (2, 0), "even")
    return table


def theta(q, d, chars):
    P, J = 256, 480
    h = 2 * arb.pi() / P
    beta = arb(65) / 100
    m = arb(1) / 5
    lam = arb.pi() / (q * d)
    require((2 * beta).cos() > m and lam * (2 * J * h).exp() > 520, "strip")
    require(4 * arb(3).zeta() / (lam * m) ** (arb(3) / 2) < M, "theta majorant")
    root = arb(3).sqrt()
    seq = [acb(0)]
    last = int((260 / lam).sqrt().ceil().unique_fmpz())
    for n in range(1, last + 1):
        a, b = chars[n % q]
        r = int(fmpz(n).jacobi(d)) if d > 1 else 1
        seq.append(acb(a, b * root) * r / 2)
    grid = []
    for j in range(J + 1):
        x = j * h
        u = lam * (2 * x).exp()
        cut = int((260 / u).sqrt().ceil().unique_fmpz())
        require(cut <= last and cut**2 * u >= 260, "theta cut")
        z = sum(seq[n] * (-u * n * n).exp() for n in range(1, cut + 1))
        grid.append(2 * (x / 2).exp() * z)
    return grid, h, P, beta, arb(0), lam, 1


def cutoff(q):
    return int((130 * 205 * q / arb.pi()).ceil().unique_fmpz())


def tensor(q, co, chars):
    lam = arb.pi() / (205 * q)
    P, J, L, R = 144, 360, -1088, 288
    h = 2 * arb.pi() / P
    tau = h / 4
    beta = arb(5) / 4
    m = arb(1) / 5
    cut = cutoff(q)
    require(len(co) > cut and 2 * lam * (cut + 1) > 260, "n cut")
    require(beta.cos() > m and lam * (J * h).exp() > 260, "double strip")
    require((2 * R * tau).exp() > 260 and (lam * (-L * tau).exp()) ** 2 > 260, "window")
    b = arb(3) / 2
    peak = (b / (m * arb(1).exp())) ** b
    mass = 24 * (b.gamma() / (2 * m**b) + tau * peak) / (lam**3 * m**b)
    require(
        mass < M and arb(3).zeta() ** 2 < 3 and (b / arb(1).exp()) ** b < 2, "integral majorant"
    )
    data = []
    total = arb(0)
    for u in range(2):
        coeff = [co[n] * chars[n % q][u] for n in range(cut + 1)]
        vals, _ = grouped(coeff, 2, lam, acb(1), tau, J, L, R)
        data.append({j: v.real for j, v in vals.items()})
        total += sum(map(abs, coeff))
    root = arb(3).sqrt()
    factors = [(k, (-(2 * k * tau).exp()).exp()) for k in range(L, R + 1)]
    grid = []
    for j in range(J + 1):
        a, b = (sum(v * A[4 * j - k] for k, v in factors) for A in data)
        grid.append(2 * tau * (j * h / 2).exp() * acb(a, root * b))
    inner = 2 * M / ((4 * P * beta / 2).exp() - 1)
    group = 4 * tau * (R - L + 1) * total * (arb(1) / 64) ** 54 * 64 / 63
    other = inner + group * arb(8).exp()
    return grid, h, P, beta, other, lam, 2


def shifted(q, co, chars):
    """Use direct coefficient sums and shift the inner mesh by 1/2 step."""
    lam = arb.pi() / (205 * q)
    P, J, L, R = 134, 332, -512, 136
    h = 2 * arb.pi() / P
    tau = h / 2
    beta = arb(4) / 3
    m = arb(1) / 5
    limit = cutoff(q)
    require(beta.cos() > m and lam * (J * h).exp() > 260, "shifted strip")
    require((2 * R * tau).exp() > 260 and (lam * (-L * tau).exp()) ** 2 > 260, "shifted window")
    b = arb(3) / 2
    require(
        24 * (b.gamma() / (2 * m**b) + tau * (b / (m * arb(1).exp())) ** b) / (lam**3 * m**b)
        < M,
        "shifted majorant",
    )
    active = [
        (n, n * n, co[n] * chars[n % q][0], co[n] * chars[n % q][1])
        for n in range(1, limit + 1)
        if co[n] and n % q
    ]
    root = arb(3).sqrt()
    data = {}
    for u in range(-R, 2 * J - L + 2):
        x = (u - HALF) * tau
        a = (lam * x.exp()) ** 2
        floor = (-2 * x).exp()
        if floor >= 260:
            data[u] = acb(0)
            continue
        last = int(((260 - floor) / a).sqrt().ceil().unique_fmpz())
        require(last <= limit and a * last**2 + floor >= 260, "shifted cut")
        re, im = arb(0), arb(0)
        for n, ns, c, d in active:
            if n > last:
                break
            v = (-a * ns).exp()
            re += v * c
            im += v * d
        data[u] = acb(re, im * root)
    factors = [(k, (-(2 * (k + HALF) * tau).exp()).exp()) for k in range(L - 1, R + 1)]
    grid = [
        2 * tau * (j * h / 2).exp() * sum(v * data[2 * j - k] for k, v in factors)
        for j in range(J + 1)
    ]
    inner = 2 * M / ((2 * P * beta / 2).exp() - 1)
    return grid, h, P, beta, inner, lam, 2


def independent(q, d, k):
    # Either order-three character modulo q gives the same paired quantities.
    g = next(t for t in range(2, q) if pow(t, (q - 1) // 3, q) != 1)
    j = next(
        i for i in range(1, q * d) if i % q == pow(g, (q - 1) // 3, q) and (i + 1) % d == 0
    )
    c = dirichlet_char(q * d, j)
    require(
        c.is_primitive() and c.parity() == 0 and c.order() == (3 if d == 1 else 6), "Conrey"
    )
    v = arb(arb(2 * k + 1) / 2**65, RAD)
    return abs(acb(HALF).dirichlet_l(c)) ** 2, abs(
        acb(HALF, v).dirichlet_l(c) * acb(HALF, -v).dirichlet_l(c)
    )


def box(radius):
    return acb(arb(0, radius), arb(0, radius))


class Pair:
    def __init__(self, args):
        grid, h, P, beta, other, lam, d = args
        J = len(grid) - 1
        X = arb(16)
        self.lam, self.d = lam, d
        self.x = [j * h for j in range(J + 1)]
        require(3 < J * h < X, "range")
        cuts = M * arb(-195).exp()
        z = grid[0] + box(cuts + other)
        require(abs(z) > 0, "phase")
        phase = z.conjugate() / abs(z)
        self.w = [h * phase * v / (1 if j else 2) for j, v in enumerate(grid)]
        require(2 * sum(map(abs, self.w)) < 10**10, "mass")
        alias = 4 * M * (-beta * (P - 38)).exp() / (1 - (-beta * P).exp())
        outer = 2 * h * M * arb(-260).exp() / (1 - (-h).exp())
        finite = (2 * J + 1) * h * (cuts + X.exp() * other)
        local = 10**10 * (X * RAD) ** 3 / 6
        self.err = arb(10) ** -33
        require(
            alias + outer + finite + local < self.err, ("errors", alias, outer, finite, local)
        )

    def gamma_abs(self, t):
        s = acb(HALF, t)
        return abs((self.d * ((s / 2).lgamma() - s * self.lam.log() / 2)).exp())

    def real_segment(self):
        def check(a, b, depth):
            u = arb((a + b) / 2, (b - a) / 2)
            left = 2 * sum(w.real * (x * u).cosh() for x, w in zip(self.x, self.w))
            if abs(left) > self.err:
                return 1
            right = 2 * sum(w.imag * (x * u).sinh() for x, w in zip(self.x, self.w))
            if abs(right) > self.err:
                return 1
            require(depth > 0, ("real section", a, b, left, right))
            mid = (a + b) / 2
            return check(a, mid, depth - 1) + check(mid, b, depth - 1)

        pieces = check(arb(0), HALF, 18)
        v = abs(2 * sum(self.w).real + arb(0, self.err)) / self.gamma_abs(arb(0))
        require(v > 0, "centre")
        return v**2, pieces

    def at(self, k):
        t = arb(2 * k + 1) / 2**65
        require(0 < t and t + RAD < 38, "frequency")
        den = self.gamma_abs(arb(t, RAD))

        def one(t):
            a, b, c = arb(0), arb(0), arb(0)
            for x, w in zip(self.x, self.w):
                z = w * acb(0, x * t).exp()
                a += 2 * z.real
                b -= 2 * x * z.imag
                c -= x * x * z.real
            u = arb(0, RAD)
            return abs(a + u * (b + u * c) + arb(0, self.err)) / den

        return one(t) * one(-t)


def run():
    ctx.prec = 256
    src = Path(__file__).with_name("zeros-42025.txt")
    k = int(src.read_text(encoding="ascii").splitlines()[72].split()[0])
    co = quaternion(max(map(cutoff, CASES)))
    for q in CASES:
        chars = cubic(q)
        pairs = [Pair(theta(q, d, chars)) for d in (1, 5, 41, 205)]
        pairs.append(Pair(tensor(q, co, chars)))
        sections = [p.real_segment() for p in pairs]
        a = prod(v for v, n in sections) * sections[-1][0]
        values = [p.at(k) for p in pairs]
        b = prod(values) * values[-1]
        require(a > 0 and b > 0, "regularity")
        upper = (91631 / b - 165847 / a) / 100000
        lower = (91631 / b + 165846 / a) / 100000
        print(
            "q, segments, H(1/2), |H(rho)|, up, down",
            q,
            [n for v, n in sections],
            a.str(14),
            b.str(14),
            upper.str(14),
            lower.str(14),
            flush=True,
        )
        up, down = {31: (129306, 129357), 67: (519634, 519833), 103: (1870, 2421)}[q]
        require(100 * upper > up and 100 * lower > down, "oscillation")
        for j, d in enumerate((1, 5, 41, 205)):
            x, y = independent(q, d, k)
            require(
                x.overlaps(sections[j][0]) and y.overlaps(values[j]), ("Dirichlet", q, d, x, y)
            )
        alt = Pair(shifted(q, co, chars))
        aa, _ = alt.real_segment()
        bb = alt.at(k)
        require(
            aa.overlaps(sections[-1][0]) and bb.overlaps(values[-1]), ("shifted", q, aa, bb)
        )
        print("Dirichlet and directly summed shifted checks passed", q, flush=True)


if __name__ == "__main__":
    run()
