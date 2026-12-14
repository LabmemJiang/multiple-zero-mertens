"""Independent verification of the first round, from both signed ordinate files.
No imports from any of the original verifiers. Working precision: 896 bits.
"""

from pathlib import Path
from math import factorial, prod
from bisect import bisect_left, bisect_right
from itertools import product
from flint import arb, acb, acb_poly, ctx

BASE = Path(__file__).resolve().parent
UNIT = 2**65
T, P, J, U = 256, 640, 740, 320
LENS = (4, 20, 16, 5, 10, 7, 5, 5, 4, 5)
# Signed row determined by the listed height to within one part in 100000.
CHOICES = (
    (-52, 6628079),
    (52, 6627817),
    (68, 6628595),
    (-52, 7287445),
    (-68, 7287432),
    (68, 422564),
    (-52, 416168),
    (-68, 429878),
    (52, 305212),
    (-68, 303544),
)
PATHS = ((0,), (0, 1), (0, 2), (0, 3), (0, 3, 4), (5,), (5, 6), (5, 7), (5, 8), (5, 8, 9))
FLOORS = (9967, 6861, 3130, 1482, 1479, 1095, 594, 520, 535, 533)


def need(b, why):
    if not b:
        raise ArithmeticError(why)


def read(N):
    text = (BASE / f"zeros-{N}.txt").read_text(encoding="ascii")
    return [tuple(map(int, s.split())) for s in text.splitlines()]


def square_box(e):
    return acb(arb(0, e), arb(0, e))


def coefficients(N):
    p, r, m, g = (13, 5, 3, 2) if N == 52 else (17, 4, 4, 3)
    root = acb(-1, arb(3).sqrt()) / 2 if m == 3 else acb(0, 1)
    lookup = {pow(g, 4 * j, p): root**j for j in range(m)}
    need(len(lookup) == m and pow(g, 4 * m, p) == 1, "character")
    vals = [acb(0)] * 1201
    for u, v in product(range(-34, 35), repeat=2):
        n = u * u + v * v
        t = pow(u + r * v, 4, p)
        if t and 0 < n <= 1200:
            vals[n] += lookup[t] / 4
    return [(n, z) for n, z in enumerate(vals) if not z.is_zero()]


class Check:
    def __init__(self, N):
        pi = arb.pi()
        step = 2 * pi / P
        lam = 2 * pi / arb(N).sqrt()
        self.step, self.lam = step, lam
        self.eta = pi / 2 - arb(1) / 256
        self.err = arb(10) ** -220
        z = arb(3) / 2
        need(lam > arb(3) / 4 and lam * z.cos() > arb(1) / 20, "strip")
        need(lam * self.eta.cos() > arb(1) / 400 and self.eta < 2, "derivative strip")
        need((2 / arb(1).exp()) ** 2 * arb(2).zeta() ** 2 < 2, "derivative constant")
        need((3 / arb(1).exp()) ** 3 * arb(3).zeta() ** 2 < 10, "strip constant")
        # Both values and first derivatives. The last term is for the edges.
        need(step * J < arb(15) / 2 and lam * (step * J).exp() > 1000, "outer cutoff")
        alias = 2 * 10**6 / ((z * (P - T)).exp() - 1)
        nodes = 2 * step * 4 * 9 * (arb(15) - 1000).exp() / (1 - (-900 * step).exp())
        terms = 16 * 9 * arb(15).exp() * 5000 * arb(-600).exp()
        v = arb(45) / 4
        top = 100 * v.exp() * v ** (U + 1) / factorial(U + 1)
        need(alias + nodes + terms + top < self.err, ("analytic error", N))
        coeff = coefficients(N)
        w = sum(c * (-lam * n).exp() for n, c in coeff) + square_box(5000 * arb(-900).exp())
        need(abs(w) > arb(1) / 10, "phase")
        self.q = w.conjugate() / abs(w)
        weights = []
        for j in range(J + 1):
            x = j * step
            a = lam * x.exp()
            last = int((600 / a).ceil().unique_fmpz())
            need(last <= 800 and a * last >= 600, "cut")
            theta = sum(c * (-n * a).exp() for n, c in coeff if n <= last)
            weights.append(self.q * step * (x / 2).exp() * theta / (1 if j else 2))
        need(2 * sum(abs(y) for y in weights) < 100, "mass")
        self.weights = weights
        self.poly = acb_poly(weights)
        self.diff = self.poly.derivative()

    def factor(self, s):
        return self.q * (s.lgamma() - s * self.lam.log()).exp()

    def edge(self, t):
        # Expand the completed function in sigma-1/2 at the chosen signed height.
        base = [w * acb(0, t * j * self.step).exp() for j, w in enumerate(self.weights)]
        xs = [j * self.step for j in range(len(base))]
        coeff = []
        for k in range(U + 1):
            a = sum(base)
            coeff.append(a + (-1) ** k * a.conjugate())
            base = [x * b / (k + 1) for x, b in zip(xs, base)]
        f = acb_poly(coeff)

        def z(u):
            return f(u) + square_box(self.err)

        right = z(arb(3) / 2)
        w = right / self.factor(acb(2, t))
        need(w.real > 0 and 2 * arb(2).zeta().log() < arb.pi() / 2, "Euler")
        arg = w.arg()
        for j in range(256, 0, -1):
            mid = arb(arb(3 * (2 * j - 1)) / 1024, arb(3) / 1024)
            left = z(arb(3 * (j - 1)) / 512)
            # Enclose the whole segment after rotation by the initial value.
            need((z(mid) * right.conjugate()).real > 0, ("edge", t, j))
            delta = left * right.conjugate()
            need(delta.real > 0, "small arc")
            arg += (delta.imag / delta.real).atan()
            right = left
        return arg

    def total(self):
        theta = acb(2, T).lgamma().imag - T * self.lam.log()
        return (2 * theta + self.edge(T) - self.edge(-T)) / arb.pi()

    def point(self, t, prime):
        z = acb(0, t * self.step).exp()
        if prime:
            mid = 2 * (acb(0, self.step) * z * self.diff(z)).real
        else:
            mid = 2 * self.poly(z).real
        return mid + arb(0, self.err)

    def around(self, t, prime):
        r = arb(1) / UNIT
        v = self.point(t, prime) + arb(0, 4 * 10**6 * r * (-self.eta * (abs(t) - r)).exp())
        return v / self.factor(acb(arb(1) / 2, arb(t, r))) * (acb(0, -1) if prime else 1)

    def roots(self, N, rows):
        count = self.total()
        need(abs(count - len(rows)) < arb(1) / 100, ("count", N, count))
        last = -T * UNIT
        for k, a, b in rows:
            t = arb(2 * k + 1) / UNIT
            need(last < 2 * k and 2 * k + 2 < T * UNIT and abs(2 * k + 1) > 1, ("order", N, k))
            lo, hi = self.point(t - arb(1) / UNIT, False), self.point(t + arb(1) / UNIT, False)
            need(lo * hi < 0, ("root", N, k))
            d = self.around(t, True) * 2**34
            need(
                not d.contains(0) and abs(d.real - a) < 1 and abs(d.imag - b) < 1,
                ("slope", N, k, d),
            )
            last = 2 * k + 2
        print("signed roots and slopes", N, len(rows), count.str(12), flush=True)


def exact_box(keys, chosen):
    # Encode each legitimate difference, not just their number.
    zero = (0,) * 10
    wanted = {(0, zero)}
    d, rad = [], []
    for c, path in zip(chosen, PATHS):
        d.append(c - (chosen[path[-2]] if len(path) > 1 else 0))
        rad.append(2 if len(path) > 1 else 1)
        for sign in (-1, 1):
            wanted.add((sign * c, tuple(sign * int(i in path) for i in range(10))))
    for c, path in zip(chosen, PATHS):
        need(sum(d[i] for i in path) == c, "path")
    span = sum((m - 1) * (abs(u) + r) for m, u, r in zip(LENS, d, rad))
    err = 1 + sum((m - 1) * r for m, r in zip(LENS, rad))
    tol = 2**16
    need(1000 * span < 254835 * UNIT and err == 134 < tol, "box")
    targets = sorted([0] + keys + [-u for u in keys])
    small = (1, 2, 4, 6)
    other = tuple(i for i in range(10) if i not in small)

    def partial(idx):
        for h in product(*(range(1 - LENS[i], LENS[i]) for i in idx)):
            yield sum(k * d[i] for k, i in zip(h, idx)), h

    buckets = {}
    width = sum((LENS[i] - 1) * abs(d[i]) for i in small) + tol
    for u, h in partial(small):
        buckets.setdefault(u // tol, []).append((u, h))
    seen = set()
    big = 0
    for v, k in partial(other):
        big += 1
        a = bisect_left(targets, v - width)
        b = bisect_right(targets, v + width)
        for goal in targets[a:b]:
            gap = goal - v
            slot = gap // tol
            for j in (slot - 1, slot, slot + 1):
                for u, h in buckets.get(j, ()):
                    if abs(u - gap) <= tol:
                        coords = dict(zip(small, h))
                        coords.update(zip(other, k))
                        hit = (goal, tuple(coords[i] for i in range(10)))
                        need(hit in wanted and hit not in seen, ("extra candidate", hit))
                        seen.add(hit)
    pairs = big * sum(map(len, buckets.values()))
    need(
        pairs == prod(2 * m - 1 for m in LENS) == 96004009647
        and seen == wanted
        and len(seen) == 21,
        "difference set",
    )
    print("integer differences, radius, identified hits", pairs, tol, len(seen), flush=True)


def run():
    ctx.prec = 896
    boxes, check = {}, {}
    for N in (52, 68):
        rows = read(N)
        check[N] = Check(N)
        check[N].roots(N, rows)
        for k, _, _ in rows:
            mid = abs(2 * k + 1)
            need(mid not in boxes, "duplicate")
            boxes[mid] = N if k > 0 else -N
    keys = sorted(boxes)
    need(len(keys) == 1548 and min(b - a for a, b in zip(keys, keys[1:])) > 2, "separation")
    chosen = []
    for label, num in CHOICES:
        candidates = [
            m for m in keys if boxes[m] == label and abs(100000 * m - num * UNIT) < UNIT
        ]
        need(len(candidates) == 1, ("frequency", label, num))
        chosen.append(candidates[0])
    exact_box(keys, chosen)

    w = []
    for length in LENS:
        vec = [(arb.pi() * j / (length + 1)).sin() for j in range(1, length + 1)]
        ratio = sum(a * b for a, b in zip(vec, vec[1:])) / sum(a * a for a in vec)
        need(ratio > 0 and ratio.overlaps((arb.pi() / (length + 1)).cos()), "sine")
        w.append(ratio)
    lower, full = arb(0), arb(0)
    for mid, path, lb in zip(chosen, PATHS, FLOORS):
        t = arb(mid) / UNIT
        den = abs(acb(arb(1) / 2, arb(t, arb(1) / UNIT)))
        for f in (52, -52, 68, -68):
            den *= abs(check[abs(f)].around(t if f > 0 else -t, f == boxes[mid]))
        r = 1 / den
        need(r > arb(lb) / 1000, ("residue", mid, r))
        weight = 2 * prod(w[i] for i in path)
        lower += weight * lb / 1000
        full += weight * r
        print("residue", boxes[mid], t.str(13), r.str(15))
    need(lower > arb(4144337) / 100000, "first bound")
    need(arb(4145044375) / 10**8 < full < arb(4145044377) / 10**8, "improved bound")
    print("with floors", lower.str(18), "with balls", full.str(18))


if __name__ == "__main__":
    run()
