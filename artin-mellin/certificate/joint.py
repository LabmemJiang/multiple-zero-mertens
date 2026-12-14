"""Check separation and the optional degree-eight oscillation bound.

Run the zero verifiers first. No unproved independence assumption is used.
"""

from bisect import bisect_left, bisect_right
from math import prod
from pathlib import Path
from flint import acb, arb, ctx
from gaussian import check
from unrotated import DEN, DER_DEN, MAX_L, prepare, point, both

# Input file and zero-based row, strict lower bound on residue times 1000.
PICKS = [
    (52, 310, 9967),
    (52, 451, 6861),
    (68, 465, 3130),
    (52, 301, 1482),
    (68, 310, 1479),
    (68, 393, 1095),
    (52, 380, 594),
    (68, 391, 520),
    (52, 381, 535),
    (68, 392, 533),
]
LENGTH = (4, 20, 16, 5, 10, 7, 5, 5, 4, 5)
PARENT = (None, 0, 0, 0, 3, None, 5, 5, 5, 8)


def load(N):
    f = Path(__file__).with_name(f"zeros-{N}.txt")
    return [
        tuple(map(int, line.split())) for line in f.read_text(encoding="ascii").splitlines()
    ]


def separation(data):
    for n, rows in data.items():
        lo, hi = {1: (79, 6), 52: (46, 38), 68: (105, 44), 283: (122, 49)}[n]
        for _, a, b in rows:
            x, y = max(0, abs(a) - 1), max(0, abs(b) - 1)
            check(
                10000 * (x * x + y * y) > (lo * DER_DEN) ** 2
                and (abs(a) + 1) ** 2 + (abs(b) + 1) ** 2 < (hi * DER_DEN) ** 2,
                ("derivative", n),
            )
    # In units of 2^-65 every midpoint is odd, with error at most one.
    for height, fields, num, low in [
        (256, [1, 52, 68], 1659, 3164),
        (96, [1, 52, 68, 283], 654, 12586),
        (96, [1, 283], 193, 527546),
    ]:
        vals = [abs(2 * k + 1) for n in fields for k, _, _ in data[n]]
        cap = height * 2 * DEN
        check(all(abs(v - cap) > 1 for v in vals), "cut")
        z = sorted(v for v in vals if v < cap)
        check(len(z) == num, "joint count")
        d = min(b - a for a, b in zip(z, z[1:]))
        check(2 * DEN * low < (d - 2) * 10**8 and (d + 2) * 10**8 < 2 * DEN * (low + 1), "gap")
        print("height, factors, positive count, gap floor at 1e-8", height, fields, num, low)


def sums(indices, centres):
    a = [0]
    for i in indices:
        a = [u + j * centres[i] for j in range(1 - LENGTH[i], LENGTH[i]) for u in a]
    return a


def relations(data, chosen):
    ordinates = [abs(2 * k + 1) for n in (52, 68) for k, _, _ in data[n]]
    targets = sorted(ordinates + [0] + [-r for r in ordinates])
    centres = [v if p is None else v - chosen[p] for v, p in zip(chosen, PARENT)]
    radii = [1 if p is None else 2 for p in PARENT]
    err = 1 + sum((m - 1) * e for m, e in zip(LENGTH, radii))
    diameter = sum((m - 1) * (abs(c) + e) for m, c, e in zip(LENGTH, centres, radii))
    check(diameter * 1000 < 254835 * 2 * DEN, "bandwidth")
    a = sorted(sums((1, 2, 4, 9), centres))
    b = sums((0, 3, 5, 6, 7, 8), centres)
    check(len(a) * len(b) == prod(2 * n - 1 for n in LENGTH), "difference box")
    hits = 0
    for v in b:
        start = bisect_left(targets, v + a[0] - err)
        stop = bisect_right(targets, v + a[-1] + err)
        for w in targets[start:stop]:
            hits += bisect_right(a, w - v + err) - bisect_left(a, w - v - err)
    check(len(set(chosen)) == len(PICKS) == len(PARENT) == len(LENGTH), "selection")
    check(hits == 1 + 2 * len(chosen), ("possible relations", hits))
    print(
        "box, hits, tolerance, diameter",
        len(a),
        len(b),
        hits,
        err,
        (arb(diameter) / (2 * DEN)).str(13),
    )


def oscillation(data):
    centres = [abs(2 * data[n][row][0] + 1) for n, row, _ in PICKS]
    relations(data, centres)
    inputs = {n: prepare(n) for n in (52, 68)}
    ratios, value = [], arb(0)
    h = arb(1) / (2 * DEN)
    for j, (n, row, lb) in enumerate(PICKS):
        k, a, b = data[n][row]
        t = arb(centres[j]) / (2 * DEN)
        d = abs(acb(arb(a, 1), arb(b, 1)) / DER_DEN)
        den = d * abs(acb(arb(1) / 2, arb(t, h)))
        for field in (52, 68):
            for sign in (1, -1):
                if n == field and sign == (1 if k > 0 else -1):
                    continue
                z = point(inputs[field], sign * t)[0]
                den *= abs(z + both(MAX_L * h / (1 - h)))
        residue = 1 / den
        check(residue > arb(lb) / 1000, ("residue", j, residue))
        r = (arb.pi() / (LENGTH[j] + 1)).cos()
        ratios.append(r if PARENT[j] is None else r * ratios[PARENT[j]])
        value += 2 * lb * ratios[-1] / 1000
        print(j, "height", t.str(15), "absolute residue", residue.str(12))
    check(value > arb(4144337) / 100000, "oscillation")
    print("certified comparison", value.str(16), "> 41.4")


if __name__ == "__main__":
    ctx.prec = 832
    data = {n: load(n) for n in (1, 52, 68, 283)}
    separation(data)
    oscillation(data)
