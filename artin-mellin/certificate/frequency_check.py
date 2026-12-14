"""Recompute the ten residue bounds with the split integral.
Requires the two signed tables checked by unrotated.py.
"""
from math import prod
from pathlib import Path
from flint import acb, arb, ctx
from unrotated import prepare, point, MAX_L

# Signed conductor, row starting at zero, parent, length, floor times 10^8.
tests = [
    (-52, 310, None, 4, 996712623),
    (52, 451, 0, 20, 686157754),
    (68, 465, 0, 16, 313031823),
    (-52, 301, 0, 5, 148247217),
    (-68, 310, 3, 10, 147913844),
    (68, 393, None, 7, 109592662),
    (-52, 380, 5, 5, 59408834),
    (-68, 391, 5, 5, 52049593),
    (52, 381, 5, 4, 53562715),
    (-68, 392, 8, 5, 53377436),
]


def verify():
    ctx.prec = 832
    base = Path(__file__).resolve().parent
    data = {n: prepare(n) for n in (52, 68)}
    h = arb(1) / 2**65
    weights = []
    total = arb(0)
    for label, index, parent, length, floor in tests:
        path = base / f"zeros-{abs(label)}.txt"
        k = int(path.read_text(encoding="ascii").splitlines()[index].split()[0])
        if (2*k + 1)*label <= 0:
            raise ArithmeticError("signed row")
        t = abs(2*k + 1)*h
        factors = [abs(acb(arb(1)/2, arb(t, h)))]
        for n in (52, -52, 68, -68):
            v, d = point(data[abs(n)], t if n > 0 else -t)
            if label == n:
                r = 2*MAX_L*h/(1-h)**2
                center = d
            else:
                r = h*abs(d) + MAX_L*h**2/(1-h)
                center = v
            factors.append(abs(center + acb(arb(0, r), arb(0, r))))
        residue = 1 / prod(factors)
        if not residue * 10**8 > floor:
            raise ArithmeticError((label, index, residue))
        w = (arb.pi()/(length+1)).cos()
        if parent is not None:
            w *= weights[parent]
        weights.append(w)
        total += 2*w*floor
        print(label, index, residue.str(14), flush=True)
    if not total > 4145044360:
        raise ArithmeticError("weighted bound")
    print("Sum with rational floors", (total/10**8).str(20))


if __name__ == "__main__":
    verify()
