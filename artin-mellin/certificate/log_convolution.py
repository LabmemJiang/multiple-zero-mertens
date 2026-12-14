"""Evaluate every inner coefficient sum by grouping on log n.
The expansion uses the relative error of n**l to simplify the recurrence.
"""

from flint import arb, acb
from arithmetic2 import require
from engine import round_int


def grouped(co, l, lam, angle, tau, J, left, right):
    # No coefficient cut depending on the output index u is needed.
    m = 54
    c = angle.real
    nmax = len(co) - 1
    require(2 * c * (lam * (nmax + 1)) ** (arb(l) / 2) > 260, "uniform cutoff")
    norm = sum(map(abs, co))
    X = arb(16)
    error = (
        arb(64).exp()
        * (2 * J + 1)
        * (4 * tau)
        * (1 + X)
        * (2 * X).exp()
        * l
        * l
        * tau
        * (right - left + 1)
        * norm
        * (arb(1) / 64) ** m
        * 64
        / 63
    )
    require(error < arb(10) ** -32, "log-bin Taylor remainder")

    # A[b,k] is a signed moment of one bin. Store the powers scaled by c.
    groups = {}
    for n, a in enumerate(co):
        if not a:
            continue
        b = round_int(arb(n).log() / tau)
        ratio = ((n * (-b * tau).exp()) ** l - 1) / c
        require(b >= 0 and abs(ratio) < arb(1) / 64, ("bin", n, b))
        if b not in groups:
            groups[b] = [arb(0)] * m
        block = groups[b]
        acc = arb(a)
        for k in range(m):
            block[k] += acc
            acc *= ratio

    bmax = max(groups)
    start, stop = -right, 4 * J - left
    count = stop - start + 1
    size = 1 << (count + 2 * bmax - 1).bit_length()
    # D[u+b,k] = exp(-z)(-c*z)**k/k!. First argument has no mesh shift.
    z = [angle * (lam * (j * tau).exp()) ** l for j in range(start, stop + bmax + 1)]
    D = [(-v).exp() for v in z]
    step = [-c * v for v in z]
    spectrum = [acb(0)] * size
    for k in range(m):
        A = [acb(0)] * size
        for b, block in groups.items():
            A[bmax - b] = acb(block[k])
        a = acb.dft(A)
        d = acb.dft(D + [acb(0)] * (size - len(D)))
        spectrum = [s + x * y for s, x, y in zip(spectrum, a, d)]
        if k + 1 < m:
            D = [v * t / (k + 1) for v, t in zip(D, step)]
    result = acb.dft(spectrum, inverse=True)
    values = {u: result[u - start + bmax] for u in range(start, stop + 1)}
    return values, (len(groups), bmax, len(z), size, m)
