"""Primitive real quadratic characters and an unrotated theta grid."""

from math import isqrt
from flint import arb, fmpz
from arithmetic2 import require


HALF = arb(1) / 2


def character(D):
    """Kronecker (D/n) for fundamental discriminants, one period."""
    q = abs(D)
    odd = q
    val = 0
    while odd % 2 == 0:
        odd //= 2
        val += 1
    require(
        q > 1 and val in (0, 2, 3) and all(odd % (i * i) for i in range(2, isqrt(odd) + 1)),
        "discriminant",
    )
    odd_d = odd if odd % 4 == 1 else -odd
    two = D // odd_d
    require(two in (1, -4, 8, -8) and two * odd_d == D, "2-part")

    def at(n):
        if two != 1 and not n % 2:
            return 0
        a = int(fmpz(n).jacobi(odd)) if odd > 1 else 1
        if two < 0 and n % 4 == 3:
            a = -a
        if abs(two) == 8 and n % 8 in (3, 5):
            a = -a
        return a

    chi = [at(n) for n in range(q)]
    require(sum(chi) == 0 and chi[-1] == (1 if D > 0 else -1), "parity")
    return chi


def quadratic_weights(D):
    lam = arb.pi() / abs(D)
    odd = int(D < 0)
    P, J = 256, 480
    h = 2 * arb.pi() / P
    chi = character(D)
    scale = lam.sqrt() if odd else arb(1)
    w = []
    for j in range(J + 1):
        x = j * h
        u = lam * (2 * x).exp()
        last = int((260 / u).sqrt().ceil().unique_fmpz())
        require(u * last**2 >= 260, "coefficient cutoff")
        z = sum(
            chi[n % abs(D)] * (n if odd else 1) * (-n * n * u).exp()
            for n in range(1, last + 1)
            if chi[n % abs(D)]
        )
        w.append(2 * h * scale * ((HALF + odd) * x).exp() * z / (1 if j else 2))
    beta = arb(65) / 100
    m = arb(1) / 5
    require((2 * beta).cos() > m and lam * (2 * J * h).exp() > 520, "theta strip")
    require(4 * arb(3).zeta() / (lam ** (arb(3) / 2) * m**2) < 10**18, "theta majorant")
    return w, h, P, beta, lam, odd
