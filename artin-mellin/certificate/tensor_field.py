"""Two exact local-factor computations for the 4-dimensional Q8 x D4 tensor."""

from math import isqrt, comb
from flint import nmod_poly, fmpz
from arithmetic2 import primes, require

N = 23040000
LIMIT = 3000000


def qtrace(p):
    # This is needed only if p splits in Q(sqrt(2),sqrt(3)).
    x = nmod_poly([0, 1], p)
    f = nmod_poly([144, 0, -288, 0, 144, 0, -24, 0, 1], p)
    require(f.gcd(f.derivative()).degree() == 0, ("octic reduction", p))
    return 2 if x.pow_mod(p, f) == x else -2


def direct(p, high):
    if p == 3:
        return [1, 0, 1]
    v = 0
    if pow(2, (p - 1) // 2, p) == pow(3, (p - 1) // 2, p) == 1:
        v = qtrace(p)
    w = 0
    det = -1 if p % 4 == 3 else 1
    if det == 1:
        u = pow(30, (p - 1) // 4, p)
        w = 2 if u == 1 else -2 if u == p - 1 else 0
    if high:
        return [1, -v * w]
    return [1, -v * w, (v * v - 2) * det + w * w, -v * w * det, 1]


def simple(p):
    if p == 3:
        return 2, -1, 1
    # Inspect the square of Frobenius. Noncentral images have trace zero.
    qcentral = p % 24 in (1, 23)
    dcentral = p % 4 == 1 and fmpz(30).jacobi(p) == 1
    if not (qcentral and dcentral):
        q = 1 if qcentral else -1
        d = 1 if p % 4 == 3 or dcentral else -1
        return 2, q * d, 2
    a, b = int(fmpz(2).sqrtmod(p)), int(fmpz(3).sqrtmod(p))
    r = ((2 + a) * (3 + b)) % p
    require(a * a % p == 2 and b * b % p == 3 and r, ("square roots", p))
    u = int(fmpz(30).sqrtmod(p))
    require(u * u % p == 30 % p, "fourth power test")
    return 1, int(fmpz(r * u).jacobi(p)), 4


def coefficients(limit=LIMIT):
    co = [0] * (limit + 1)
    co[1] = 1
    root = isqrt(limit)
    for p in primes(limit):
        if p in (2, 5):
            continue
        high = p > root
        j, s, h = simple(p)
        # Above sqrt(limit), only the linear coefficient can contribute.
        if high and j == 2:
            require(p % 120 not in (1, 49), "fast residue classes")
            continue
        f = direct(p, high)
        loc = [1]
        pp = p
        while pp <= limit:
            k = len(loc)
            a = -sum(f[i] * loc[k - i] for i in range(1, min(k, len(f) - 1) + 1))
            b = 0 if k % j else comb(k // j + h - 1, h - 1) * s ** (k // j)
            require(a == b, ("local", p, k, a, b))
            loc.append(a)
            if a:
                for t in range(1, limit // pp + 1):
                    if t % p:
                        co[pp * t] = a * co[t]
            pp *= p
    if limit == LIMIT:
        require(
            sum(bool(a) for a in co) == 17344 and sum(map(abs, co)) == 75469,
            "coefficient statistics",
        )
    return co
