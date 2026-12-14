"""Exact arithmetic for the second round. No external number field tables."""

from math import isqrt
from flint import nmod_poly


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def primes(bound):
    sieve = bytearray([1]) * (bound + 1)
    for p in range(2, bound + 1):
        if sieve[p]:
            yield p
            if p * p <= bound:
                sieve[p * p :: p] = bytes((bound - p * p) // p + 1)


def q8_lattice(limit):
    # Norm of x + y*(1+sqrt(5))/2 on a half-open fundamental cone.
    real = [0] * (limit + 1)
    imag = real.copy()
    for x in range(1, isqrt(limit) + 1):
        for y in range(x):
            n = x * x + y * (x - y)
            if n > limit or n % 5 == 0 or n % 41 == 0:
                continue
            sign = 1 if (x + 3 * y) ** 2 % 5 == 1 else -1
            t = pow((x + 7 * y) * pow(x - 6 * y, -1, 41), 10, 41)
            require(t in (1, 40, 9, 32), "quartic residue")
            if t in (1, 40):
                real[n] += sign * (1 if t == 1 else -1)
            else:
                imag[n] += sign * (1 if t == 9 else -1)
    require(not any(imag), "nonreal quaternion coefficients")
    return real


def q8_trace(p):
    # At p=2 and 3 the image in Gal(Q(sqrt(5))/Q) is nontrivial.
    if p in (2, 3) or any(pow(d, (p - 1) // 2, p) != 1 for d in (5, 41)):
        return 0
    # For p split in the biquadratic field, test complete splitting
    # by X^p = X modulo the octic, without choosing square roots.
    f = nmod_poly([3404025, 0, -378225, 0, 13940, 0, -205, 0, 1], p)
    x = nmod_poly([0, 1], p)
    if f.gcd(f.derivative()).degree() == 0:
        return 2 if x.pow_mod(p, f) == x else -2
    # Bad reduction of this polynomial need not mean ramification.
    a = next(j for j in range(p) if (j * j - 5) % p == 0)
    b = next(j for j in range(p) if (j * j - 205) % p == 0)
    r = (5 + a) * (41 + b) % p
    require(r, ("vanishing radicand", p))
    return 2 if pow(r, (p - 1) // 2, p) == 1 else -2


def quaternion(limit):
    co = [0] * (limit + 1)
    co[1] = 1
    for p in primes(limit):
        if p in (5, 41):
            continue
        t = q8_trace(p)
        for n in range(p, limit + 1, p):
            co[n] = t * co[n // p] - (co[n // (p * p)] if n % (p * p) == 0 else 0)
    require(co == q8_lattice(limit), "octic/ray disagreement")
    return co


def quintic(limit):
    # L = zeta_Q(2^(1/5))/zeta. Two encodings of the local factors.
    co = [0] * (limit + 1)
    co[1] = 1
    alt = co.copy()
    for p in primes(limit):
        if p in (2, 5):
            continue
        if p % 5 == 1:
            if pow(2, (p - 1) // 5, p) == 1:
                powers, numerator = (1, 1, 1, 1), False
            else:
                powers, numerator = (5,), True
        elif p % 5 == 4:
            powers, numerator = (2, 2), False
        else:
            powers, numerator = (4,), False
        for d in powers:
            m = p**d
            for n in range(m, limit + 1, m):
                co[n] += co[n // m]
        if numerator:
            for n in range(limit // p * p, 0, -p):
                co[n] -= co[n // p]
        # Independently factor X^5-2. Expand L_p by local recurrence.
        fac = nmod_poly([-2, 0, 0, 0, 0, 1], p).factor()[1]
        den = [1]
        for f, e in fac:
            d = f.degree()
            require(e == 1, "ramification")
            den += [0] * d
            for i in range(len(den) - 1, d - 1, -1):
                den[i] -= den[i - d]
        require(len(den) == 6, "quintic degree")
        pp, loc = p, [1]
        while pp <= limit:
            k = len(loc)
            a = -int(k == 1) - sum(den[j] * loc[k - j] for j in range(1, min(k, 5) + 1))
            loc.append(a)
            for n in range(1, limit // pp + 1):
                if n % p:
                    alt[n * pp] = alt[n] * a
            pp *= p
    require(co == alt, "quintic split disagreement")
    return co


def quadratic(N, limit):
    require(N in (5, 41, 205), "discriminant")
    vals = [1] * (limit + 1)
    for p in (5, 41):
        if N % p == 0:
            for j in range(limit + 1):
                r = pow(j, (p - 1) // 2, p)
                vals[j] *= -1 if r == p - 1 else r
    return vals
