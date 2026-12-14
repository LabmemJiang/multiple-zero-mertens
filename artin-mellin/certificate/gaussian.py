"""Two Gaussian ray class characters. All coefficient comparisons are exact."""

from math import isqrt
from flint import acb, arb

# p, generator of F_p^*, i mod pi, Re(pi), Im(pi), order of chi
DATA = {52: (13, 2, 5, 3, 2, 3), 68: (17, 3, 4, 1, 4, 4)}


def check(ok, what):
    if not ok:
        raise ArithmeticError(what)


def constants(N):
    p, g, r, a, b, m = DATA[N]
    check(N == 4 * p and a * a + b * b == p and (a + r * b) % p == 0, "prime")
    check((1 + r * r) % p == 0 and b % p == a * r % p, "lattice")
    check(len({pow(g, j, p) for j in range(p - 1)}) == p - 1 == 4 * m, "generator")
    return p, g, r, a, b, m


def euler(N, limit):
    """Euler product, exact pairs in the basis 1, zeta_m."""
    p, g, r, a, b, m = constants(N)
    chars = {pow(g, j, p): j % m for j in range(p - 1)}
    check(chars[r] == 0, "units")
    out = [(0, 0)] * (limit + 1)
    out[1] = (1, 0)

    def factor(norm, u):
        if u % p == 0:
            return
        power = chars[u % p]
        for j in range(norm, limit + 1, norm):
            x, y = out[j // norm]
            for _ in range(power):
                x, y = -y, x - y if m == 3 else x
            c, d = out[j]
            out[j] = c + x, d + y

    for l in range(2, limit + 1):
        if any(l % j == 0 for j in range(2, isqrt(l) + 1)):
            continue
        if l == 2:
            factor(2, 1 + r)
        elif l % 4 == 3:
            factor(l * l, l)
        else:
            for x in range(1, isqrt(l) + 1):
                y = isqrt(l - x * x)
                if x * x + y * y == l:
                    factor(l, x + r * y)
                    factor(l, x - r * y)
                    break
            else:
                raise ArithmeticError(l)
    return out


def lattice(N, limit):
    """Count one quadrant, using literal residues and a separate reduction."""
    if N == 52:
        p, r, table = 13, 5, "x011202202110"
    elif N == 68:
        p, r, table = 17, 4, "x0210133223310120"
    else:
        raise ValueError(N)
    m = (p - 1) // 4
    powers = [(1, 0), (0, 1), (-1, -1)] if m == 3 else [(1, 0), (0, 1), (-1, 0), (0, -1)]
    out = [(0, 0)] * (limit + 1)
    for x in range(1, isqrt(limit) + 1):
        for y in range(isqrt(limit - x * x) + 1):
            code = table[(x + r * y) % p]
            if code != "x":
                n = x * x + y * y
                u, v = out[n]
                c, d = powers[int(code)]
                out[n] = u + c, v + d
    return out


def zeta_m(N):
    return acb(-1, arb(3).sqrt()) / 2 if N == 52 else acb(0, 1)


def embed(N, coeffs):
    w = zeta_m(N)
    return [acb(u) + v * w for u, v in coeffs]


def gauss(N):
    p, g, r, a, b, m = constants(N)
    w = zeta_m(N)
    chi = {pow(g, j, p): w ** (j % m) for j in range(p - 1)}
    tau = sum(z * acb(0, 2 * arb.pi() * k / p).exp() for k, z in chi.items())
    eps = tau * chi[a].conjugate() / arb(p).sqrt()
    check(abs(eps).contains(1) and not eps.imag.contains(0), "Gauss sum")
    return eps


def parameters(N):
    lam = 2 * arb.pi() / arb(N).sqrt()
    eps = gauss(N)
    return lam, eps, eps.sqrt().conjugate()
