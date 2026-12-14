"""Test the obstruction to retaining the central order under F -> F(i)."""

from flint import arb, ctx
from arithmetic2 import quaternion, require
from real_sections import HALF, quadratic_weights, character


def cover(w, x, eps):
    def interval(a, b, depth):
        u = arb((a + b) / 2, (b - a) / 2)
        v = 2 * sum(v * (u * t).cosh() for v, t in zip(w, x))
        if v > eps:
            return 1
        require(depth > 0, ("positive real segment", a, b, v))
        mid = (a + b) / 2
        return interval(a, mid, depth - 1) + interval(mid, b, depth - 1)

    return interval(arb(0), HALF, 18)


def run():
    ctx.prec = 320
    extra = arb(1)
    for q in (-4, -20, -164, -820):
        w, h, P, b, lam, odd = quadratic_weights(q)
        M = 10**18
        err = (
            4 * M / ((P * b).exp() - 1)
            + 2 * M * h * arb(-260).exp() / (1 - (-h).exp())
            + (2 * len(w) - 1) * h * M * arb(-195).exp()
        )
        require(err < arb(10) ** -24, "quadratic error")
        cover(w, [j * h for j in range(len(w))], err)
        extra *= (2 * sum(w) + arb(0, err)) * lam ** (HALF / 2) / (arb(3) / 4).gamma()
    lam = arb.pi() / 820
    chi = character(-4)
    co = quaternion(33000)
    active = [(n, n * a * chi[n % 4]) for n, a in enumerate(co) if a and n % 2]
    den = 1 - (-arb(3) / 1000).exp()
    tail = 84 * lam * arb(-125).exp() * (33000**2 / den + 66000 / den**2 + 2 / den**3)
    require(lam > arb(3) / 1000 and (arb.pi() / (2 * lam)).sqrt() < 21, "K0 bound")

    def kernel(y):
        r = 2 * lam * y
        last = int((125 / r).ceil().unique_fmpz())
        require(
            r > arb(3) / 1000
            and (arb.pi() / (2 * r)).sqrt() < 21
            and last <= 33000
            and last * r >= 125,
            "K0 cut",
        )
        v = 4 * lam * sum(a * (r * n).bessel_k(0) for n, a in active if n <= last)
        return y * y.sqrt() * (v + arb(0, tail))

    y, z = kernel(arb(2)), kernel(HALF)
    print("two signs", y.str(13), z.str(13), flush=True)
    require(y * z < 0 and (y + z).contains(0), "opposite signs")
    P, J = 88, 168
    h = 2 * arb.pi() / P
    b = arb(5) / 4
    m = arb(1) / 5
    require(b.cos() > m and lam * (J * h).exp() > 260 and 3 < J * h < 13, "strip")
    require(12 / (lam**3 * m**4) < M and arb(3).zeta() ** 2 < 3, "double majorant")
    err = 4 * M * (2 + 2 * b) / ((P * b).exp() - 1) + 2 * M * h * arb(-260).exp() / (
        1 - (-h / 2).exp()
    )
    require(err < arb(10) ** -24, "derivative error")
    x = [j * h for j in range(1, J + 1)]
    w = [h * t * kernel(t.exp()) for t in x]
    slope = (2 * sum(w) + arb(0, err)) / (lam ** (-HALF) * (arb(3) / 4).gamma() ** 2)
    print("central slope", slope.str(20), flush=True)
    print("cover", cover(w, x, err), flush=True)
    require(884496956693528849 < slope * 10**17 < 884496956693528851, "slope")
    down = arb(165846) / (100000 * 6 * extra * slope**2)
    require(down * 10**7 > 5877, "one-sided bound")
    print("one-sided", down.str(10), flush=True)


if __name__ == "__main__":
    run()
