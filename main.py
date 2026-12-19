import os
import sys
from math import gcd, isqrt

# Small primes by sieve, for trial division. A bound of 100 beat 1000 in
# benchmarks: larger small factors are found by Pollard's rho almost as
# cheaply, and every number saves the extra trial divisions.
_lim = 100
_sieve = bytearray(b"\x01") * (_lim + 1)
_sieve[0:2] = b"\x00\x00"
for _i in range(2, isqrt(_lim) + 1):
    if _sieve[_i]:
        _sieve[_i * _i :: _i] = b"\x00" * ((_lim - _i * _i) // _i + 1)
PRIMES = [i for i in range(_lim + 1) if _sieve[i]]

# Deterministic Miller-Rabin bases for n < 2^64.
BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    # Callers pass numbers with no prime factor <= 100 (trial division in
    # sigma() already stripped those), or a prime <= 100 itself, so the
    # Miller-Rabin test alone decides; it is exact below 2^64.
    if n < 2:
        return False
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard(n):
    # Brent's variant of Pollard's rho; try successive polynomials.
    # Each block advances y by r/2 cheap steps (no gcd product), then
    # scans r steps accumulating q = prod(x - y) with a gcd every 128
    # steps; advancing r/2 rather than the usual r measured fastest on
    # hard semiprimes. The scan is unrolled in fours and q is reduced
    # mod n only every fourth step, which also measured faster than
    # reducing every step, never reducing within a batch, or prod().
    if n % 2 == 0:
        return 2
    c = 1
    while True:
        y = 2
        r = 1
        q = 1
        g = 1
        m = 128
        while g == 1:
            x = y
            for _ in range(r // 8):
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
            for _ in range((r // 2) % 4):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = min(m, r - k)
                for _ in range(lim // 4):
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                for _ in range(lim % 4):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(abs(x - ys), n)
        if g != n:
            return g
        c += 1


def factor(n, out):
    if n == 1:
        return
    # Square check first: isqrt is far cheaper than a Miller-Rabin round,
    # and prime squares are common in the tests.
    r = isqrt(n)
    if r * r == n:
        factor(r, out)
        factor(r, out)
        return
    if is_prime(n):
        out.append(n)
        return
    d = pollard(n)
    factor(d, out)
    factor(n // d, out)


def sigma(n):
    # Strip small factors first; the rest goes to factor().
    fac = []
    for p in PRIMES:
        if p * p > n:
            break
        while n % p == 0:
            fac.append(p)
            n //= p
        if n == 1:
            break
    if n > 1:
        factor(n, fac)
    fac.sort()
    total = 1
    i = 0
    while i < len(fac):
        p = fac[i]
        term = 1
        power = 1
        while i < len(fac) and fac[i] == p:
            power *= p
            term += power
            i += 1
        total *= term
    return total


def main():
    # The grader mounts /input and /output; grade-local's process driver
    # passes the directories through the environment instead.
    indir = os.getenv("MAKEFUN_INPUT_DIR", "/input")
    if os.path.isdir(indir):
        name = next(f for f in os.listdir(indir) if f.endswith(".in"))
        with open(indir + "/" + name) as f:
            data = f.read()
    else:
        name = None
        data = sys.stdin.read()
    nums = [int(t) for t in data.split()]
    cache = {}
    lines = []
    for x in nums[1 : 1 + nums[0]]:
        if x not in cache:
            cache[x] = sigma(x)
        lines.append(str(cache[x]))
    out = "\n".join(lines) + "\n"
    if name is not None:
        outdir = os.getenv("MAKEFUN_OUTPUT_DIR", "/output")
        os.makedirs(outdir, exist_ok=True)
        with open(outdir + "/" + name[:-3] + ".out", "w") as f:
            f.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
