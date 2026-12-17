#!/usr/bin/env python3
"""Divisor sums for up to 128 integers below 2^62.

Strategy, chosen after benchmarking three formulations locally
(trial division + Brent, primorial screening + Brent, and batch-CRT
Brent): screen small prime factors with a single gcd against the
primorial 2..47, detect perfect squares with isqrt, test primality
with the deterministic Miller-Rabin base set for < 2^64 (base 2
first, so most composites are rejected after one modular
exponentiation), and split remaining composites with Pollard-Brent
(batch gcd every 256 steps, deterministic start derived from n).

Formulation notes: the primorial-gcd screen strips every prime
factor up to 47 in one gcd, deterministic Miller-Rabin then settles
primality for the remaining cofactor, and Brent batching (256 steps
per gcd) splits whatever composite is left.
"""
import glob
import math
import os
import sys

# --- Constants: small primes, their primorial, MR bases ---
_SMALL = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
_PRIMORIAL = 1
for _p in _SMALL:
    _PRIMORIAL *= _p
# Deterministic Miller-Rabin bases for n < 2^64.
_BASES = (325, 9375, 28178, 450775, 9780504, 1795265022)


def _is_prime(n):
    """Deterministic for n < 2^64; n odd and coprime to _SMALL."""
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    x = pow(2, d, n)
    if x != 1 and x != n - 1:
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    for a in _BASES:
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



# --- Factorisation core: Pollard-Brent splitter and sigma ---
def _brent(n):
    """Return a nontrivial factor of composite n (Pollard-Brent)."""
    gcd = math.gcd
    seed = n
    while True:
        y = (seed >> 16) % n or 2
        c = (seed % 1000003) + 1
        g = 1
        r = 1
        q = 1
        ys = y
        x = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                batch_limit = 256 if r - k > 256 else r - k
                for _ in range(batch_limit):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                q = 1
                k += 256
            r <<= 1
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
                if g > 1:
                    break
        if g != n:
            return g
        seed += 1  # degenerate polynomial; retry with a shifted seed


def sigma(n):
    """Sum of all positive divisors of n (n >= 2)."""
    fac = {}
    stack = [n]
    gcd = math.gcd
    isqrt = math.isqrt
    while stack:
        v = stack.pop()
        if v == 1:
            continue
        g = gcd(v, _PRIMORIAL)
        if g > 1:
            for p in _SMALL:
                if g % p == 0:
                    while v % p == 0:
                        fac[p] = fac.get(p, 0) + 1
                        v //= p
            if v == 1:
                continue
        r = isqrt(v)
        if r * r == v:
            stack.append(r)
            stack.append(r)
            continue
        if _is_prime(v):
            fac[v] = fac.get(v, 0) + 1
            continue
        d = _brent(v)
        stack.append(d)
        stack.append(v // d)
    total = 1
    for p, e in fac.items():
        total *= (pow(p, e + 1) - 1) // (p - 1)
    return total


def solve_text(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    if len(nums) > 1 and nums[0] == len(nums) - 1:
        nums = nums[1:]
    elif len(nums) > 1 and 0 < nums[0] < len(nums) - 1:
        nums = nums[1:1 + nums[0]]
    cache = {}
    out = []
    for n in nums:
        v = cache.get(n)
        if v is None:
            v = sigma(n)
            cache[n] = v
        out.append(str(v))
    return "\n".join(out) + "\n"


def main():
    inputs = sorted(glob.glob("/input/*.in"))
    if inputs:
        os.makedirs("/output", exist_ok=True)
        for path in inputs:
            with open(path, "r") as fh:
                result = solve_text(fh.read())
            name = os.path.splitext(os.path.basename(path))[0]
            with open(os.path.join("/output", name + ".out"), "w") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()
