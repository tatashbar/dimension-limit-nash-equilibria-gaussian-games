"""The Gaussian example of Section 21 at s^2 = t^2 = lambda = tau = 1/2: q = a = 2/3, E tanh^2 <= lambda, two
integration by parts identities and the limits 1/2, 2/9, 2/9, 0, by composite Simpson quadrature. No proof depends
on quadrature.
Does not check: other parameters (see gaussian_example.py).

Usage: python3 -I -B gaussian_example_quadrature.py   (run without -O: the checks are assertions)
"""
from math import cosh, exp, fsum, sqrt, tanh


def integrate(function):
    """Composite Simpson rule on [0,48] for the even integrands below."""
    count = 32768
    step = 48.0 / count
    return step / 3 * fsum(
        function(i * step) * (1 if i in (0, count) else 2 + 2 * (i % 2))
        for i in range(count + 1)
    )


def check(n):
    # s^2 = t^2 = lambda = tau = 1/2. Then q=2/3 and a=2/3.
    a = q = 2 / 3
    lam = tau = 1 / 2
    alpha = -tau / lam
    factor = (1 - tau * q) / (lam * a * a * n)
    density = lambda v: exp(-factor * v * v / 2) / cosh(v)
    normalizer = integrate(density)
    moment = lambda f: integrate(lambda v: f(v) * density(v)) / normalizer

    w = lambda v: v / (a * sqrt(n))
    score = lambda v: a * sqrt(n) * tanh(v) - q * w(v)
    hessian = lambda v: -q + n * a**2 / cosh(v) ** 2
    first = moment(lambda v: tanh(v) ** 2)
    assert 0 <= first <= lam + 1e-12
    assert abs(1 - first / lam - factor * moment(lambda v: v*tanh(v))) < 1e-12
    assert moment(lambda v: w(v) ** 2) <= lam / (1 - tau*q) + 1e-12
    second = moment(lambda v: score(v)**2) / n
    third = moment(hessian) / n
    cancel = third + alpha * second
    assert abs(cancel - moment(lambda v: w(v)*score(v)) / (n*lam)) < 1e-12
    print(f"{n:>8}  {first:.9f}  {second:.9f}  {third:.9f}  {cancel:.9f}")
    return first, second, third, cancel


if __name__ == "__main__":
    print("s^2=t^2=lambda=1/2. All values use float quadrature.")
    print("       n  E[tanh^2]    E[g^2]/n     E[F'']/n     cancellation")
    for n in (4, 64, 1024, 16384, 262144):
        result = check(n)
    assert max(abs(a - b) for a, b in zip(result, (0.5, 2/9, 2/9, 0))) < 2e-5
    print("PASS integration-by-parts identities and large-block numerical check")

print("RESULT: PASS")
