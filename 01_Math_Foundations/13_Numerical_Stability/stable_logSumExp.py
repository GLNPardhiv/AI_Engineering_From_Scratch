import math


def logsumexp_naive(values):
    return math.log(sum(math.exp(v) for v in values))

def logsumexp_stable(values):
    c = max(values)
    return c + math.log(sum(math.exp(v - c) for v in values))

if __name__ == "__main__":
    safe = [1.0, 2.0, 3.0]
    print(f"Naive:  {logsumexp_naive(safe):.6f}")
    print(f"Stable: {logsumexp_stable(safe):.6f}")

    large = [500.0, 501.0, 502.0]
    print(f"Stable: {logsumexp_stable(large):.6f}")
    # logsumexp_naive(large) returns inf
