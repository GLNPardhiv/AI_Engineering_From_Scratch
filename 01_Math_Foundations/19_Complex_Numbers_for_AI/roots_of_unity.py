import math

from polar_conversion_and_eulers_formula import euler


def roots_of_unity(N):
    return [euler(2 * math.pi * k / N) for k in range(N)]
