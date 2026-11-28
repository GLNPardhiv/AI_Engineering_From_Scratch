import math

from complex_class import Complex


def to_polar(z):
    return z.magnitude(), z.phase()

def from_polar(r, theta):
    return Complex(r * math.cos(theta), r * math.sin(theta))

def euler(theta):
    return Complex(math.cos(theta), math.sin(theta))

if __name__ == "__main__":
    point = Complex(3, 4)
    rotated = point * euler(math.pi / 4)
