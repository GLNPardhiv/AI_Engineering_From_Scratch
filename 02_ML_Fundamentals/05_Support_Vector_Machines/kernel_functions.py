import math


def vec_norm(a):
    return math.sqrt(dot(a, a))

def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def vec_sub(a, b):
    return [ai - bi for ai, bi in zip(a, b)]


def linear_kernel(x, z):
    return dot(x, z)

def polynomial_kernel(x, z, degree=3, c=1.0):
    return (dot(x, z) + c) ** degree

def rbf_kernel(x, z, gamma=0.5):
    diff = vec_sub(x, z)
    return math.exp(-gamma * dot(diff, diff))
