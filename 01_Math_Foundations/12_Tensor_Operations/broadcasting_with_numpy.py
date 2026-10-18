import numpy as np

activations = np.random.randn(4, 3)
bias = np.array([0.1, 0.2, 0.3])
result = activations + bias

print("Activations:\n", activations)
print("Activations + Bias:\n", result)

images = np.random.randn(2, 3, 4, 4)
scale = np.array([0.5, 1.0, 1.5]).reshape(1, 3, 1, 1)
result = images * scale

print("\nImages:\n", images)
print("\nScale:\n", scale)
print("\nImages * Scale:\n", result)

a = np.array([1, 2, 3]).reshape(-1, 1)
b = np.array([10, 20, 30, 40]).reshape(1, -1)
outer = a * b

print("\nOuter Product:\n", outer)
