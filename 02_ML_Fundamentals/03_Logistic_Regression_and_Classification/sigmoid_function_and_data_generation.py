import math
import random


def generate_data(n=200, seed=42):
    random.seed(seed)
    X = []
    y = []

    for _ in range(n // 2):
        X.append([random.gauss(2, 1), random.gauss(2, 1)])
        y.append(0)

    for _ in range(n // 2):
        X.append([random.gauss(5, 1), random.gauss(5, 1)])
        y.append(1)

    combined = list(zip(X, y))
    random.shuffle(combined)
    X, y = zip(*combined)

    return len(X), list(X), list(y)

N, X, y = generate_data()


def sigmoid(z):
    z = max(-500, min(500, z))
    return 1.0 / (1.0 + math.exp(-z))


if __name__ == "__main__":
    print(f"Generated {len(X)} samples")
    print("First 5 samples:")
    for i in range(5):
        print(f"  Features: [{X[i][0]:.2f}, {X[i][1]:.2f}], Label: {y[i]}")
