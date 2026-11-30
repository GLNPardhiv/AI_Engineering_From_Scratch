import random


def generate_data():
    random.seed(42)

    TRUE_W = 3.0
    TRUE_B = 7.0
    N_SAMPLES = 100

    X = [random.uniform(0, 10) for _ in range(N_SAMPLES)]
    y = [TRUE_W * x + TRUE_B + random.gauss(0, 2.0) for x in X]

    print(f"Generated {N_SAMPLES} samples")
    print(f"True relationship: y = {TRUE_W}x + {TRUE_B} (+ noise)")
    print(f"First 5 points: {[(round(X[i], 2), round(y[i], 2)) for i in range(5)]}")

    return X, y, TRUE_W, TRUE_B


X, y, TRUE_W, TRUE_B = generate_data()
