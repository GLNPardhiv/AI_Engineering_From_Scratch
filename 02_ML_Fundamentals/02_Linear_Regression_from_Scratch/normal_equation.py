from generate_sample_data import X, y


class LinearRegressionNormal:
    def __init__(self):
        self.w = 0.0
        self.b = 0.0

    def fit(self, X, y):
        n = len(X)
        x_mean = sum(X) / n
        y_mean = sum(y) / n
        numerator = sum((X[i] - x_mean) * (y[i] - y_mean) for i in range(n))
        denominator = sum((X[i] - x_mean) ** 2 for i in range(n))
        self.w = numerator / denominator
        self.b = y_mean - self.w * x_mean
        return self

    def predict(self, X):
        return [self.w * x + self.b for x in X]

    def r_squared(self, X, y):
        predictions = self.predict(X)
        y_mean = sum(y) / len(y)
        ss_res = sum((actual - pred) ** 2 for actual, pred in zip(y, predictions))
        ss_tot = sum((actual - y_mean) ** 2 for actual in y)
        return 1 - (ss_res / ss_tot)

if __name__ == "__main__":
    print("\n=== Normal Equation (Closed-Form) ===")

    model_normal = LinearRegressionNormal()
    model_normal.fit(X, y)

    print(f"Learned: y = {model_normal.w:.4f}x + {model_normal.b:.4f}")
    print(f"R-squared: {model_normal.r_squared(X, y):.4f}")
