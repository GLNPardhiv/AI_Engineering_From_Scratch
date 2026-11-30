from logistic_regression_from_scratch import LogisticRegression
from sigmoid_function_and_data_generation import N, X, y


class ClassificationMetrics:
    def __init__(self, y_true, y_pred):
        self.tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
        self.tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
        self.fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
        self.fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    def accuracy(self):
        total = self.tp + self.tn + self.fp + self.fn
        return (self.tp + self.tn) / total if total > 0 else 0

    def precision(self):
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 0

    def recall(self):
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 0

    def f1(self):
        p = self.precision()
        r = self.recall()
        return 2 * p * r / (p + r) if (p + r) > 0 else 0

    def print_confusion_matrix(self):
        print("\n  Confusion Matrix:")
        print("                  Predicted")
        print("                  Pos   Neg")
        print(f"  Actual Pos     {self.tp:4d}  {self.fn:4d}")
        print(f"  Actual Neg     {self.fp:4d}  {self.tn:4d}")

    def print_report(self):
        self.print_confusion_matrix()
        print(f"\n  Accuracy:  {self.accuracy():.4f}")
        print(f"  Precision: {self.precision():.4f}")
        print(f"  Recall:    {self.recall():.4f}")
        print(f"  F1 Score:  {self.f1():.4f}")


if __name__ == "__main__":
    split = int(0.8 * N)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print("\n=== Training Logistic Regression ===")
    model = LogisticRegression(n_features=2, learning_rate=0.1)
    model.fit(X_train, y_train, epochs=1000, print_every=200)

    print(f"\nTrain accuracy: {model.accuracy(X_train, y_train):.4f}")
    print(f"Test accuracy:  {model.accuracy(X_test, y_test):.4f}")
    print(f"Weights: [{model.weights[0]:.4f}, {model.weights[1]:.4f}]")
    print(f"Bias: {model.bias:.4f}")

    y_pred_test = [model.predict(x) for x in X_test]
    print("\n=== Classification Report (Test Set) ===")
    metrics = ClassificationMetrics(y_test, y_pred_test)
    metrics.print_report()
