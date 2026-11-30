import math
import random


class SoftmaxRegression:
    def __init__(self, n_features, n_classes, learning_rate=0.01):
        self.n_features = n_features
        self.n_classes = n_classes
        self.lr = learning_rate
        self.weights = [[0.0] * n_features for _ in range(n_classes)]
        self.biases = [0.0] * n_classes

    def softmax(self, scores):
        max_score = max(scores)
        exp_scores = [math.exp(s - max_score) for s in scores]
        total = sum(exp_scores)
        return [e / total for e in exp_scores]

    def predict_proba(self, x):
        scores = [
            sum(self.weights[k][j] * x[j] for j in range(self.n_features)) + self.biases[k]
            for k in range(self.n_classes)
        ]
        return self.softmax(scores)

    def predict(self, x):
        probs = self.predict_proba(x)
        return probs.index(max(probs))

    def fit(self, X, y, epochs=1000, print_every=200):
        n = len(y)

        for epoch in range(epochs):
            grad_w = [[0.0] * self.n_features for _ in range(self.n_classes)]
            grad_b = [0.0] * self.n_classes
            total_loss = 0.0

            for i in range(n):
                probs = self.predict_proba(X[i])

                for k in range(self.n_classes):
                    target = 1.0 if y[i] == k else 0.0
                    error = probs[k] - target

                    for j in range(self.n_features):
                        grad_w[k][j] += error * X[i][j]

                    grad_b[k] += error

                true_prob = max(probs[y[i]], 1e-15)
                total_loss -= math.log(true_prob)

            for k in range(self.n_classes):
                for j in range(self.n_features):
                    self.weights[k][j] -= self.lr * (grad_w[k][j] / n)
                self.biases[k] -= self.lr * (grad_b[k] / n)

            if epoch % print_every == 0:
                print(f"  Epoch {epoch:4d} | Loss: {total_loss / n:.4f}")
        return self

    def accuracy(self, X, y):
        correct = sum(1 for i in range(len(y)) if self.predict(X[i]) == y[i])
        return correct / len(y)

if __name__ == "__main__":
    random.seed(42)
    X_3class = []
    y_3class = []

    centers = [(1, 1), (5, 1), (3, 5)]
    for label, (cx, cy) in enumerate(centers):
        for _ in range(50):
            X_3class.append([random.gauss(cx, 0.8), random.gauss(cy, 0.8)])
            y_3class.append(label)

    combined = list(zip(X_3class, y_3class))
    random.shuffle(combined)
    X_3class, y_3class = zip(*combined)
    X_3class = list(X_3class)
    y_3class = list(y_3class)

    split_3 = int(0.8 * len(X_3class))
    X_train_3 = X_3class[:split_3]
    y_train_3 = y_3class[:split_3]
    X_test_3 = X_3class[split_3:]
    y_test_3 = y_3class[split_3:]

    print("\n=== Multi-class Softmax Regression (3 classes) ===")
    softmax_model = SoftmaxRegression(n_features=2, n_classes=3, learning_rate=0.1)
    softmax_model.fit(X_train_3, y_train_3, epochs=1000, print_every=200)
    print(f"\nTrain accuracy: {softmax_model.accuracy(X_train_3, y_train_3):.4f}")
    print(f"Test accuracy:  {softmax_model.accuracy(X_test_3, y_test_3):.4f}")

    print("\nSample predictions:")
    for i in range(5):
        probs = softmax_model.predict_proba(X_test_3[i])
        pred = softmax_model.predict(X_test_3[i])
        print(f"  True: {y_test_3[i]}, Predicted: {pred}, Probs: [{', '.join(f'{p:.3f}' for p in probs)}]")


# Let's trace one single training step (epoch = 0) by hand using a tiny dataset of 2 samples, 2 features, and 3 classes, with learning_rate = 0.1.

# Setup

# • Data (X, y):
# 	• Sample 0: x = [1.0, 2.0], true label y = 0 (Target vector: [1, 0, 0])
# 	• Sample 1: x = [3.0, 1.0], true label y = 2 (Target vector: [0, 0, 1])
# • Initial Parameters:
# 	• weights = [[0, 0], [0, 0], [0, 0]]
# 	• biases = [0, 0, 0]

# Step 1: Forward Pass (predict_proba)

# Since all initial weights and biases are 0, every class gets a raw score of 0 for both samples:
# \(\text{scores}=[0.0,0.0,0.0]\)
# Applying softmax([0, 0, 0]):
# \(\text{probs}=\left[\frac{e^{0}}{e^{0}+e^{0}+e^{0}},\dots \right]=[0.333,0.333,0.333]\)
# Before learning anything, the model guesses a 33.3% chance for every class.

# Step 2: Calculate Errors & Gradients

# The formula error = probs[k] - target tells us how much to nudge each class's score:

# Sample	True Label (y)	Target	Predicted probs	error (probs - target)
# Sample 0 ([1.0, 2.0])	0	[1, 0, 0]	[0.333, 0.333, 0.333]	[-0.667, +0.333, +0.333]
# Sample 1 ([3.0, 1.0])	2	[0, 0, 1]	[0.333, 0.333, 0.333]	[+0.333, +0.333, -0.667]

# Now we accumulate grad_w (error * x) and grad_b (error) across both samples:
# • Class 0 (k = 0):
# 	• grad_w[0] = (-0.667 * [1.0, 2.0]) + (0.333 * [3.0, 1.0]) = [+0.333, -1.000]
# 	• grad_b[0] = -0.667 + 0.333 = -0.333
# • Class 1 (k = 1):
# 	• grad_w[1] = (0.333 * [1.0, 2.0]) + (0.333 * [3.0, 1.0]) = [+1.333, +1.000]
# 	• grad_b[1] = 0.333 + 0.333 = +0.667
# • Class 2 (k = 2):
# 	• grad_w[2] = (0.333 * [1.0, 2.0]) + (-0.667 * [3.0, 1.0]) = [-1.667, 0.000]
# 	• grad_b[2] = 0.333 - 0.667 = -0.333

# Step 3: Update Weights and Biases

# We divide the gradients by n = 2 (average over the batch), multiply by lr = 0.1, and subtract from the current parameters (param -= 0.1 * (grad / 2)):
# • New weights:
# 	• Class 0: [0, 0] - 0.05 * [+0.333, -1.000] = [-0.017, +0.050]
# 	• Class 1: [0, 0] - 0.05 * [+1.333, +1.000] = [-0.067, -0.050]
# 	• Class 2: [0, 0] - 0.05 * [-1.667,  0.000] = [+0.083,  0.000]
# • New biases:
# 	• [0, 0, 0] - 0.05 * [-0.333, +0.667, -0.333] = [+0.017, -0.033, +0.017]

# Step 4: Verify the Improvement (Next Forward Pass)

# If we pass Sample 0 (x = [1.0, 2.0], true label 0) through the updated model:
# • New raw scores:
# 	• Class 0: (-0.017 * 1.0) + (0.050 * 2.0) + 0.017 = +0.100
# 	• Class 1: (-0.067 * 1.0) + (-0.050 * 2.0) - 0.033 = -0.200
# 	• Class 2: (+0.083 * 1.0) + (0.000 * 2.0) + 0.017 = +0.100
# • New softmax probabilities: [0.365, 0.270, 0.365]
# In just one step, Class 0's probability rose from 33.3% to 36.5%, while Class 1 (which never appeared in the training data) dropped to 27.0%. Over 1,000 epochs, those probabilities push close to [1.0, 0.0, 0.0].
