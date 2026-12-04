import numpy as np


class DecisionStump:
    def __init__(self):
        self.feature_idx = None
        self.threshold = None
        self.polarity = 1
        self.alpha = None

    def fit(self, X, y, weights):
        n_samples, n_features = X.shape
        best_error = float("inf")

        for f in range(n_features):
            thresholds = np.unique(X[:, f])
            for thresh in thresholds:
                for polarity in [1, -1]:
                    pred = np.ones(n_samples)
                    pred[polarity * X[:, f] < polarity * thresh] = -1
                    error = np.sum(weights[pred != y])
                    if error < best_error:
                        best_error = error
                        self.feature_idx = f
                        self.threshold = thresh
                        self.polarity = polarity

    def predict(self, X):
        n = X.shape[0]
        pred = np.ones(n)
        idx = self.polarity * X[:, self.feature_idx] < self.polarity * self.threshold # type: ignore
        pred[idx] = -1
        return pred


# This Python code defines the blueprint for a Decision Stump, which is a one-level decision tree (a single split) commonly used as a "weak learner" in boosting algorithms like AdaBoost.

# Line-by-Line Breakdown

# • class DecisionStump: Defines a new custom object type representing a single-split decision tree.
# • def __init__(self): The constructor method that runs automatically when a new DecisionStump is created, setting up its initial blank state before training.
# • self.feature_idx = None Stores the column index of the single best feature (attribute) chosen to make the split. It starts as None because the model hasn't been trained yet.
# • self.threshold = None Stores the specific cutoff value for that feature. During prediction, data points are compared against this number (e.g., feature_value < threshold).
# • self.polarity = 1 Controls the direction of the inequality (1 or -1). For example:
# 	• If polarity == 1: predict class -1 when feature < threshold, else 1.
# 	• If polarity == -1: predict class -1 when feature > threshold, else 1.
# • self.alpha = None Stores the stump's "amount of say" or voting weight in an ensemble (specifically AdaBoost). More accurate stumps receive a higher alpha value when combining predictions.


# This fit method trains the Decision Stump using a brute-force search to find the single best feature, threshold, and split direction that minimizes weighted classification error.

# Step-by-Step Breakdown

# 1. Setup
# 	• n_samples, n_features = X.shape: Extracts the number of rows (samples) and columns (features) from the input dataset X.
# 	• best_error = float("inf"): Initializes the lowest error found so far to infinity so that any valid split will beat it on the first check.
# 2. Exhaustive Search Loops
# 	• for f in range(n_features): Iterates through every column (feature) in the dataset.
# 	• thresholds = np.unique(X[:, f]) Finds all unique values in the current feature column to use as candidate split points.
# 	• for thresh in thresholds: Tests each unique value as a potential cutoff.
# 	• for polarity in [1, -1]: Tests both directions of the split (whether values below or above the threshold get classified as -1).
# 3. Making Predictions & Calculating Weighted Error
# 	• pred = np.ones(n_samples) Starts by assuming every sample belongs to class 1.
# 	• pred[polarity * X[:, f] < polarity * thresh] = -1 Flips predictions to -1 based on the polarity:
# 		• When polarity == 1: checks X[:, f] < thresh.
# 		• When polarity == -1: checks -X[:, f] < -thresh, which is mathematically identical to X[:, f] > thresh.
# 	• error = np.sum(weights[pred != y]) Calculates the weighted error by summing the weights of only the misclassified samples (pred != y). In AdaBoost, misclassified points from previous rounds carry higher weights, forcing this stump to prioritize getting them right.
# 4. Saving the Best Split
# 	• if error < best_error: If the current combination produces a lower weighted error than any seen so far, it updates best_error and saves the winning feature_idx, threshold, and polarity on the object (self).


# This predict method uses the optimal split parameters learned during fit to classify new data points into either 1 or -1.

# Line-by-Line Breakdown

# • n = X.shape[0] Gets the number of samples (rows) in the input dataset X.
# • pred = np.ones(n) Creates a 1D array of length n filled with 1s, serving as the default prediction for every sample.
# • idx = self.polarity * X[:, self.feature_idx] < self.polarity * self.threshold Creates a boolean mask (True/False array) identifying which samples fall on the -1 side of the split:
# 	• It selects only the single winning feature column (X[:, self.feature_idx]).
# 	• If self.polarity == 1, it evaluates feature_value < self.threshold.
# 	• If self.polarity == -1, multiplying both sides by -1 flips the inequality to feature_value > self.threshold.
# 	• (Note: # type: ignore is simply a hint telling static type checkers like Mypy to ignore warnings about self.feature_idx and self.threshold initially being typed as None in __init__.)
# • pred[idx] = -1 Uses the boolean mask to set the prediction to -1 wherever the condition is True.
# • return pred Returns the final array of 1s and -1s.
