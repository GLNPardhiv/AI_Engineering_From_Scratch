import math
import random

from find_best_split_classification import information_gain  # type: ignore
from find_best_split_regression import variance_reduction  # type: ignore


def _mean(values):
    if len(values) == 0:
        return 0.0
    return sum(values) / len(values)

def majority_vote(labels):
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return max(counts, key=counts.get) # type: ignore


class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, criterion="gini",
                 max_features=None, task="classification"):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.max_features = max_features
        self.task = task
        self.tree = None
        self.feature_importances_ = None
        self.n_features = 0
        self.n_samples = 0

    def fit(self, X, y):
        self.n_features = len(X[0])
        self.feature_importances_ = [0.0] * self.n_features

        self.n_samples = len(X)

        self.tree = self._build(X, y, depth=0)

        total = sum(self.feature_importances_)
        if total > 0:
            self.feature_importances_ = [
                fi / total for fi in self.feature_importances_
            ]

    def predict(self, X):
        return [self._predict_one(x, self.tree) for x in X]

    def _build(self, X, y, depth):
        if self.task == "classification":
            all_same = len(set(y)) == 1
        else:
            all_same = len(set(y)) == 1

        if all_same:
            return {"leaf": True, "value": y[0] if self.task == "classification" else _mean(y)}

        if self.max_depth is not None and depth >= self.max_depth:
            return self._make_leaf(y)

        if len(y) < self.min_samples_split:
            return self._make_leaf(y)

        best_feature, best_threshold, best_gain = self._best_split(X, y)

        if best_feature is None or best_gain <= 0:
            return self._make_leaf(y)

        left_X, left_y, right_X, right_y = self._split_data(
            X, y, best_feature, best_threshold
        )

        if len(left_y) < self.min_samples_leaf or len(right_y) < self.min_samples_leaf:
            return self._make_leaf(y)

        weight = len(y) / self.n_samples
        self.feature_importances_[best_feature] += weight * best_gain # type: ignore

        left_child = self._build(left_X, left_y, depth + 1)
        right_child = self._build(right_X, right_y, depth + 1)

        return {
            "leaf": False,
            "feature": best_feature,
            "threshold": best_threshold,
            "left": left_child,
            "right": right_child,
        }

    def _make_leaf(self, y):
        if self.task == "classification":
            return {"leaf": True, "value": majority_vote(y)}
        else:
            return {"leaf": True, "value": _mean(y)}

    def _best_split(self, X, y):
        best_feature = None
        best_threshold = None
        best_gain = -1.0

        if self.max_features is None:
            feature_indices = list(range(self.n_features))
        elif self.max_features == "sqrt":
            k = max(1, int(math.sqrt(self.n_features)))
            feature_indices = random.sample(range(self.n_features), k)
        elif isinstance(self.max_features, int):
            if self.max_features < 1:
                raise ValueError("max_features must be at least 1 when given as an integer")
            k = min(self.max_features, self.n_features)
            feature_indices = random.sample(range(self.n_features), k)
        else:
            feature_indices = list(range(self.n_features))

        for feature_idx in feature_indices:
            values = sorted(set(X[i][feature_idx] for i in range(len(X))))  # noqa: C401
            if len(values) <= 1:
                continue

            for i in range(len(values) - 1):
                threshold = (values[i] + values[i + 1]) / 2.0
                left_y = [y[j] for j in range(len(X)) if X[j][feature_idx] <= threshold]
                right_y = [y[j] for j in range(len(X)) if X[j][feature_idx] > threshold]

                if len(left_y) < self.min_samples_leaf or len(right_y) < self.min_samples_leaf:
                    continue

                if self.task == "classification":
                    gain = information_gain(y, left_y, right_y, self.criterion)
                else:
                    gain = variance_reduction(y, left_y, right_y)

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    def _split_data(self, X, y, feature, threshold):
        left_X, left_y, right_X, right_y = [], [], [], []
        for i in range(len(X)):
            if X[i][feature] <= threshold:
                left_X.append(X[i])
                left_y.append(y[i])
            else:
                right_X.append(X[i])
                right_y.append(y[i])
        return left_X, left_y, right_X, right_y

    def _predict_one(self, x, node):
        if node["leaf"]:
            return node["value"]
        if x[node["feature"]] <= node["threshold"]:
            return self._predict_one(x, node["left"])
        return self._predict_one(x, node["right"])

    def print_tree(self, node=None, indent=""):
        if node is None:
            node = self.tree
        if node["leaf"]: # type: ignore
            print(f"{indent}Predict: {node['value']}") # type: ignore
            return
        print(f"{indent}Feature {node['feature']} <= {node['threshold']:.4f}?") # type: ignore
        print(f"{indent}  Yes:")
        self.print_tree(node["left"], indent + "    ") # type: ignore
        print(f"{indent}  No:")
        self.print_tree(node["right"], indent + "    ") # type: ignore


# This code defines the constructor (__init__) for a custom DecisionTree class, which sets up the rules (hyperparameters) for how the tree will grow and initializes placeholders to store the trained model.

# Hyperparameters (Rules for Building the Tree)

# • max_depth=None. Sets the maximum number of levels (questions) the tree can grow from the top root node down to the final leaf nodes. If left as None, the tree keeps splitting until every leaf is completely pure or hits another stopping rule.
# • min_samples_split=2. Sets the minimum number of data rows a node must have before it is allowed to split into smaller branches. A node with fewer samples becomes a final leaf.
# • min_samples_leaf=1. Sets the minimum number of data rows that must remain in each resulting child node after a split occurs. If a potential split leaves fewer samples than this number on either side, the split is rejected.
# • criterion="gini". Specifies the mathematical formula used to measure split quality. "gini" calculates Gini impurity to measure how mixed the classes are; alternatives usually include "entropy" (information gain) for classification or "mse" (mean squared error) for regression.
# • max_features=None. Controls how many features (columns) the algorithm considers when looking for the best split at each node. None means it checks all available features, whereas setting a smaller number adds randomness (commonly used in Random Forests).

# Model Attributes (Populated During Training)

# • self.tree = None. Acts as a placeholder to store the actual learned tree structure (the nested nodes, split features, thresholds, and leaf predictions) once the .fit() method is called.
# • self.feature_importances_ = None. Acts as a placeholder to store an array of scores after training, showing how much each feature contributed to reducing impurity across the entire tree. (The trailing underscore is a scikit-learn convention indicating an attribute learned from data).
