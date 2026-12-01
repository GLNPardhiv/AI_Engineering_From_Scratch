from distance_functions import l2_distance


class KNN:
    def __init__(self, k=5, distance_fn=l2_distance, weighted=False, task="classification"):
        self.k = k
        self.distance_fn = distance_fn
        self.weighted = weighted
        self.task = task
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = list(X)
        self.y_train = list(y)

    def predict(self, X):
        return [self._predict_one(x) for x in X]

    def _predict_one(self, x):
        distances = []
        for i in range(len(self.X_train)): # type: ignore
            d = self.distance_fn(x, self.X_train[i]) # type: ignore
            distances.append((d, self.y_train[i])) # type: ignore

        distances.sort(key=lambda pair: pair[0])
        neighbors = distances[: self.k]

        if self.task == "classification":
            return self._classify(neighbors)

        return self._regress(neighbors)

    def _classify(self, neighbors):
        if self.weighted:
            votes = {}
            for dist, label in neighbors:
                w = 1.0 / (dist + 1e-10)
                votes[label] = votes.get(label, 0) + w
        else:
            votes = {}
            for _, label in neighbors:
                votes[label] = votes.get(label, 0) + 1
        return max(votes, key=votes.get) # type: ignore

    def _regress(self, neighbors):
        if self.weighted:
            w_sum = 0.0
            val_sum = 0.0

            for dist, val in neighbors:
                w = 1.0 / (dist + 1e-10)
                val_sum += w * val
                w_sum += w
            return val_sum / w_sum if w_sum > 0 else 0.0

        return sum(val for _, val in neighbors) / len(neighbors)

    def predict_with_neighbors(self, x):
        distances = []
        for i in range(len(self.X_train)): # type: ignore
            d = self.distance_fn(x, self.X_train[i]) # type: ignore
            distances.append((d, i, self.y_train[i])) # type: ignore

        distances.sort(key=lambda t: t[0])
        neighbors = distances[: self.k]

        prediction = self._predict_one(x)
        return prediction, neighbors

