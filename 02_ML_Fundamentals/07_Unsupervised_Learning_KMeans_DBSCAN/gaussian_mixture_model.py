import math
import random

from kmeans_from_scratch import euclidean_distance


def gmm(data, k, max_iterations=100, seed=42):
    random.seed(seed)
    n = len(data)
    d = len(data[0])

    indices = random.sample(range(n), k)
    means = [data[i] for i in indices]
    variances = [1.0] * k
    weights = [1.0 / k] * k

    def gaussian_pdf(x, mean, variance):
        d = len(x)
        coeff = 1.0 / ((2 * math.pi * variance) ** (d / 2))
        exponent = -sum((xi - mi) ** 2 for xi, mi in zip(x, mean)) / (2 * variance)
        return coeff * math.exp(max(exponent, -500))

    for iteration in range(max_iterations):
        responsibilities = []

        for i in range(n):
            probs = []
            for j in range(k):
                probs.append(weights[j] * gaussian_pdf(data[i], means[j], variances[j]))
            total = sum(probs)

            if total == 0:
                total = 1e-300

            responsibilities.append([p / total for p in probs])

        old_means = [list(m) for m in means]

        for j in range(k):
            r_sum = sum(responsibilities[i][j] for i in range(n))
            if r_sum < 1e-10:
                continue

            weights[j] = r_sum / n

            for dim in range(d):
                means[j][dim] = sum(
                    responsibilities[i][j] * data[i][dim] for i in range(n)
                ) / r_sum

            variances[j] = sum(
                responsibilities[i][j]
                * sum((data[i][dim] - means[j][dim]) ** 2 for dim in range(d))
                for i in range(n)
            ) / (r_sum * d)
            variances[j] = max(variances[j], 1e-6)

        shift = sum(
            euclidean_distance(old_means[j], means[j]) for j in range(k)
        )
        if shift < 1e-6:
            print(f"  GMM converged at iteration {iteration + 1}")
            break

    assignments = []
    for i in range(n):
        assignments.append(responsibilities[i].index(max(responsibilities[i])))

    return assignments, means, weights, responsibilities


# This code implements a Gaussian Mixture Model (GMM) from scratch using the Expectation-Maximization (EM) algorithm.
# While K-Means makes "hard" assignments (a point belongs 100% to one cluster), GMM makes "soft" probabilistic assignments by modeling the data as a combination of k overlapping bell curves (Gaussian distributions).

# 1. Initialization

# • means: Picks k random points from your dataset as the initial centers of the clusters.
# • variances: Sets the initial spread (width) of each cluster to 1.0 (assuming spherical clusters where variance is shared across all dimensions).
# • weights: Sets the initial mixing proportions to 1/k, assuming every cluster is equally likely at the start.
# • gaussian_pdf: A helper function that calculates the probability density of a point x belonging to a specific Gaussian distribution. max(exponent, -500) prevents math underflow errors when points are very far from a mean.

# 2. The EM Loop

# Inside for iteration in range(max_iterations):, the algorithm alternates between two steps:

# Step A: Expectation (E-Step)

# • Calculates responsibilities: For every point i and every cluster j, it computes the probability that cluster j generated point i.
# • It multiplies the cluster's overall weight by the gaussian_pdf score, then divides by the total across all clusters so the probabilities for each point sum to 1.0 (e.g., [0.85, 0.15]).

# Step B: Maximization (M-Step)

# Updates each cluster's parameters based on the new responsibilities:
# • r_sum: The "effective" number of points assigned to cluster j.
# • weights[j]: Updates the cluster's overall share of the dataset (r_sum / n).
# • means[j]: Moves the cluster center to the weighted average of all points (points with higher responsibility pull the mean more strongly).
# • variances[j]: Recalculates the cluster's spread based on the weighted squared distances from the new mean. max(..., 1e-6) prevents a cluster from collapsing to zero variance.

# 3. Convergence & Final Output

# • Convergence check: Sums how much the means moved (shift) compared to the previous iteration. If the total movement is under 1e-6, it stops early.
# • assignments: Converts the soft probabilities into hard cluster labels at the very end by picking the cluster index with the highest responsibility for each point.
# • Return values: Returns the hard assignments, the final cluster centers (means), cluster proportions (weights), and the full probability matrix (responsibilities).

# Quick Comparison: K-Means vs. This GMM

# Feature	Your K-Means Code	Your GMM Code
# Assignment Type	Hard (0 or 1)	Soft (e.g., 70% Cluster A, 30% Cluster B)
# Cluster Shape	Assumes equal-sized circles	Can adapt to different cluster sizes (variances) and densities (weights)
# Center Update	Simple average of assigned points	Responsibility-weighted average of all points
