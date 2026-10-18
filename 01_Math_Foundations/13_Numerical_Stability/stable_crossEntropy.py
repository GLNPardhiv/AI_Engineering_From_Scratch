import math

from naive_vs_stable_softmax import softmax_naive  # type: ignore


def cross_entropy_naive(true_class, logits):
    probs = softmax_naive(logits)
    return -math.log(probs[true_class])

def cross_entropy_stable(true_class, logits):
    max_logit = max(logits)
    shifted = [z - max_logit for z in logits]
    log_sum_exp = math.log(sum(math.exp(s) for s in shifted))
    log_prob = shifted[true_class] - log_sum_exp
    return -log_prob

if __name__ == "__main__":
    logits = [2.0, 5.0, 1.0]
    true_class = 1
    print(f"Naive:  {cross_entropy_naive(true_class, logits):.6f}")
    print(f"Stable: {cross_entropy_stable(true_class, logits):.6f}")
