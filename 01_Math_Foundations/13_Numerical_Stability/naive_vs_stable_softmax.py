import math


def softmax_naive(logits):
    exps = [math.exp(z) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def softmax_stable(logits):
    max_logit = max(logits)
    exps = [math.exp(z - max_logit) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

if __name__ == "__main__":
    safe_logits = [2.0, 1.0, 0.1]
    print(f"Naive:  {softmax_naive(safe_logits)}")
    print(f"Stable: {softmax_stable(safe_logits)}")

    dangerous_logits = [100.0, 101.0, 102.0]
    print(f"Stable: {softmax_stable(dangerous_logits)}")
    # softmax_naive(dangerous_logits) would return [nan, nan, nan]
