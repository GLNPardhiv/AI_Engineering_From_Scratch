from computing_bias2_variance_decomposition import bias_variance_decomposition


def demo_regularization_sweep():
    print()
    print("=" * 70)
    print("REGULARIZATION SWEEP (Ridge alpha vs Bias/Variance)")
    print("Fixed degree=15, sweeping alpha from 0.001 to 100")
    print("=" * 70)
    print()

    alphas = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]

    print(f"  {'Alpha':>10}  {'Bias^2':>10}  {'Variance':>10}  {'Total':>10}  {'Dominant':>12}")
    print(f"  {'-' * 60}")

    best_alpha = None
    best_total = float("inf")

    for alpha in alphas:
        results = bias_variance_decomposition([15], lam=alpha, n_bootstrap=200)
        r = results[15]
        dominant = "BIAS" if r["bias_sq"] > r["variance"] else "VARIANCE"
        print(
            f"  {alpha:>10.3f}  {r['bias_sq']:>10.4f}  {r['variance']:>10.4f}  "
            f"{r['total_error']:>10.4f}  {dominant:>12}"
        )
        if r["total_error"] < best_total:
            best_total = r["total_error"]
            best_alpha = alpha

    print()
    print(f"Optimal alpha: {best_alpha}")
    print(f"  Total error at optimal: {best_total:.4f}")
    print()
    print("Small alpha: variance dominates (model is unconstrained, fits noise)")
    print("Large alpha: bias dominates (model is over-constrained, misses signal)")
    print("Optimal alpha balances both, sitting at the bottom of the U-curve.")
