"""Penalised relative entropy minimisation (L-BFGS-B)."""
import warnings
import numpy as np
from scipy.optimize import minimize


def solve_entropy(A, t, w0, descriptions, max_iterations=1000, tolerance=1e-5, verbose=False):
    """Fit household weights by relative entropy minimisation with soft margins."""
    # Positive penalty scales permit deviations from incompatible targets.
    slack = np.maximum(0.10, 0.0005 * t)
    penalty = slack ** 2

    def f_and_g(lam):
        log_ratio = A.T @ lam
        # Clip only for numerical safety; reasonable solutions stay far away.
        weight = w0 * np.exp(np.clip(log_ratio, -30, 30))
        obj = float(weight.sum() - np.dot(t, lam) + .5 * np.dot(penalty, lam * lam))
        grad = np.asarray(A @ weight - t + penalty * lam).reshape(-1)
        return obj, grad

    result = minimize(f_and_g, np.zeros(len(t)), method="L-BFGS-B", jac=True,
                      options={"maxiter":int(max_iterations),"ftol":1e-13,
                               "gtol": min(float(tolerance), 1e-6),"maxls":40})
    log_ratio = A.T @ result.x
    w = w0 * np.exp(np.clip(log_ratio, -30, 30))
    if np.any(np.abs(log_ratio) >= 30):
        warnings.warn("Entropy solution reached exponential clipping; "
                      "the objective and gradient may be inconsistent.",
                      RuntimeWarning, stacklevel=2)
    if not np.isfinite(w).all():
        raise FloatingPointError("Entropy calibration produced non-finite weights")
    predicted = np.asarray(A @ w).reshape(-1)
    abs_error = np.abs(predicted-t)
    # Scale by true target, with floor to avoid huge relative percentages at zero.
    rel_error = abs_error / np.maximum(1, t)
    if verbose:
        print(f"Entropy calibration: success={result.success}, optimizer={result.message}")
        for order in np.argsort(-abs_error)[:10]:
            print(f"  {descriptions[order]} target={t[order]:.2f} "
                  f"fit={predicted[order]:.2f} error={abs_error[order]:.2f}")
        print(f"Max abs residual: {abs_error.max():.2f}, "
              f"mean abs residual: {abs_error.mean():.2f}")
    if not result.success:
        warnings.warn(f"Household calibration optimizer did not converge: {result.message}")
    if np.any(rel_error > 0.05):
        bad = np.argsort(-rel_error)[:5]
        warnings.warn("Household calibration residual >5% for some margins: "
                      + "; ".join(f"{descriptions[k]} target={t[k]:.2f} fit={predicted[k]:.2f}"
                                  for k in bad if rel_error[k] > 0.05))
    return w
