"""Household-level iterative proportional updating (IPU)."""
import warnings

import numpy as np

def solve_ipu(A, t, w0, descriptions, max_iterations=1000, tolerance=1e-5, verbose=False):
    """Fit household weights using damped iterative proportional updating."""
    w = w0.copy()
    current_lr = 0.2
    converged = False

    for iteration in range(1, max_iterations + 1):
        max_adjustment = 0.0
        if iteration > 1 and iteration % 25 == 0:
            current_lr = min(1.0, current_lr + 0.1)

        # Process margins in the supplied order.
        for j, target_count in enumerate(t):
            start, end = A.indptr[j:j + 2]
            households = A.indices[start:end]
            counts = A.data[start:end]
            current_sum = np.dot(counts, w[households])

            # A zero weighted total cannot be adjusted proportionally.
            if current_sum == 0:
                continue

            adjustment_factor = (target_count / current_sum) ** current_lr
            if abs(adjustment_factor - 1.0) > 1e-7:
                # Update each contributing household once, regardless of member count.
                w[households] *= adjustment_factor
                max_adjustment = max(max_adjustment, abs(adjustment_factor - 1.0))

        if not np.isfinite(w).all():
            raise FloatingPointError("IPU produced non-finite household weights")
        if verbose and iteration % 100 == 0:
            print(f"Iteration {iteration}: max adj {max_adjustment:.6f}")
        if max_adjustment < tolerance:
            converged = True
            if verbose:
                print(f"Converged at iteration {iteration}")
            break

    # Reporting only: these checks do not modify the fitting or stopping rule.
    if not converged:
        warnings.warn(f"IPU reached {max_iterations} iterations without "
                      f"meeting the adjustment tolerance {tolerance:g}",
                      RuntimeWarning, stacklevel=2)
    predicted = np.asarray(A @ w).reshape(-1)
    scaled = np.abs(predicted - t) / np.maximum(1.0, t)
    lost_support = (t > 0) & (predicted == 0)
    if np.any(lost_support):
        warnings.warn("IPU positive margins have zero fitted support; zero-target "
                      "updates may have eliminated their donors: " +
                      "; ".join(str(descriptions[j]) for j in np.flatnonzero(lost_support)),
                      RuntimeWarning, stacklevel=2)
    if np.any(scaled > 0.05):
        warnings.warn("IPU residual >5% for some margins: " +
                      "; ".join(
                          f"{descriptions[k]} target={t[k]:.2f} "
                          f"fit={predicted[k]:.2f} scaled_error={scaled[k]:.2%}"
                          for k in np.argsort(-scaled)[:5]
                      ), RuntimeWarning, stacklevel=2)
    return w
