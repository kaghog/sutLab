"""Shared household calibration and distribution counting."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .entropy import solve_entropy
from .ipu import solve_ipu


def build_problem(df, census_targets, household_id_col="household_id",
                  household_vars=("household_category",),
                  initial_weight_col="household_weight"):
    """Build the same frequency matrix and initial weights for either solver."""
    if df.empty:
        raise ValueError("Cannot calibrate an empty population")
    if household_id_col not in df or initial_weight_col not in df:
        raise ValueError("Missing household identifier or initial household weight")
    if df[household_id_col].isna().any():
        raise ValueError("Null household identifiers")

    group_indices, households = pd.factorize(df[household_id_col], sort=False)
    H = len(households)
    n_people = len(df)
    seed = pd.to_numeric(df[initial_weight_col], errors="coerce").to_numpy(float)
    if not np.isfinite(seed).all() or (seed <= 0).any():
        raise ValueError("Initial household expansion weights must be finite and positive")
    household_weights = (
        np.bincount(group_indices, weights=seed, minlength=H) /
        np.bincount(group_indices, minlength=H)
    )
    # All members of a donor household must share its survey weight.
    if np.any(abs(seed - household_weights[group_indices]) > 1e-6 * np.maximum(1, seed)):
        raise ValueError("Person records from one household have differing seed weights")
    w0 = household_weights
    if not census_targets:
        raise ValueError("No census targets")
    # Normalize the survey expansion factors to the target sampled household count.
    hh_targets = [census_targets[v] for v in household_vars if v in census_targets]
    if hh_targets:
        total_hh = float(sum(hh_targets[0].values()))
        if np.isfinite(total_hh) and total_hh > 0:
            w0 = w0 * (total_hh / w0.sum())

    rows, targets, descriptions = [], [], []
    hh_sizes = np.bincount(group_indices, minlength=H)

    for var, categories in census_targets.items():
        if var in ("total_households", "total_population"):
            vals = categories.values() if isinstance(categories, dict) else [categories]
            values = list(vals)
            if len(values) != 1:
                raise ValueError(f"{var} must contain exactly one target")
            row = np.ones(H) if var == "total_households" else hh_sizes.astype(float)
            target = float(values[0])
            if not np.isfinite(target) or target < 0:
                raise ValueError(f"Invalid target for {var}: {target}")
            rows.append(row)
            targets.append(target)
            descriptions.append((var, "total"))
            continue
        if var not in df:
            raise ValueError(f"Margin variable {var!r} is missing")
        if not isinstance(categories, dict):
            raise ValueError(f"Margin {var!r} must map categories to target counts")
        if df[var].isna().any():
            raise ValueError(f"Missing category in margin variable {var!r}")
        values = df[var].tolist()
        if var in household_vars:
            # Require household-level categories to be constant across members.
            first_by_hh = {}
            for h, cat in zip(group_indices, values):
                if h in first_by_hh and first_by_hh[h] != cat:
                    raise ValueError(f"Household-level variable {var} differs within a household")
                first_by_hh[h] = cat
            values_by_hh = [first_by_hh[h] for h in range(H)]
        for category, value in categories.items():
            target = float(value)
            if not np.isfinite(target) or target < 0:
                raise ValueError(f"Invalid target for {var}={category}: {value}")
            if var in household_vars:
                row = np.fromiter((v == category for v in values_by_hh), dtype=float, count=H)
            else:
                match = np.fromiter((v == category for v in values), dtype=bool, count=n_people)
                row = np.bincount(group_indices[match], minlength=H).astype(float)
            if row.sum() == 0:
                if target > 0:
                    raise ValueError(f"Positive census target has zero seed coverage: {var}={category}: {target}")
                continue
            rows.append(row)
            targets.append(target)
            descriptions.append((var, category))

    if not rows:
        raise ValueError("No valid margins to calibrate")
    A = csr_matrix(np.stack(rows, axis=0))
    t = np.asarray(targets, dtype=float)
    return A, t, w0, group_indices, tuple(descriptions)


def normalize_method(method):
    if not isinstance(method, str) or method.lower() not in ("ipu", "entropy", "max_entropy"):
        raise ValueError("population_calibration_method must be 'ipu' or 'entropy' ('max_entropy' alias)")
    return "entropy" if method.lower() == "max_entropy" else method.lower()


def fit_household_weights(df, census_targets, household_id_col="household_id",
                          household_vars=("household_category",),
                          initial_weight_col="household_weight", max_iterations=1000,
                          tolerance=1e-5, verbose=False, method="entropy"):
    """Calibrate one weight per household and assign it to every member."""
    method = normalize_method(method)
    if isinstance(max_iterations, bool) or int(max_iterations) != max_iterations or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")

    # Build the sparse household-by-margin frequency matrix and initial weights.
    A, t, w0, group_indices, descriptions = build_problem(
        df, census_targets, household_id_col, household_vars, initial_weight_col
    )

    # Select the solver and run it with the specified options. The returned weights are one per household.
    options = dict(max_iterations=int(max_iterations), tolerance=float(tolerance), verbose=verbose)
    if method == "ipu":
        w = solve_ipu(A, t, w0, descriptions, **options)
    elif method == "entropy":
        w = solve_entropy(A, t, w0, descriptions, **options)
    else:
        raise ValueError(f"Unknown population calibration method: {method}")

    # Check that the returned weights are valid and assign them to every member of the household.
    if not np.isfinite(w).all() or (w < 0).any() or not np.any(w > 0):
        raise ValueError(f"{method} produced invalid or all-zero household weights")
    result = df.copy()
    result["weight"] = w[group_indices]
    scaled = np.abs(np.asarray(A @ w).reshape(-1) - t) / np.maximum(1.0, t)
    result.attrs["calibration"] = {
        "method": method,
        "mean_scaled_error": float(scaled.mean()),
        "max_scaled_error": float(scaled.max()),
        "targets_met": bool(scaled.max() <= tolerance),
    }
    return result


def area_references(prepared, area):
    """Combine fitted and validation-only margins without changing solver inputs."""
    targets = prepared["targets"][area]
    extra = prepared.get("validation_targets", {}).get(area, {})
    if targets.keys() & extra.keys():
        raise ValueError("A reference cannot be both calibrated and validation-only")
    return {**targets, **extra}


def count_distributions(df, references, definitions, household_id_col):
    """Count weighted persons or households by the declared category keys.

    After TRS each person/household has weight 1. Before TRS these are fractional
    counts. Donor household IDs need only be unique within the synthesis area.
    """
    hh = df.drop_duplicates(household_id_col)
    counts = {}
    for name in references:
        definition = definitions[name]
        level = definition["level"]
        if level not in ("person", "household"):
            raise ValueError(f"Invalid level for {name}: {level}")
        frame = hh if level == "household" else df
        if name in ("total_population", "total_households"):
            counts[name] = {"all": float(frame["weight"].sum())}
            continue
        columns = definition.get("columns", [name])
        if not columns or frame[columns].isna().any().any():
            raise ValueError(f"Missing validation category for {name}")
        grouper = columns[0] if len(columns) == 1 else columns
        if level == "household" and not df.empty:
            if (df.groupby(household_id_col, sort=False)[columns].nunique() > 1).any().any():
                raise ValueError(f"Household reference {name} varies within a household")
        counts[name] = frame.groupby(grouper, sort=False, observed=True)["weight"].sum().to_dict()
    return counts
