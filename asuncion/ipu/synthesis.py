"""Shared household calibration and integerisation."""
import random
import time
from typing import List, Optional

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
    A, t, w0, group_indices, descriptions = build_problem(
        df, census_targets, household_id_col, household_vars, initial_weight_col
    )
    options = dict(max_iterations=int(max_iterations), tolerance=float(tolerance), verbose=verbose)
    if method == "ipu":
        w = solve_ipu(A, t, w0, descriptions, **options)
    else:
        w = solve_entropy(A, t, w0, descriptions, **options)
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


class PopulationSynthesis:
    """Household calibration and category-stratified integerisation."""

    def __init__(
        self,
        max_iterations: int,
        tolerance: float,
        random_seed: Optional[int],
        verbose: bool,
        household_id_col: str = "household_id",
        person_id_col: str = "person_id",
        household_vars: List[str] = None,
        calibration_method: str = "entropy",
    ):
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.verbose = verbose
        self.household_id_col = household_id_col
        self.person_id_col = person_id_col

        self.household_vars = household_vars if household_vars else []
        self.calibration_method = normalize_method(calibration_method)

        if random_seed is not None:
            np.random.seed(random_seed)
            random.seed(random_seed)

        # Dictionary to store execution time for each step
        self._performance_stats = {}

    def _log_performance(self, step_name: str, start_time: float):
        """Record and optionally print execution time for a pipeline step."""
        self._performance_stats[step_name] = time.time() - start_time
        if self.verbose:
            print(
                f"Time for {step_name}: {self._performance_stats[step_name]:.2f} seconds"
            )

    def calibrate_weights(
        self, df, census_targets, initial_weight_col="household_weight", method=None,
    ):
        """Dispatch to the selected household-level calibration solver."""
        return fit_household_weights(
            df, census_targets,
            household_id_col=self.household_id_col,
            household_vars=self.household_vars,
            initial_weight_col=initial_weight_col,
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
            verbose=self.verbose,
            method=self.calibration_method if method is None else method,
        )

    def integerize_weights(
        self, weighted_df: pd.DataFrame, department_id: str = None
    ) -> pd.DataFrame:
        """
        Wrapper that calls the stratified household-aware TRS.
        """
        return self.household_aware_trs(weighted_df, department_id=department_id)

    def household_aware_trs(
        self, weighted_df: pd.DataFrame, department_id: str = None
    ) -> pd.DataFrame:
        """Category-stratified household-aware TRS that replicates by household category."""
        start_time = time.time()

        if self.verbose:
            print("\nConverting household weights to integers (stratified by size)...")

        # Get household category
        df_work = weighted_df.copy()
        # Integerization requires one weight per complete household. Do not
        # silently discard person-level raking adjustments.
        weight_range = df_work.groupby(self.household_id_col)["weight"].agg(["min", "max"])
        if (weight_range["max"] - weight_range["min"] > 1e-7).any():
            raise ValueError("TRS received inconsistent person weights within households")
        hh_data = (
            df_work.groupby(self.household_id_col, as_index=False)
                   .first()[[self.household_id_col, "weight", "household_category"]]
        )

        total_target_hh = int(np.round(hh_data["weight"].sum()))

        if self.verbose:
            print(f"   Starting households: {len(hh_data):,}")
            print(f"   Target households: {total_target_hh:,}")
            print("   Applying category-stratified TRS...")

        # Process each household category stratum separately
        all_replicated = []

        # Use department ID in household IDs to ensure uniqueness across departments
        dept_prefix = f"{department_id}_" if department_id else ""
        replica_counter = 0

        # Calculate target for each category stratum proportionally
        # This ensures sum of targets equals total_target_hh
        category_weights = {}
        for category in sorted(hh_data["household_category"].unique()):
            category_hhs_temp = hh_data[hh_data["household_category"] == category]
            category_weights[category] = category_hhs_temp["weight"].sum()

        total_weight = sum(category_weights.values())
        category_targets = {}
        allocated_so_far = 0

        categories = sorted(category_weights.keys())

        for i, category in enumerate(categories):
            if i == len(categories) - 1:
                # Last category gets remainder to ensure exact total
                category_targets[category] = total_target_hh - allocated_so_far
            else:
                # Proportional allocation
                category_targets[category] = int(
                    np.round(category_weights[category] / total_weight * total_target_hh)
                )
                allocated_so_far += category_targets[category]

        for category in sorted(hh_data["household_category"].unique()):
            # Get households of this category
            category_hhs = hh_data[hh_data["household_category"] == category].copy()

            if len(category_hhs) == 0:
                continue

            # Use pre-calculated proportional target
            target_for_category = category_targets[category]

            # Integer and fractional parts
            category_hhs["int_weight"] = np.floor(category_hhs["weight"]).astype(int)
            category_hhs["frac_weight"] = category_hhs["weight"] - category_hhs["int_weight"]

            # Replicate integer part
            category_hh_ids = category_hhs[self.household_id_col].tolist()
            category_int_weights = category_hhs["int_weight"].tolist()

            for hh_id, int_weight in zip(category_hh_ids, category_int_weights):
                if int_weight > 0:
                    hh_persons = df_work[df_work[self.household_id_col] == hh_id].copy()
                    for rep in range(int_weight):
                        hh_rep = hh_persons.copy()
                        hh_rep[self.household_id_col] = (
                            f"{dept_prefix}hh_{replica_counter:08d}"
                        )
                        replica_counter += 1
                        all_replicated.append(hh_rep)

            # Handle fractional part
            current_count = category_hhs["int_weight"].sum()
            needed_count = target_for_category - current_count

            if needed_count > 0:
                candidates = category_hhs[category_hhs["frac_weight"] > 0].copy()
                if not candidates.empty:
                    # Probability proportional to fractional weight
                    probs = candidates["frac_weight"] / candidates["frac_weight"].sum()
                    n_sample = needed_count  # Sample exactly what we need

                    selected_hh_ids = np.random.choice(
                        candidates[self.household_id_col],
                        size=n_sample,
                        replace=True,  # Allow same HH to be sampled multiple times
                        p=probs,
                    )

                    for hh_id in selected_hh_ids:
                        hh_persons = df_work[
                            df_work[self.household_id_col] == hh_id
                        ].copy()
                        hh_persons[self.household_id_col] = (
                            f"{dept_prefix}hh_{replica_counter:08d}"
                        )
                        replica_counter += 1
                        all_replicated.append(hh_persons)

            if self.verbose:
                category_label = str(category)
                actual_count = current_count + min(
                    needed_count, len(category_hhs[category_hhs["frac_weight"] > 0])
                )
                print(
                    f"     category {category_label}: target={target_for_category}, seed={len(category_hhs):>5,}, output={actual_count:>6,}"
                )

        # Combine all strata
        if all_replicated:
            replicated_df = pd.concat(all_replicated, ignore_index=True)
        else:
            replicated_df = df_work.iloc[
                :0
            ].copy()  # Empty dataframe with same structure

        replicated_df["weight"] = 1.0
        replicated_df = replicated_df.reset_index(drop=True)
        replicated_df["Person ID"] = [
            f"person_{i:08d}" for i in range(len(replicated_df))
        ]

        final_hh_sizes = replicated_df.groupby(self.household_id_col).size()

        if self.verbose:
            print(f"   Final households: {len(final_hh_sizes):,}")
            print(f"   Final population: {len(replicated_df):,}")
            print(f"   Average household size: {final_hh_sizes.mean():.2f}")

        self._log_performance("Category-Stratified TRS", start_time)
        return replicated_df
