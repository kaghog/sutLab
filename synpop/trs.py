"""Category-stratified household-aware truncate, replicate, sample (TRS)."""
import numpy as np
import pandas as pd


def household_aware_trs(
    weighted_df: pd.DataFrame, area_id=None, household_id_col="household_id",
    category_col="household_category", verbose=False, replace=False
) -> pd.DataFrame:
    """Category-stratified household-aware TRS that replicates by household category."""
    if not isinstance(replace, (bool, np.bool_)):
        raise ValueError("replace must be a Boolean")
    if verbose:
        print("\nConverting household weights to integers (stratified by size)...")

    # Get household category
    df_work = weighted_df.copy()
    # Integerization requires one weight per complete household. Do not
    # silently discard person-level raking adjustments.
    weight_range = df_work.groupby(household_id_col)["weight"].agg(["min", "max"])
    if (weight_range["max"] - weight_range["min"] > 1e-7).any():
        raise ValueError("TRS received inconsistent person weights within households")
    hh_data = (
        df_work.groupby(household_id_col, as_index=False)
               .first()[[household_id_col, "weight", category_col]]
    )

    total_target_hh = int(np.round(hh_data["weight"].sum()))

    if verbose:
        print(f"   Starting households: {len(hh_data):,}")
        print(f"   Target households: {total_target_hh:,}")
        print("   Applying category-stratified TRS...")

    # Process each household category stratum separately
    all_replicated = []

    # Prefix household IDs with the synthesis area.
    area_prefix = f"{area_id}_" if area_id is not None and area_id != "" else ""
    replica_counter = 0

    # Calculate target for each category stratum proportionally
    # This ensures sum of targets equals total_target_hh
    category_weights = {}
    for category in sorted(hh_data[category_col].unique()):
        category_hhs_temp = hh_data[hh_data[category_col] == category]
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

    for category in sorted(hh_data[category_col].unique()):
        # Get households of this category
        category_hhs = hh_data[hh_data[category_col] == category].copy()

        if len(category_hhs) == 0:
            continue

        # Use pre-calculated proportional target
        target_for_category = category_targets[category]

        # Integer and fractional parts
        category_hhs["int_weight"] = np.floor(category_hhs["weight"]).astype(int)
        category_hhs["frac_weight"] = category_hhs["weight"] - category_hhs["int_weight"]

        # Replicate integer part
        category_hh_ids = category_hhs[household_id_col].tolist()
        category_int_weights = category_hhs["int_weight"].tolist()

        for hh_id, int_weight in zip(category_hh_ids, category_int_weights):
            if int_weight > 0:
                hh_persons = df_work[df_work[household_id_col] == hh_id].copy()
                for rep in range(int_weight):
                    hh_rep = hh_persons.copy()
                    hh_rep[household_id_col] = (
                        f"{area_prefix}hh_{replica_counter:08d}"
                    )
                    replica_counter += 1
                    all_replicated.append(hh_rep)

        # Handle fractional part
        current_count = category_hhs["int_weight"].sum()
        needed_count = target_for_category - current_count

        sampled_count = 0
        if needed_count > 0:
            candidates = category_hhs[category_hhs["frac_weight"] > 0].copy()
            if not candidates.empty:
                # Probability proportional to fractional weight
                probs = candidates["frac_weight"] / candidates["frac_weight"].sum()
                n_sample = needed_count  # Sample exactly what we need

                if not replace and n_sample > len(candidates):
                    raise ValueError(
                        f"TRS category {category}: cannot sample {n_sample} households "
                        f"without replacement from {len(candidates)} fractional candidates"
                    )
                selected_hh_ids = np.random.choice(
                    candidates[household_id_col],
                    size=n_sample,
                    replace=replace,  # With replacement permits repeated fractional selections
                    p=probs,
                )

                sampled_count = len(selected_hh_ids)
                for hh_id in selected_hh_ids:
                    hh_persons = df_work[
                        df_work[household_id_col] == hh_id
                    ].copy()
                    hh_persons[household_id_col] = (
                        f"{area_prefix}hh_{replica_counter:08d}"
                    )
                    replica_counter += 1
                    all_replicated.append(hh_persons)

        if verbose:
            category_label = str(category)
            actual_count = current_count + sampled_count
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

    final_hh_sizes = replicated_df.groupby(household_id_col).size()

    if verbose:
        print(f"   Final households: {len(final_hh_sizes):,}")
        print(f"   Final population: {len(replicated_df):,}")
        print(f"   Average household size: {final_hh_sizes.mean():.2f}")

    return replicated_df
