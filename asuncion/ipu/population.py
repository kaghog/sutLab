"""Calibrate and integerise the synthetic population for each area."""
import numpy as np
import pandas as pd

from .synthesis import PopulationSynthesis, normalize_method


def configure(context):
    context.stage("asuncion.ipu.prepare")
    context.stage("asuncion.data.hts.entd.filtered")

    context.config("random_seed", 42)
    context.config("ipu_max_iterations", 1000)
    context.config("ipu_tolerance", 1e-5)
    context.config("ipu_apply_trs", True)
    context.config("population_calibration_method", "entropy")
    context.config("processes")

    context.config("IPU_aggregation_level")

POP_AGE_CLASSES = [
    0, 5, 10, 15, 20, 25, 30, 35, 40, 45,
    50, 55, 60, 65
]

def execute(context):
    census_targets_by_dept = context.stage("asuncion.ipu.prepare")
    df_households_hts, df_persons_hts, _ = context.stage(
        "asuncion.data.hts.entd.filtered"
    )

    # Prepare HTS seed data
    hts_df = df_persons_hts.merge(
        df_households_hts[["household_id", "household_size", "hts_household_district_id", "income_class", "household_income", "number_of_cars", "number_of_motorbikes", "household_weight", "household_job_income", "household_total_income", "is_total_income_complete"]],
        on="household_id",
        how="left",
    )
    hts_df = hts_df.rename(columns={"departement_id":"departement_id_hts"})

    if hts_df["household_size"].isna().any():
        raise ValueError("Some HTS households have no household_size.")
    if hts_df["income_class"].isna().any():
        raise ValueError("Some HTS households have no income_class.")

    # Map HTS ages to Asuncion census population age bins
    hts_df["age_class"] = pd.cut(
        hts_df["age"],
        bins=POP_AGE_CLASSES + [np.inf],
        labels=POP_AGE_CLASSES,
        right=False,
    ).astype(int)

    # Create combined employment x age x sex column for constraint
    if "employed" not in hts_df.columns:
        raise ValueError("HTS data missing 'employed' column")

    # Must match prepare.py's (sex, age_class, employed) target keys.
    hts_df["employment_age_sex"] = list(
        zip(hts_df["sex"], hts_df["age_class"], hts_df["employed"].astype(bool))
    )

    hts_df["aggregation_unit"] = hts_df["hts_household_district_id"]
    hts_df["household_category"] = hts_df["household_size"].apply(lambda x: x if x < 6 else 6)

    print(
        f"HTS seed population: {len(hts_df):,} persons from {len(df_households_hts):,} households"
    )


    # Configuration
    processes = context.config("processes")
    apply_trs = context.config("ipu_apply_trs")
    max_iterations = context.config("ipu_max_iterations")
    tolerance = context.config("ipu_tolerance")
    random_seed = context.config("random_seed")
    calibration_method = normalize_method(context.config("population_calibration_method"))
    aggregation_level = context.config("IPU_aggregation_level")

    # Prepare parallel batches
    departements = sorted(census_targets_by_dept.keys())
    dept_batches = np.array_split(departements, min(processes, len(departements)))

    batches = []
    random = np.random.RandomState(random_seed)
    random_seeds = random.randint(10000, size=len(dept_batches))

    for batch_idx, dept_batch in enumerate(dept_batches):
        batch_targets = {
            dept_id: census_targets_by_dept[dept_id] for dept_id in dept_batch
        }
        batches.append((batch_targets, random_seeds[batch_idx]))

    # Calibrate household weights in parallel
    print(
        f"Running {calibration_method} on {len(batches)} parallel batches for {len(departements)} departements..."
    )
    final_population_list = []

    with context.progress(label=f"Running {calibration_method} by departement", total=len(departements)):
        with context.parallel(
            processes=min(processes, len(batches)),
            data=dict(
                hts_df=hts_df,
                apply_trs=apply_trs,
                max_iterations=max_iterations,
                tolerance=tolerance,
                calibration_method=calibration_method,
                aggregation_level=aggregation_level,
            ),
        ) as parallel:
            for batch_result in parallel.imap_unordered(process_ipu_batch, batches):
                final_population_list.extend(batch_result)

    # Combine all areas
    if final_population_list:
        full_synthetic_pop = pd.concat(final_population_list, ignore_index=True)

        print(f"\n{'=' * 70}")
        print(f"{calibration_method.upper()} SYNTHESIS COMPLETE")
        print(f"{'=' * 70}")
        print(f"Total synthetic population: {len(full_synthetic_pop):,} persons")
        print(f"Total households: {full_synthetic_pop['household_id'].nunique():,}")
        print(f"Departements covered: {full_synthetic_pop[context.config('IPU_aggregation_level')].nunique()}")

        return full_synthetic_pop
    else:
        print("WARNING: No population synthesized!")
        return pd.DataFrame()


def process_ipu_batch(context, arguments):
    """
    Process a batch of departements in parallel.
    Each worker processes multiple departements sequentially.
    """
    census_targets_by_dept, random_seed = arguments

    hts_df = context.data("hts_df")
    apply_trs = context.data("apply_trs")
    max_iterations = context.data("max_iterations")
    tolerance = context.data("tolerance")
    calibration_method = context.data("calibration_method")
    aggregation_level = context.data("aggregation_level")

    # Household-level calibration variables.
    household_vars = ["household_category", "aggregation_unit"]

    synthesizer = PopulationSynthesis(
        max_iterations=max_iterations,
        tolerance=tolerance,
        random_seed=random_seed,
        household_id_col="household_id",
        person_id_col="person_id",
        household_vars=household_vars,
        verbose=False,
        calibration_method=calibration_method,
    )

    batch_results = []

    for dept_id in sorted(census_targets_by_dept.keys()):
        dept_targets = census_targets_by_dept[dept_id]

        # Preserve the supplied calibration margin order.
        census_targets = {}

        # A joint employment × age × sex margin contains both the workforce
        # and population age/sex distribution. Avoid replacing it with
        # separate marginal constraints: those cannot enforce employment.
        census_targets["employment_age_sex"] = dept_targets["employment"]

        # Household-size and donor-origin constraints.
        census_targets["household_category"] = dept_targets["household_category"]

        census_targets["aggregation_unit"] = dept_targets["aggregation_unit"]

        # Explicitly constrain total residents
        census_targets["total_population"] = {
            "all": sum(dept_targets["age_sex"].values())
        }

        # Include total constraints if present
        if "total_households" in dept_targets:
            census_targets["total_households"] = dept_targets["total_households"]
        if "total_population" in dept_targets:
            census_targets["total_population"] = dept_targets["total_population"]

        # Each area starts from the full HTS donor pool and original survey weights.
        try:
            weighted_df = synthesizer.calibrate_weights(
                df=hts_df,
                census_targets=census_targets,
                initial_weight_col="household_weight",
            )

            diagnostics = weighted_df.attrs["calibration"]
            print(f"{calibration_method} area {dept_id}: "
                  f"mean scaled error={diagnostics['mean_scaled_error']:.2%}, "
                  f"max scaled error={diagnostics['max_scaled_error']:.2%}, "
                  f"targets met={diagnostics['targets_met']}")

            weighted_employment = np.average(
                weighted_df["employed"].astype(float),
                weights=weighted_df["weight"],
            )
            target_employed = sum(float(v) for (sex, age, employed), v
                                  in dept_targets["employment"].items() if employed)
            target_people = sum(float(v) for (sex, age), v
                                in dept_targets["age_sex"].items())
            print(f"{calibration_method} area {dept_id}: census employed "
                  f"{target_employed / target_people:.2%}, "
                  f"weighted {calibration_method} {weighted_employment:.2%}")

            # Integerize (Create Synthetic Population)
            if apply_trs:
                final_df = synthesizer.integerize_weights(
                    weighted_df, department_id=dept_id
                )
                target_pop = sum(dept_targets["age_sex"].values())
                target_hh = sum(dept_targets["household_category"].values())

                weighted_pop = weighted_df["weight"].sum()
                weighted_hh = (
                    weighted_df.groupby("household_id")["weight"].first().sum()
                )

                final_pop = len(final_df)
                final_hh = final_df["household_id"].nunique()

                print(f"\nDepartment {dept_id}")
                print(f"{'':20s} {'Census':>12s} {calibration_method:>12s} {'Final':>12s}")
                print(f"{'Population':20s} {target_pop:12.0f} {weighted_pop:12.0f} {final_pop:12d}")
                print(f"{'Households':20s} {target_hh:12.0f} {weighted_hh:12.0f} {final_hh:12d}")

                print(f"{calibration_method} population error: {(weighted_pop / target_pop - 1) * 100:+.2f}%")
                print(f"Final population error: {(final_pop / target_pop - 1) * 100:+.2f}%")

                final_employment = final_df["employed"].astype(float).mean()
                print(f"{calibration_method} area {dept_id}: final integerized employed "
                      f"{final_employment:.2%}")
                if final_hh < target_hh * 0.5:  # Less than 50% of target
                    print(
                        f"WARNING: Dept {dept_id} TRS under-generated: target={target_hh}, actual={final_hh} ({final_hh / target_hh * 100:.1f}%)"
                    )
            else:
                final_df = weighted_df.copy()

            # Add departement ID to result
            final_df[aggregation_level] = dept_id

            batch_results.append(final_df)
            context.progress.update()

        except Exception as e:
            raise RuntimeError(
                f"{calibration_method} calibration/synthesis failed in area {dept_id}: {e}"
            ) from e

    return batch_results
