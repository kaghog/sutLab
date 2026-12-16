"""Prepare Asunción-specific donor records and census/reference targets."""
import numpy as np
import pandas as pd

def configure(context):
    context.stage("asuncion.data.census.population")
    context.stage("asuncion.data.census.households")
    context.stage("asuncion.data.census.employment")
    context.stage("asuncion.data.census.income")
    context.config("sampling_rate", 1.0)
    context.config("synpop_aggregation_level")
    context.stage("asuncion.data.hts.entd.filtered")


def prepare_census_targets(context):

    aggregation_level = context.config("synpop_aggregation_level")


    df_population = context.stage("asuncion.data.census.population")
    df_households = context.stage("asuncion.data.census.households")
    df_employment = context.stage("asuncion.data.census.employment")
    df_income = context.stage("asuncion.data.census.income")

    sampling_rate = context.config("sampling_rate")




    aggregation_areas = sorted(df_population[aggregation_level].unique())

    print(f"Preparing census targets for {len(aggregation_areas)} {aggregation_level[:-3]}s...")

    # ------------------------------------------------------------------
    # Population → employment age-bin mapping (lower bound representation)
    # ------------------------------------------------------------------
    # it is actually matching 1:1 except people with age<15
    
    AGE_BIN_MAPPING = {
        0: 0,
        5: 0,
        10: 0,
        15: 15,
        20: 20,
        25: 25,
        30: 30,
        35: 35,
        40: 40,
        45: 45,
        50: 50,
        55: 55,
        60: 60,
        65: 65,
    }
    # add empty rows of employment for persons younger than 15
    df_employment_young = df_employment[df_employment['age_class'] == 15].copy()
    df_employment_young['weight'] = 0
    df_employment_young['age_class'] = 0

    df_employment = pd.concat([df_employment, df_employment_young])

    # ------------------------------------------------------------------------

    targets_by_aggregation_area = {}

    for aggregation_area_id in aggregation_areas:
        targets_by_aggregation_area[aggregation_area_id] = {}

        df_pop = df_population[df_population[aggregation_level] == aggregation_area_id]
        df_hh = df_households[df_households[aggregation_level] == aggregation_area_id]
        df_emp = df_employment[df_employment[aggregation_level] == aggregation_area_id]
        df_inc = df_income[df_income[aggregation_level] == aggregation_area_id]

        # --------------------------------------------------------------
        # Person targets: age × sex
        # --------------------------------------------------------------
        age_sex_targets = (
            df_pop.groupby(["sex", "age_class"])["weight"]
            .sum()
            .mul(sampling_rate)
            .to_dict()
        )

        targets_by_aggregation_area[aggregation_area_id]["age_sex"] = age_sex_targets

        # --------------------------------------------------------------
        # Household category targets - we use district id
        # --------------------------------------------------------------
        household_aggregation_unit_targets = {
            aggregation_area_id: 0.90 * df_hh["weight"].sum()
            * sampling_rate
        }
        targets_by_aggregation_area[aggregation_area_id]["aggregation_unit"] = household_aggregation_unit_targets


        household_category_targets = (
            df_hh.groupby("household_size")["weight"]
            .sum()
            .mul(sampling_rate)
            .to_dict()
        )


        targets_by_aggregation_area[aggregation_area_id]["household_category"] = household_category_targets

        # --------------------------------------------------------------
        # Income class targets
        # --------------------------------------------------------------
        income_class_targets = (
            df_inc.groupby("income_class")["weight"]
            .sum()
            .mul(sampling_rate)
            .to_dict()
        )

        targets_by_aggregation_area[aggregation_area_id]["income_class"] = income_class_targets

        # --------------------------------------------------------------
        # Employment targets
        # --------------------------------------------------------------
        # Coarse employment totals (sex × employment age bin)
        emp_coarse = (
            df_emp.groupby(["sex", "age_class"])["weight"]
            .sum()
            .mul(sampling_rate)
        )

        # Map population ages to employment bins
        df_pop_emp = df_pop.copy()
        df_pop_emp["emp_age_bin"] = df_pop_emp["age_class"].map(AGE_BIN_MAPPING)

        # Population per coarse + fine bin
        pop_by_coarse_and_fine = (
            df_pop_emp
            .groupby(["sex", "emp_age_bin", "age_class"])["weight"]
            .sum()
            .reset_index()
        )

        # Total population per coarse employment bin
        pop_totals = (
            df_pop_emp
            .groupby(["sex", "emp_age_bin"])["weight"]
            .sum()
            .reset_index()
            .rename(columns={"weight": "total_pop"})
        )

        pop_by_coarse_and_fine = pop_by_coarse_and_fine.merge(
            pop_totals, on=["sex", "emp_age_bin"]
        )

        pop_by_coarse_and_fine["proportion"] = (
            pop_by_coarse_and_fine["weight"] /
            pop_by_coarse_and_fine["total_pop"]
        )

        # Disaggregate employment to fine age bins
        employment_targets = {}

        for _, row in pop_by_coarse_and_fine.iterrows():
            sex = row["sex"]
            emp_age_bin = row["emp_age_bin"]
            age_class = row["age_class"]
            proportion = row["proportion"]

            if (sex, emp_age_bin) in emp_coarse.index:
                emp_total = emp_coarse[(sex, emp_age_bin)]
                employed = emp_total * proportion

                employment_targets[(sex, age_class, True)] = float(employed)

        # Non-employed as residual. Keep exactly the same population totals as
        # the age×sex census targets, including 0–4, 5–9 and 10–14.
        for (sex, age_class), pop_total in age_sex_targets.items():
            key_true = (sex, age_class, True)
            key_false = (sex, age_class, False)

            employed = employment_targets.get(key_true, 0.0)

            # Employment cannot exceed census population
            employed = max(0.0, min(float(employed), float(pop_total)))

            employment_targets[key_true] = employed
            employment_targets[key_false] = float(pop_total) - employed
        targets_by_aggregation_area[aggregation_area_id]["employment"] = employment_targets

    print(f"✓ Prepared targets for {len(targets_by_aggregation_area)} {aggregation_level[:-3]}s")

    return targets_by_aggregation_area


POP_AGE_CLASSES = [
    0, 5, 10, 15, 20, 25, 30, 35, 40, 45,
    50, 55, 60, 65
]


def prepare_donors(df_households_hts, df_persons_hts):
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

    return hts_df

def execute(context):
    raw = prepare_census_targets(context)
    households, persons, _ = context.stage("asuncion.data.hts.entd.filtered")
    donors = prepare_donors(households, persons)
    targets, validation_targets = {}, {}
    for area, margins in raw.items():
        # Preserve the previous solver's exact constraint insertion order.
        t = {
            "employment_age_sex": margins["employment"],
            "household_category": margins["household_category"],
            "aggregation_unit": margins["aggregation_unit"],
            "total_population": {"all": sum(margins["age_sex"].values())},
        }
        if "total_households" in margins:
            t["total_households"] = margins["total_households"]
        if "total_population" in margins:
            t["total_population"] = margins["total_population"]
        targets[area] = t
        validation_targets[area] = {
            "age_sex": margins["age_sex"],
            "income_class": margins["income_class"],
        }
        if "total_households" not in t:
            validation_targets[area]["total_households"] = {
                "all": sum(margins["household_category"].values())}
    # Dimension order follows category tuples, not the joint column's name.
    definitions = {
        "employment_age_sex": {"level": "person", "dimensions": ["sex", "age_class", "employed"],
                               "source": "Census-derived employment and population reference"},
        "household_category": {"level": "household", "dimensions": ["household_size_category"]},
        "aggregation_unit": {"level": "household", "dimensions": ["donor_origin"], "complete": False,
                             "source": "Local donor share constraint (90% of census households), not a census distribution"},
        "total_population": {"level": "person", "dimensions": []},
        "total_households": {"level": "household", "dimensions": []},
        "age_sex": {"level": "person", "dimensions": ["sex", "age_class"],
                    "columns": ["sex", "age_class"], "source": "Direct census population reference"},
        "income_class": {"level": "household", "dimensions": ["income_class"],
                         "source": "EPHC income shares scaled to census household totals; validation only"},
    }
    return {
        "donors": donors, "targets": targets, "validation_targets": validation_targets,
        "target_definitions": definitions,
        "household_id_column": "household_id", "person_id_column": "person_id",
        "initial_weight_column": "household_weight", "area_id_column": context.config("synpop_aggregation_level"),
        "trs_category_column": "household_category",
    }
