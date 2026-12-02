"""Assign monthly NET household income to the Seville synthetic population.

The census stage returns (municipality_income, province_income). For each
household, use municipality x car conditional probabilities when available,
otherwise use province x car probabilities. Counts of 3+ cars form one class.
The original HTS annual GROSS income class, if present, is retained separately.
"""

import numpy as np
import pandas as pd


NET_BANDS_EUR = {
    1: (0.0, 500.0),
    2: (500.0, 1000.0),
    3: (1000.0, 1500.0),
    4: (1500.0, 2000.0),
    5: (2000.0, 2500.0),
    6: (2500.0, 3000.0),
    7: (3000.0, 5000.0),
    8: (5000.0, None),
}


def configure(context):
    context.stage("seville.data.census.income")
    context.stage("synthesis.population.sampled")
    context.stage("synthesis.population.spatial.home.zones")
    context.config("random_seed")
    context.config("seville.income.top_tail_mean_excess", 1500.0)


def _draw_net_monthly_income(rng, classes, top_tail_mean_excess):
    """Uniform within bounded bands; exponential beyond EUR 5,000 (assumption)."""
    values = np.empty(len(classes), dtype=float)
    for class_id, (lower, upper) in NET_BANDS_EUR.items():
        mask = classes == class_id
        count = int(mask.sum())
        if count == 0:
            continue
        if upper is None:
            values[mask] = lower + rng.exponential(top_tail_mean_excess, count)
        else:
            values[mask] = rng.uniform(lower, upper, count)
    return values


def execute(context):
    rng = np.random.RandomState(context.config("random_seed"))
    df_census, df_province = context.stage("seville.data.census.income")
    df_census = df_census.copy()
    df_province = df_province.copy()
    df_population = context.stage("synthesis.population.sampled").copy()
    df_homes = context.stage("synthesis.population.spatial.home.zones").copy()

    # ---------------- Prepare census distributions -----------------------------
    for table, required in [
        (df_census, {"municipality_id", "income_class", "number_of_vehicles", "weight"}),
        (df_province, {"income_class", "number_of_vehicles", "weight"}),
    ]:
        if required - set(table.columns):
            raise ValueError(f"Missing income census columns: {required - set(table.columns)}")
        table["income_class"] = pd.to_numeric(table["income_class"], errors="raise").astype(int)
        table["number_of_vehicles"] = pd.to_numeric(table["number_of_vehicles"], errors="raise").astype(int)
        table["weight"] = pd.to_numeric(table["weight"], errors="raise")
        if table.empty or not table["income_class"].isin(NET_BANDS_EUR).all():
            raise ValueError("Unexpected income class; expected 1 through 8")
        if not table["number_of_vehicles"].isin([0, 1, 2, 3]).all():
            raise ValueError("Unexpected number_of_vehicles; expected 0 through 3")
        if not np.isfinite(table["weight"].to_numpy()).all() or (table["weight"] < 0).any():
            raise ValueError("Invalid income census weights")
    df_census["municipality_id"] = df_census["municipality_id"].astype(str).str.zfill(5)

    if df_census.duplicated(["municipality_id", "income_class", "number_of_vehicles"]).any():
        raise ValueError("Duplicate municipal income / vehicle cells")
    if df_province.duplicated(["income_class", "number_of_vehicles"]).any():
        raise ValueError("Duplicate provincial income / vehicle cells")

    # ---------------- Prepare synthetic households -----------------------------
    columns = ["household_id", "number_of_cars"]
    if "income_class" in df_population:
        columns.append("income_class")
    households = df_population[columns].drop_duplicates("household_id").copy()
    households = households.rename(columns={"income_class": "hts_income_class"})
    if "hts_income_class" not in households:
        households["hts_income_class"] = pd.NA

    if "municipality_id" not in df_homes:
        df_homes["municipality_id"] = df_homes["commune_id"].astype(str).str[:5]
    homes = df_homes[["household_id", "municipality_id"]].drop_duplicates().copy()
    homes["municipality_id"] = homes["municipality_id"].astype(str).str.zfill(5)
    if homes["household_id"].duplicated().any():
        raise ValueError("Conflicting home municipalities for the same household")
    households = households.merge(homes, on="household_id", how="left", validate="one_to_one")
    if households["municipality_id"].isna().any():
        raise ValueError("Some households have no home municipality")

    cars = pd.to_numeric(households["number_of_cars"], errors="coerce")
    if (cars.dropna() < 0).any() or ((cars.dropna() % 1) != 0).any():
        raise ValueError("number_of_cars must be nonnegative integers")
    households["vehicle_band"] = cars.clip(upper=3)

    top_tail = float(context.config("seville.income.top_tail_mean_excess"))
    if not np.isfinite(top_tail) or top_tail <= 0:
        raise ValueError("top_tail_mean_excess must be positive and finite")

    # ---------------- Sample income class municipality/province x cars ----------
    coverage = set(df_census["municipality_id"].unique())
    households["income_class"] = 0
    households["income_method"] = ""

    for (municipality, vehicle_band), index in households.groupby(
        ["municipality_id", "vehicle_band"], dropna=False
    ).groups.items():
        local = municipality in coverage
        table = df_census[df_census["municipality_id"] == municipality] if local else df_province
        source = "municipality" if local else "province"

        if pd.notna(vehicle_band):
            selected = table[table["number_of_vehicles"] == int(vehicle_band)]
            if selected["weight"].sum() <= 0:
                # If a municipal car group is completely empty, keep the car
                # relationship by borrowing this specific group from province.
                table = df_province
                source = "province"
                selected = table[table["number_of_vehicles"] == int(vehicle_band)]
            if selected["weight"].sum() <= 0:
                raise ValueError(f"No income weights for car class {vehicle_band}")
            table = selected
            method = source + "_cars"
        else:
            method = source + "_all_cars"

        table = table.groupby("income_class", as_index=False)["weight"].sum()
        mass = table["weight"].to_numpy(dtype=float)
        if mass.sum() <= 0:
            raise ValueError(f"No positive income weights for municipality {municipality}")
        sampled = rng.choice(
            table["income_class"].to_numpy(dtype=int),
            size=len(index), p=mass / mass.sum(),
        )
        households.loc[index, "income_class"] = sampled
        households.loc[index, "income_method"] = method

    classes = households["income_class"].to_numpy(dtype=int)
    incomes = _draw_net_monthly_income(rng, classes, top_tail)
    households["household_income"] = np.floor(incomes).astype(int)
    households["income_unit"] = "EUR/month/net/household"
    columns = [
        "household_id", "municipality_id", "income_class", "household_income",
        "number_of_cars", "hts_income_class", "income_method", "income_unit",
    ]
    return households[columns].reset_index(drop=True)