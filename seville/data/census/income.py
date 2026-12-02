"""Seville household income / vehicle census constraints.

Reads INE ECEPOV municipal table 56665 (2021), provincial table 56655
(2021), and the INE municipality code list.

Returns (municipality_income, province_income):
  - municipality_income: department, 5-digit municipality, monthly NET
    household-income class (1..8), vehicles (0,1,2,3=3+), household weight.
  - province_income: department, income class, vehicles, household weight.

Published municipal cells are never modified. Suppressed municipal cells
('.'), unlike true zeros, are imputed using the municipal row/column totals
and the provincial joint distribution as a prior. Margins are rounded by INE,
so the imputation minimizes small discrepancies rather than enforcing
mathematically inconsistent equalities.

Only municipality weights are scaled to 2022. The provincial 2021 weights are
used as conditional sampling probabilities; a common provincial scaling factor
would cancel out during normalization.
"""

import os
import unicodedata

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear


INCOME_CLASSES = {
    "menos de 500 euros": 1,
    "de 500 euros a menos de 1.000 euros": 2,
    "de 1.000 euros a menos de 1.500 euros": 3,
    "de 1.500 euros a menos de 2.000 euros": 4,
    "de 2.000 euros a menos de 2.500 euros": 5,
    "de 2.500 euros a menos de 3.000 euros": 6,
    "de 3.000 euros a menos de 5.000 euros": 7,
    "de 5.000 euros o mas": 8,
}
VEHICLE_COLUMNS = {
    "vehicles_0": 0,
    "vehicles_1": 1,
    "vehicles_2": 2,
    "vehicles_3plus": 3,
}

OUTPUT_COLUMNS = [
    "departement_id", "municipality_id", "income_class",
    "number_of_vehicles", "weight",
]
PROVINCE_COLUMNS = [
    "departement_id", "income_class", "number_of_vehicles", "weight",
]


def _normalise(value):
    """Make municipality names and category labels comparable across files."""
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKD", str(value).casefold())
    value = "".join(c for c in value if not unicodedata.combining(c))
    return " ".join(value.split())


def configure(context):
    context.config("data_path")
    context.config("seville.income_data", "income.xlsx")
    context.config("seville.income_province_data", "income_province.xlsx")
    context.config("seville.municipality_codes", "municipality_codes.xlsx")
    context.config("seville_census_area_selection")
    context.stage("seville.data.census.population_growth_rate")

    if context.config("seville_census_area_selection") == "agglomeration":
        context.stage("seville.data.select_agglomeration")


def _read_income_table(path, sheet_name):
    """Read first 6 columns: income, household vehicle counts, household total."""
    df = pd.read_excel(path, sheet_name=sheet_name, skiprows=8, header=None)
    if df.shape[1] < 6:
        raise RuntimeError(f"Unexpected layout in {path}")
    df = df.iloc[:, :6].copy()
    df.columns = ["label", *VEHICLE_COLUMNS, "total_households"]
    df["label_norm"] = df["label"].map(_normalise)
    value_columns = [*VEHICLE_COLUMNS, "total_households"]
    header = df[value_columns].isna().all(axis=1) & df["label_norm"].ne("")
    df["area_name"] = df["label_norm"].where(header).ffill()
    return df


def _numeric(values, *, allow_suppressed):
    """Parse INE weights; '.' is an unknown cell, not a zero."""
    raw = values.astype("string").str.strip()
    suppressed = values.isna() | raw.eq(".").fillna(False)
    numeric = pd.to_numeric(raw, errors="coerce")
    if (not allow_suppressed and suppressed.any()) or numeric[~suppressed].isna().any():
        raise RuntimeError("Unexpected missing or non-numeric INE household count")
    if (numeric[~suppressed] < 0).any():
        raise RuntimeError("Negative INE household count")
    return numeric.astype(float)


def _read_province(path):
    df = _read_income_table(path, "tabla-56655")
    df = df[(df["area_name"] == "sevilla") & df["label_norm"].isin(INCOME_CLASSES)].copy()
    if len(df) != 8 or df["label_norm"].duplicated().any():
        raise RuntimeError("Could not locate eight Sevilla province income classes in 56655")
    df["income_class"] = df["label_norm"].map(INCOME_CLASSES).astype(int)
    for column in VEHICLE_COLUMNS:
        df[column] = _numeric(df[column], allow_suppressed=False)
    province_matrix = df.sort_values("income_class")[list(VEHICLE_COLUMNS)].to_numpy(float)
    if not np.isfinite(province_matrix).all() or (province_matrix < 0).any():
        raise RuntimeError("Invalid Sevilla province income x vehicles data")
    if (province_matrix.sum(axis=0) <= 0).any():
        raise RuntimeError("Province has an empty vehicle group")
    result = df.melt(
        id_vars="income_class", value_vars=list(VEHICLE_COLUMNS),
        var_name="vehicle_category", value_name="weight",
    )
    result["number_of_vehicles"] = result["vehicle_category"].map(VEHICLE_COLUMNS)
    result["departement_id"] = "41"
    return result[PROVINCE_COLUMNS].sort_values(
        ["income_class", "number_of_vehicles"]
    ).reset_index(drop=True), province_matrix


def _read_municipalities(path, codes_path):
    df_codes = pd.read_excel(codes_path, sheet_name="41", skiprows=2, dtype=str)
    df_codes.columns = df_codes.columns.str.strip()
    df_codes = df_codes[df_codes["CPRO"].str.strip() == "41"].copy()
    df_codes["municipality_id"] = (
        df_codes["CPRO"].str.strip().str.zfill(2)
        + df_codes["CMUN"].str.strip().str.zfill(3)
    )
    df_codes["municipality_name"] = df_codes["NOMBRE"].map(_normalise)
    if df_codes["municipality_name"].duplicated().any():
        raise RuntimeError("Duplicate municipality names in code list")
    municipality_ids = df_codes.set_index("municipality_name")["municipality_id"]

    df = _read_income_table(path, "tabla-56665")
    df = df[df["area_name"].isin(municipality_ids.index)].copy()
    df = df[df["label_norm"].isin(INCOME_CLASSES) | df["label_norm"].eq("total")].copy()
    df["municipality_id"] = df["area_name"].map(municipality_ids)
    if df.empty:
        raise RuntimeError("No Seville municipalities in INE 56665 table")
    return df


def _recover_matrix(observed, row_totals, column_totals, provincial):
    """Impute only suppressed cells; use provincial ratios as a soft prior.

    Published numbers are fixed. Rounded margins are fitted approximately
    with nonnegative least squares, with a small regularizer toward the
    province's distribution within each missing-income row.
    """
    missing = np.isnan(observed)
    if not missing.any():
        return observed.copy(), 0.0

    known = np.nan_to_num(observed, nan=0.0)
    coordinates = np.argwhere(missing)
    n = len(coordinates)
    prior = np.zeros(n, dtype=float)

    for i in range(8):
        subset = np.flatnonzero(coordinates[:, 0] == i)
        if len(subset) == 0:
            continue
        needed = max(0.0, row_totals[i] - known[i, :].sum())
        cars = coordinates[subset, 1]
        pattern = provincial[i, cars].astype(float)
        if pattern.sum() == 0:
            pattern = provincial[:, cars].sum(axis=0)
        if pattern.sum() == 0:
            pattern = np.ones(len(cars))
        prior[subset] = needed * pattern / pattern.sum()

    # Fit both income-row and vehicle-column margins. Exact satisfaction may
    # be impossible because INE independently rounds published estimates.
    rows = []
    targets = []
    for i in range(8):
        if missing[i].any():
            rows.append((coordinates[:, 0] == i).astype(float))
            targets.append(row_totals[i] - known[i].sum())
    for j in range(4):
        if missing[:, j].any():
            rows.append((coordinates[:, 1] == j).astype(float))
            targets.append(column_totals[j] - known[:, j].sum())

    A = np.asarray(rows)
    b = np.asarray(targets)
    # Giving row/column totals similar high weight keeps their errors around
    # published rounding levels. Province is used to resolve remaining freedom.
    margin_weight = 50.0
    prior_weight = 0.05
    A_aug = np.vstack([margin_weight * A, prior_weight * np.eye(n)])
    b_aug = np.concatenate([margin_weight * b, prior_weight * prior])
    fit = lsq_linear(A_aug, b_aug, bounds=(0, np.inf), tol=1e-12, max_iter=500)
    if not fit.success:
        raise RuntimeError("Suppressed-cell imputation did not converge")
    recovered = known.copy()
    recovered[missing] = fit.x

    max_margin_error = max(
        float(np.max(np.abs(recovered.sum(axis=1) - row_totals))),
        float(np.max(np.abs(recovered.sum(axis=0) - column_totals))),
    )
    if max_margin_error > 4.0:
        raise RuntimeError(
            f"Imputed margin differs by {max_margin_error:.2f} households; "
            "verify that all input rows and totals refer to households"
        )
    if not np.allclose(recovered[~missing], observed[~missing], atol=0, rtol=0):
        raise RuntimeError("Published municipal counts were unexpectedly altered")
    return recovered, max_margin_error


def execute(context):
    data_path = context.config("data_path")
    income_path = os.path.join(data_path, context.config("seville.income_data"))
    province_path = os.path.join(data_path, context.config("seville.income_province_data"))
    codes_path = os.path.join(data_path, context.config("seville.municipality_codes"))

    # ---------------- Provincial income x vehicles distribution ----------------
    province_df, province_matrix = _read_province(province_path)

    # ---------------- Municipality code lookup / municipal income table --------
    df = _read_municipalities(income_path, codes_path)
    results = []
    suppressed_total = 0
    for municipality_id, group in df.groupby("municipality_id"):
        rows = group[group["label_norm"].isin(INCOME_CLASSES)].copy()
        totals = group[group["label_norm"] == "total"]
        if len(rows) != 8 or len(totals) != 1 or rows["label_norm"].duplicated().any():
            raise RuntimeError(f"Incomplete income/total rows for {municipality_id}")
        rows["income_class"] = rows["label_norm"].map(INCOME_CLASSES).astype(int)
        rows = rows.sort_values("income_class")

        matrix = np.column_stack([
            _numeric(rows[column], allow_suppressed=True).to_numpy()
            for column in VEHICLE_COLUMNS
        ])
        row_totals = _numeric(rows["total_households"], allow_suppressed=False).to_numpy()
        column_totals = _numeric(
            totals.iloc[0][list(VEHICLE_COLUMNS)], allow_suppressed=False
        ).to_numpy()
        suppressed_total += int(np.isnan(matrix).sum())
        recovered, margin_error = _recover_matrix(
            matrix, row_totals, column_totals, province_matrix
        )
        print(f"INE income: {municipality_id}: {np.isnan(matrix).sum()} imputed cells; "
              f"largest rounded-margin difference {margin_error:.2f}")

        result = pd.DataFrame({
            "municipality_id": municipality_id,
            "income_class": np.repeat(np.arange(1, 9), 4),
            "number_of_vehicles": np.tile(np.arange(4), 8),
            "weight": recovered.ravel(),
        })
        results.append(result)

    municipality_df = pd.concat(results, ignore_index=True)
    municipality_df["departement_id"] = "41"
    print(f"INE income: recovered {suppressed_total} suppressed cells using "
          "municipal margins and provincial patterns")

    # ---------------- Geographic selection -------------------------------------
    selected_area = context.config("seville_census_area_selection")
    if selected_area == "province":
        pass  # Municipality table is available only for four large municipalities.
    elif selected_area == "agglomeration":
        agglomeration = context.stage("seville.data.select_agglomeration")
        selected = agglomeration["municipality_id"].astype(str).str.zfill(5)
        municipality_df = municipality_df[
            municipality_df["municipality_id"].isin(selected)
        ].copy()
    elif selected_area == "municipality":
        municipality_df = municipality_df[
            municipality_df["municipality_id"] == "41091"
        ].copy()
    else:
        raise NotImplementedError(f"Unknown area selection: {selected_area}")
    if municipality_df.empty:
        raise RuntimeError(f"No municipality income records for selection {selected_area}")

    # ---------------- Scale MUNICIPAL 2021 counts to 2022 ----------------------
    from .population_growth_rate import add_scaling_factor_between_years

    df_growth = context.stage("seville.data.census.population_growth_rate")
    municipality_df = add_scaling_factor_between_years(
        municipality_df, df_growth, year_from=2021, year_to=2022,
        matching_attributes=["municipality_id"],
    )
    if municipality_df["scaling_factor"].isna().any():
        raise RuntimeError("Missing population growth factor for income municipality")
    municipality_df["weight"] *= municipality_df["scaling_factor"]
    municipality_df = municipality_df[OUTPUT_COLUMNS].sort_values(
        ["municipality_id", "income_class", "number_of_vehicles"]
    ).reset_index(drop=True)

    # Province is a fallback PROBABILITY distribution; common scaling to 2022
    # would not change the probabilities used by the assignment stage.
    return municipality_df, province_df


def validate(context):
    data_path = context.config("data_path")
    names = [
        "seville.income_data", "seville.income_province_data",
        "seville.municipality_codes",
    ]
    paths = [os.path.join(data_path, context.config(name)) for name in names]
    for path in paths:
        if not os.path.isfile(path):
            raise RuntimeError(f"Census income input is not available at {path}")
    return sum(os.path.getsize(path) for path in paths)
