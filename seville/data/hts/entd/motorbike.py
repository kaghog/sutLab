# @Leopold new file: motorbike split out of car in the cleaned survey, for the mode
# choice.
"""Split motorbike out of car in the cleaned Seville survey, for the mode choice.

``seville.data.hts.entd.cleaned`` gives a motorbike trip the mode ``car`` and counts
motorbikes among the household's vehicles. This stage relabels those trips
``motorbike`` and adds each household's motorbikes as ``number_of_motorbikes``. Only
the mode choice's ``seville.mode_choice.survey`` reads it, so the rest of the pipeline
keeps motorbikes as cars.

The tables are survey rows, under the survey rule of the root ``AGENTS.md``.
"""

import pandas as pd

# "9 Moto" among the trip modes listed in seville/data/hts/entd/cleaned.py
MOTORBIKE_CODE = 9
LEG_COLUMNS = ["mode_part1", "mode_part2", "mode_part3", "mode_part4"]
# N_VEH_3, motorcycles and mopeds; raw.py reads only N_VEH_4, the bicycles
MOTORBIKES_COLUMN = "N_VEH_3"


def configure(context):
    """Declare the stages and settings this stage reads.

    Parameters
    ----------
    context : synpp.ConfigurationContext
        synpp's configuration context.

    """
    context.stage("seville.data.hts.entd.raw")
    context.stage("seville.data.hts.entd.cleaned")
    context.config("data_path")
    context.config(
        "seville.hts",
        "Household Travel Survey 2017/"
        "BD entrevistas telefonicas Completa_Final_v2.xlsb.xlsx",
    )


def execute(context):
    """Relabel motorbike trips and add each household's motorbikes.

    Parameters
    ----------
    context : synpp.ExecuteContext
        synpp's execution context.

    Returns
    -------
    tuple of pandas.DataFrame
        Households, persons, trips and household members, in the order
        ``seville.data.hts.entd.cleaned`` returns them.

    """
    df_households, df_persons, df_trips, df_household_members = context.stage(
        "seville.data.hts.entd.cleaned"
    )
    # The raw stage keeps each leg's own mode code, which cleaned.py maps away
    _, _, df_raw_trips, _ = context.stage("seville.data.hts.entd.raw")

    df_households = df_households.copy()
    df_trips = df_trips.copy()

    has_motorbike_leg = (df_raw_trips[LEG_COLUMNS] == MOTORBIKE_CODE).any(axis=1)
    motorbike_trip_ids = df_raw_trips.loc[has_motorbike_leg, "trip_id"]

    f_car = df_trips["mode"] == "car"
    f_motorbike = f_car & df_trips["trip_id"].isin(motorbike_trip_ids)
    df_trips["mode"] = df_trips["mode"].cat.add_categories("motorbike")
    df_trips.loc[f_motorbike, "mode"] = "motorbike"
    print(f"Relabelled {f_motorbike.sum()} of {f_car.sum()} car trips as motorbike")

    excel_path = f"{context.config('data_path')}/{context.config('seville.hts')}"
    df_motorbikes = pd.read_excel(
        excel_path, sheet_name="Hogares", usecols=["ID", MOTORBIKES_COLUMN]
    )
    df_motorbikes = df_motorbikes.rename(
        columns={"ID": "household_id", MOTORBIKES_COLUMN: "number_of_motorbikes"}
    )
    # The same integer id cleaned.py gives the households
    df_motorbikes["household_id"] = df_motorbikes["household_id"].astype(int)

    number_of_motorbikes = pd.to_numeric(
        df_motorbikes["number_of_motorbikes"], errors="coerce"
    )
    print(
        f"{number_of_motorbikes.isna().sum()} of {len(df_motorbikes)} households "
        "without a motorbike count, set to 0"
    )
    df_motorbikes["number_of_motorbikes"] = number_of_motorbikes.fillna(0).astype(int)

    df_households = pd.merge(
        df_households,
        df_motorbikes,
        on="household_id",
        how="left",
        validate="one_to_one",
    )
    f_missing = df_households["number_of_motorbikes"].isna()
    print(
        f"{f_missing.sum()} of {len(df_households)} households not in the household "
        "sheet, set to 0 motorbikes"
    )
    df_households["number_of_motorbikes"] = (
        df_households["number_of_motorbikes"].fillna(0).astype(int)
    )

    return df_households, df_persons, df_trips, df_household_members
