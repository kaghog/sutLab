# @Leopold new file: ported from clean-synpp.
"""Survey: Seville's survey, as the generic mode choice reads it.

Seville's adapter. Takes the households, persons and trips from the survey cleaning,
``seville.data.hts.entd.motorbike``, with motorbike split out of car. Lists every survey
column loaded, renames the modes and the driving licence to the names the model uses,
adds each household's travel weekday, and passes on only the columns the contract in
``mode_choice/schemas.py`` names, to ``mode_choice.survey.prepare``, which checks them
against it.

- **Input:** ``seville.data.hts.entd.motorbike``; the survey file, ``data_path`` and
  ``seville.hts``, for the interview dates
- **Output:** the households, persons and trips
"""

import pandas as pd

from mode_choice import schemas

# The travel day is the day before the interview.
INTERVIEW_DATE_COLUMN = "FECHAINI"


# Also asks for the survey file, as seville.data.hts.entd.motorbike does, with the same
# default.
def configure(context):
    """Ask for the survey cleaning and the survey file."""
    context.stage("seville.data.hts.entd.motorbike")
    context.config("data_path")
    context.config(
        "seville.hts",
        "Household Travel Survey 2017/"
        "BD entrevistas telefonicas Completa_Final_v2.xlsb.xlsx",
    )


def execute(context):
    """Keep the columns the contract names."""
    df_households, df_persons, df_trips, _ = context.stage(
        "seville.data.hts.entd.motorbike"
    )
    print(
        f"{len(df_households)} households, {len(df_persons)} persons, "
        f"{len(df_trips)} trips"
    )

    for name, df in [
        ("households", df_households),
        ("persons", df_persons),
        ("trips", df_trips),
    ]:
        print(f"{name}: {', '.join(df.columns)}")

    # Each household's travel weekday from its interview date.
    excel_path = f"{context.config('data_path')}/{context.config('seville.hts')}"
    df_dates = pd.read_excel(
        excel_path, sheet_name="Hogares", usecols=["ID", INTERVIEW_DATE_COLUMN]
    )
    df_dates = pd.DataFrame(
        {
            "household_id": df_dates["ID"].astype(int),
            "travel_weekday": (
                df_dates[INTERVIEW_DATE_COLUMN] - pd.Timedelta(days=1)
            ).dt.weekday,
        }
    )
    df_households = pd.merge(
        df_households,
        df_dates,
        on="household_id",
        how="left",
        validate="one_to_one",
    )
    f_no_date = df_households["travel_weekday"].isna()
    print(f"{f_no_date.sum()} of {len(df_households)} households without a travel day")
    df_households["travel_weekday"] = df_households["travel_weekday"].astype(int)

    df_persons = df_persons.rename(columns={"has_license": "has_driving_permit"})
    df_households = df_households[list(schemas.SURVEY_HOUSEHOLDS.columns)]
    df_persons = df_persons[list(schemas.SURVEY_PERSONS.columns)]
    df_trips = df_trips[list(schemas.SURVEY_TRIPS.columns)].copy()
    df_trips["mode"] = df_trips["mode"].cat.rename_categories(
        {"pt": "transit", "bike": "bicycle"}
    )

    return {
        "households": df_households.reset_index(drop=True),
        "persons": df_persons.reset_index(drop=True),
        "trips": df_trips.reset_index(drop=True),
    }
