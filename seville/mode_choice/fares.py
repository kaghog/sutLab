# @Leopold new file: ported from clean-synpp.
# Prices each transit trip at Seville's tickets and MATSim's until 2026-12, and flags
# who rides free.
"""Fares: Seville's transit fares and who rides free, from each trip's kept option.

Prices every trip transit answered at each operator's one flat single ticket, ride by
ride, and at the one ticket per trip MATSim charged until 2026-12; and flags each trip
whose rider rides free, at Seville's free ages, as MATSim had it until 2026-12 and by
the 2017 rule. Seville's adapter: the operators, tickets and ages are Seville's. Reads the rides ``mode_choice.routing.transit.time_and_cost``
gives and the riders' ages from ``mode_choice.survey.prepare``, and returns ``FARES`` of
``mode_choice/optional_schemas.py``, which ``mode_choice.model.table`` joins.

- **Input:** ``mode_choice.routing.transit.time_and_cost``,
  ``mode_choice.survey.prepare``, the root config's ``mode_choice_config.transit``
  (``fare_eur``) and ``mode_choice_config.adapter`` (``fares``, ``free_age``)
- **Output:** one row per trip with its fares and free-ride flags

operator_flat_fare() prices each ride at its operator's one flat ticket, and
matsim_fare() charges each trip one ticket as MATSim did until 2026-12. Each takes the
trips, ``df``, with ``trip_id`` and ``transit_availability``, and gives one value per
trip in its order. free_at_age(), free_in_matsim() and free_2017() flag each trip from
its rider's age.
"""


# The kind of ride each feed runs, by its file name.
feed_kind = {
    "Tussam": "bus",
    "Network_of_Metropolitan_Transport_Consortiums_of_Andalusia": "bus",
    "Dos_Hermanas_fixed": "bus",
    "3c_Metro_de_Sevilla_timetabled": "metro",
    "Metro_de_Sevilla": "metro",
    "Renfe_commuter_trains_(Cercanias)": "rail",
    "RENFE_Media,_Larga_Distancia_y_AVE": "rail",
}


# ticket_eur() gives each kind of ride's single ticket from the config.
def ticket_eur(transit, fares):
    """Give each kind of ride's flat single ticket."""
    return {
        "bus": transit["fare_eur"],
        "metro": fares["metro_eur"],
        "rail": fares["rail_eur"],
    }


# operator_flat_fare() prices each trip at the sum of its rides' tickets.
def operator_flat_fare(df, df_rides, tickets_eur):
    """Price each ride at its operator's flat ticket, and each trip at their sum.

    Parameters
    ----------
    df_rides : pandas.DataFrame
        The rides ``mode_choice.routing.transit.time_and_cost`` gives.
    tickets_eur : dict
        Each kind of ride's ticket, what ticket_eur() gives.

    Returns
    -------
    pandas.Series
        Each trip's fare in euros, in the order of ``df``.

    """
    df_fares = df_rides[["trip_id", "feed"]].copy()
    df_fares["fare_EUR"] = df_fares["feed"].map(feed_kind).map(tickets_eur)
    print(
        f"{df_fares['fare_EUR'].isna().sum()} of {len(df_fares)} rides without a "
        "flat fare"
    )
    print(df_fares.groupby("feed")["fare_EUR"].agg(["count", "mean"]).round(2))
    fare = df["trip_id"].map(df_fares.groupby("trip_id")["fare_EUR"].sum())
    fare = fare.fillna(tickets_eur["bus"])
    f_transit = df["transit_availability"].astype(bool)
    print(
        "Mean flat fare of a trip with transit available: "
        f"{fare[f_transit].mean():.2f} EUR"
    )
    return fare


# matsim_fare() charges each trip the ticket of its first priced ride, as MATSim did
# until 2026-12.
def matsim_fare(df, df_rides, tickets_eur):
    """Price each trip at the one ticket MATSim charged it until 2026-12.

    Parameters
    ----------
    df_rides : pandas.DataFrame
        The rides ``mode_choice.routing.transit.time_and_cost`` gives.
    tickets_eur : dict
        Each kind of ride's ticket, what ticket_eur() gives.

    Returns
    -------
    pandas.Series
        Each trip's fare in euros, in the order of ``df``.
    pandas.Series
        1 where a bus or tram ride sets the trip's fare, else 0, in the same order.

    """
    df_kinds = df_rides[["trip_id", "segment", "feed"]].copy()
    df_kinds["kind"] = df_kinds["feed"].map(feed_kind)
    print(
        f"{df_kinds['kind'].isna().sum()} of {len(df_kinds)} rides of an unknown feed"
    )
    df_priced = (
        df_kinds[df_kinds["kind"].isin(["bus", "metro"])]
        .sort_values(["trip_id", "segment"])
        .drop_duplicates("trip_id")
    )
    kind = df["trip_id"].map(df_priced.set_index("trip_id")["kind"]).fillna("rail")
    f_transit = df["transit_availability"].astype(bool)
    print(
        "Trips with transit available priced by "
        + ", ".join(
            f"{name} {(kind[f_transit] == name).sum()}" for name in tickets_eur
        )
    )
    return kind.map(tickets_eur), (kind == "bus").astype(int)


# free_at_age() flags the riders at a free age.
def free_at_age(age, free_age):
    """Give 1 where the rider is at a free age, young or old, else 0.

    Parameters
    ----------
    age : pandas.Series
        Each trip's rider's age.
    free_age : dict
        The config's ``mode_choice_config.adapter.free_age``.

    Returns
    -------
    pandas.Series
        1 or 0 per trip, in the order of ``age``.

    """
    return ((age <= free_age["up_to"]) | (age >= free_age["from"])).astype(int)


# free_in_matsim() flags the riders who rode free as MATSim had it until 2026-12.
def free_in_matsim(age, matsim_bus, free_age):
    """Give 1 where the rider rode free as MATSim had it until 2026-12, else 0.

    Parameters
    ----------
    age : pandas.Series
        Each trip's rider's age.
    matsim_bus : pandas.Series
        1 where a bus or tram ride sets the trip's fare, what matsim_fare() gives, in
        the order of ``age``.
    free_age : dict
        The config's ``mode_choice_config.adapter.free_age``.

    Returns
    -------
    pandas.Series
        1 or 0 per trip, in the order of ``age``.

    """
    at_free_age = free_at_age(age, free_age) == 1
    under = age < free_age["matsim_under"]
    return (under | (at_free_age & (matsim_bus == 1))).astype(int)


# bus_only() flags the trips whose every ride is a bus or tram.
def bus_only(df, df_rides):
    """Give 1 where every ride of the trip is a bus or tram, else 0.

    Parameters
    ----------
    df_rides : pandas.DataFrame
        The rides ``mode_choice.routing.transit.time_and_cost`` gives.

    Returns
    -------
    pandas.Series
        1 or 0 per trip, in the order of ``df``; 0 for a trip without rides.

    """
    is_bus = df_rides["feed"].map(feed_kind) == "bus"
    only = is_bus.groupby(df_rides["trip_id"]).all()
    return df["trip_id"].map(only).fillna(False).astype(int)


# free_2017() flags the riders of 65 and older on a trip of buses and trams alone.
def free_2017(age, buses_only, free_age):
    """Give 1 where a rider of 65 or older rides buses and trams alone, else 0.

    A simplification of TUSSAM's 2017 senior card, free from 65 on its buses and its
    tram for residents of Sevilla with a monthly income up to 1,800 EUR: this frees
    every bus, the consortium's too, and asks neither residence nor income.

    Parameters
    ----------
    age : pandas.Series
        Each trip's rider's age.
    buses_only : pandas.Series
        1 where every ride is a bus or tram, what bus_only() gives, in the order of
        ``age``.
    free_age : dict
        The config's ``mode_choice_config.adapter.free_age``, whose ``from`` is 65.

    Returns
    -------
    pandas.Series
        1 or 0 per trip, in the order of ``age``.

    """
    return ((age >= free_age["from"]) & (buses_only == 1)).astype(int)


# configure() asks for transit's answer, the riders' ages and the fare settings.
def configure(context):
    """Ask for transit's answer, the survey, the flat fare and the adapter's fares."""
    context.stage("mode_choice.routing.transit.time_and_cost")
    context.stage("mode_choice.survey.prepare")
    context.config("mode_choice_config.transit")
    context.config("mode_choice_config.adapter.fares")
    context.config("mode_choice_config.adapter.free_age")


def execute(context):
    """Price each trip's transit option."""
    transit = context.stage("mode_choice.routing.transit.time_and_cost")
    # Each kind of ride's ticket from the config, which both fares read.
    tickets_eur = ticket_eur(
        context.config("mode_choice_config.transit"),
        context.config("mode_choice_config.adapter.fares"),
    )

    df_trips = transit["trips"]
    df_rides = transit["rides"]

    df = df_trips[["trip_id"]].assign(transit_availability=df_trips["availability"])
    df_fares = df[["trip_id"]].copy()
    df_fares["operator_flat_fare_EUR"] = operator_flat_fare(
        df, df_rides, tickets_eur
    ).to_numpy()
    matsim, matsim_bus = matsim_fare(df, df_rides, tickets_eur)
    df_fares["matsim_fare_EUR"] = matsim.to_numpy()

    # How many trips change operator, which a flat fare charges one ticket; the Metro's
    # two feeds count as one operator, and so do Renfe's.
    kind = df_rides["feed"].map(feed_kind)
    operator = df_rides["feed"].where(kind == "bus", kind)
    operators = df["trip_id"].map(operator.groupby(df_rides["trip_id"]).nunique())
    f_transit = df["transit_availability"].astype(bool)
    print(
        f"{(operators[f_transit] > 1).sum()} of {f_transit.sum()} trips with transit "
        "available ride more than one operator"
    )

    # Each trip's rider's age from the prepared survey, its trip's person's; prints how
    # many trips have none.
    survey = context.stage("mode_choice.survey.prepare")
    person_age = survey["persons"].set_index("person_id")["age"]
    age = df["trip_id"].map(
        survey["trips"].set_index("trip_id")["person_id"].map(person_age)
    )
    print(f"{age.isna().sum()} of {len(age)} trips without their rider's age")

    # Each discount's free_fare_<key> flag; prints how many trips ride free under each.
    free_age = context.config("mode_choice_config.adapter.free_age")
    df_fares["free_fare_age"] = free_at_age(age, free_age).to_numpy()
    df_fares["free_fare_matsim"] = free_in_matsim(age, matsim_bus, free_age).to_numpy()
    buses_only = bus_only(df, df_rides)
    df_fares["free_fare_2017"] = free_2017(age, buses_only, free_age).to_numpy()
    for column in ["free_fare_age", "free_fare_matsim", "free_fare_2017"]:
        print(f"{df_fares[column].sum()} of {len(df_fares)} trips free: {column}")
    return df_fares.reset_index(drop=True)
