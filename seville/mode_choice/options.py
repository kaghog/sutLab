# @Leopold new file: Seville's fares and discounts for the dashboard.
# Names Seville's fares and discounts for the dashboard.
"""Seville's options: the names of the transit fares and discounts the library offers.

The config names this module under ``mode_choice_config.model.options``. declare()
gives each fare and discount its key, name, symbol and description, their numbers from
the config's ``mode_choice_config.adapter`` and ``transit``.
``seville.mode_choice.fares`` computes them. The types and the checks are in
``mode_choice/optional_schemas.py``.
"""

from mode_choice.optional_schemas import Discount, FareVariant, Options


# declare() names Seville's fares and free-ride discounts from the config.
def declare(config):
    """Name Seville's fares and discounts, their prices and ages from the config.

    Parameters
    ----------
    config : dict
        The config's ``mode_choice_config`` sections, ``transit`` (``fare_eur``, the bus
        and tram ticket) and ``adapter`` (``fares``, ``free_age``) among them.

    Returns
    -------
    Options
        Seville's name, fares and discounts.

    """
    bus_eur = config["transit"]["fare_eur"]
    metro_eur = config["adapter"]["fares"]["metro_eur"]
    rail_eur = config["adapter"]["fares"]["rail_eur"]
    up_to = config["adapter"]["free_age"]["up_to"]
    from_age = config["adapter"]["free_age"]["from"]
    matsim_under = config["adapter"]["free_age"]["matsim_under"]

    fares = [
        FareVariant(
            "operator_flat",
            "per operator, flat",
            r"c^{\text{flat}}_{\text{pt}}",
            "transit fare, each ride at its operator's flat ticket: "
            f"bus and tram {bus_eur:.2f}, Metro {metro_eur:.2f}, "
            f"Renfe {rail_eur:.2f}, EUR",
        ),
        FareVariant(
            "matsim",
            "MATSim until 2026-12, one per trip",
            r"c^{\text{sim}}_{\text{pt}}",
            "transit fare as MATSim charged it until 2026-12, one ticket per trip: "
            f"its first bus or tram ride {bus_eur:.2f}, else its first Metro ride "
            f"{metro_eur:.2f}, else Renfe {rail_eur:.2f}, EUR",
        ),
    ]
    discounts = [
        Discount(
            "age",
            f"free up to {up_to} and from {from_age}",
            r"x_{\text{free}}",
            f"rider is {up_to} or younger, or {from_age} or older, and rides free",
        ),
        Discount(
            "matsim",
            f"MATSim until 2026-12: under {matsim_under}, and up to {up_to} and from "
            f"{from_age} on bus and tram",
            r"x^{\text{sim}}_{\text{free}}",
            "rider rode free as MATSim had it until 2026-12: "
            f"under {matsim_under}, or {up_to} or younger or {from_age} or older on a "
            "trip whose fare a bus or tram ride sets",
        ),
        Discount(
            "2017",
            f"2017: from {from_age} on bus and tram",
            r"x^{2017}_{\text{free}}",
            f"rider is {from_age} or older on a trip of buses and trams alone, a "
            "simplification of TUSSAM's 2017 senior card",
        ),
    ]
    return Options("Seville", fares, discounts)
