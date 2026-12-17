"""Study-area-independent synthetic population generation."""
import random
import numpy as np
import pandas as pd

from .synthesis import area_references, count_distributions, fit_household_weights, normalize_method
from .trs import household_aware_trs


def configure(context):
    context.stage("synpop.prepare")
    context.config("random_seed", 42)
    context.config("processes")
    context.config("population_calibration_method", "entropy")
    context.config("synpop_max_iterations", 1000)
    context.config("synpop_tolerance", 1e-5)
    context.config("synpop_apply_trs", True)
    context.config("synpop_trs_replace", True)


def execute(context):
    # Load prepared data and configuration options
    prepared = context.stage("synpop.prepare")
    method = normalize_method(context.config("population_calibration_method"))
    apply_trs = context.config("synpop_apply_trs")
    trs_replace = context.config("synpop_trs_replace")
    if not isinstance(trs_replace, bool):
        raise ValueError("synpop_trs_replace must be a Boolean (true or false)")
    processes = context.config("processes")

    # Assign random seeds independently of the parallel batch allocation.
    areas = sorted(prepared["targets"])
    if not areas or processes < 1:
        raise ValueError("Population generation requires at least one area and process")
    seeds = np.random.RandomState(context.config("random_seed")).randint(2**32, size=len(areas), dtype=np.uint32)
    area_seeds = dict(zip(areas, seeds))

    # Split areas into batches for parallel processing.
    area_batches = np.array_split(np.arange(len(areas)), min(processes, len(areas)))
    batches = [[areas[i] for i in batch] for batch in area_batches]

    donors = prepared["donors"]
    hh_col = prepared["household_id_column"]
    print(f"Seed population: {len(donors):,} persons from {donors[hh_col].nunique():,} households")
    print(f"Running {method} on {len(batches)} parallel batches for {len(areas)} areas...")

    if apply_trs:
        print(f"TRS sampling: {'with' if trs_replace else 'without'} replacement")

    # Run the synthesis in parallel, with progress reporting.
    populations, weighted_counts = {}, {}
    with context.progress(label=f"Running {method} by area", total=len(areas)):
        with context.parallel(processes=len(batches), data=dict(
            prepared=prepared, apply_trs=apply_trs, trs_replace=trs_replace,
            method=method, area_seeds=area_seeds,
            max_iterations=context.config("synpop_max_iterations"),
            tolerance=context.config("synpop_tolerance"),
        )) as parallel:
            for batch in parallel.imap_unordered(process_batch, batches):
                for area, population, counts in batch:
                    populations[area] = population
                    weighted_counts[area] = counts
    # Preserve area order regardless of worker completion order.
    result = pd.concat([populations[area] for area in areas], ignore_index=True)
    weighted_counts = {area: weighted_counts[area] for area in areas}

    # Area + household ID identifies a household even without TRS.
    household_count = result[[prepared["area_id_column"], hh_col]].drop_duplicates().shape[0]
    print(f"{method.upper()} synthesis complete: {len(result):,} person records, "
          f"{household_count:,} household records; {len(weighted_counts)} areas")
    return {"population": result, "weighted_counts": weighted_counts,
            "method": method, "apply_trs": apply_trs}


def process_batch(context, arguments):
    # Unpack arguments and context data for parallel processing of a batch of areas.
    areas = arguments
    area_seeds = context.data("area_seeds")
    prepared = context.data("prepared")
    definitions = prepared["target_definitions"]
    hh_col = prepared["household_id_column"]
    area_col = prepared["area_id_column"]
    method = context.data("method")
    apply_trs = context.data("apply_trs")
    trs_replace = context.data("trs_replace")
    # Order matters for the initial weight normalisation. Metadata insertion
    # order declares the household margins; reserved totals are not margins.
    household_vars = [name for name, definition in definitions.items()
                      if definition["level"] == "household" and name not in ("total_households", "total_population")]

    # Run the synthesis for each area in the batch, with progress reporting.
    results = []
    for area in sorted(areas):
        try:
            # Reset the random sequence for this area, regardless of its batch.
            seed = int(area_seeds[area])
            np.random.seed(seed)
            random.seed(seed)
            targets = prepared["targets"][area]
            for name in targets:
                if name not in definitions:
                    raise ValueError(f"Missing target definition for {name}")
                if definitions[name].get("columns", [name]) != [name]:
                    raise ValueError(f"Calibrated margin {name} must be a prepared donor column")
            weighted = fit_household_weights(
                prepared["donors"], targets, household_id_col=hh_col,
                household_vars=household_vars, initial_weight_col=prepared["initial_weight_column"],
                max_iterations=context.data("max_iterations"), tolerance=context.data("tolerance"),
                method=method)
            diagnostics = weighted.attrs["calibration"]
            print(f"{method} area {area}: mean scaled error={diagnostics['mean_scaled_error']:.2%}, "
                  f"max scaled error={diagnostics['max_scaled_error']:.2%}, "
                  f"targets met={diagnostics['targets_met']}")
            counts = count_distributions(weighted, area_references(prepared, area), definitions, hh_col)
            final = household_aware_trs(weighted, area_id=area, household_id_col=hh_col,
                                        category_col=prepared["trs_category_column"],
                                        replace=trs_replace) if apply_trs else weighted.copy()
            final[area_col] = area
            results.append((area, final, counts))
            context.progress.update()
        except Exception as error:
            raise RuntimeError(f"{method} calibration/synthesis failed in area {area}: {error}") from error
    return results
