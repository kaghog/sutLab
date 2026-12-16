"""Validate prepared reference distributions before and after integerisation."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .synthesis import area_references, count_distributions


METRIC_GUIDE = """METRIC GUIDE
------------
Each observation is one category (or one area-category pair for pooled results).
Census/reference counts are already scaled to the population sampling rate.
Errors are synthetic minus reference. MAE and RMSE are in persons or households.

R2      = 1 - sum(error^2) / sum((reference - mean(reference))^2).
          Measures agreement with the reference counts; 1 is exact, negative is
          possible. N/A for fewer than two cells or constant reference counts.
MAE     = mean(abs(error)). Average absolute count discrepancy; lower is better.
RMSE    = sqrt(mean(error^2)). Gives greater weight to large errors; lower is better.
SRMSE   = RMSE / mean(reference). Dimensionless; 0 is ideal.
WAPE %  = 100 * sum(abs(error)) / sum(reference). Absolute discrepancy relative
          to the total reference count; 0 is ideal. Not mean percentage error.
Bias %  = 100 * sum(error) / sum(reference). Signed total count discrepancy;
          positive indicates overestimation, negative underestimation.
Cell %  = 100 * error / reference for a single category.
N/A     = undefined (e.g. zero denominator), or no reference specified.

Weighted: fractional counts before TRS. Final: generated counts after TRS
(or fractional counts if TRS is disabled). Full precision is used for metrics;
only report display is rounded. Missing synthetic categories count as zero.
For complete distributions, observed unlisted categories are explicitly shown
with an assumed zero reference. For partial distributions, unlisted categories
have no reference and are excluded from metrics; partial totals concern only
specified cells. Marginal distributions aggregate the listed joint cells.
Pooled metrics retain spatial discrepancies; study-wide aggregation may hide
compensating spatial errors. Derived marginals are not independent tests.
These reports assess agreement with prepared reference targets, not independent
representativeness. Validation-only targets are never added to calibration.

==
Pooled area-category: All areas combined, but each area-category pair is treated as a separate observation.
"""


def configure(context):
    context.stage("synpop.prepare")
    context.stage("synpop.generate")
    context.config("synpop_validation_csv", False)
    # Default: use synpp's own cached stage output directory. Optionally export
    # to a user-selected base directory (e.g. an existing analysis_path value).
    context.config("synpop_validation_path", None)


def metrics(reference, synthetic):
    y, x = np.asarray(reference, float), np.asarray(synthetic, float)
    if not len(y):
        return dict(n=0, reference=0., synthetic=0., r2=np.nan, mae=np.nan,
                    rmse=np.nan, srmse=np.nan, wape=np.nan, bias=np.nan)
    error = x - y
    rmse = float(np.sqrt(np.mean(error ** 2)))
    total = float(y.sum())
    sst = float(np.sum((y - y.mean()) ** 2))
    return dict(n=len(y), reference=total, synthetic=float(x.sum()),
                r2=1 - float(np.sum(error ** 2)) / sst if len(y) > 1 and sst > 0 else np.nan,
                mae=float(np.mean(np.abs(error))), rmse=rmse,
                srmse=rmse / float(y.mean()) if total > 0 else np.nan,
                wape=100 * float(np.abs(error).sum()) / total if total > 0 else np.nan,
                bias=100 * float(error.sum()) / total if total > 0 else np.nan)


def _key(category, dimensions):
    if not dimensions:
        return ()
    if len(dimensions) == 1:
        return (category,)
    if not isinstance(category, tuple) or len(category) != len(dimensions):
        raise ValueError(f"Joint category {category!r} does not match dimensions {dimensions}")
    return category


def _reference_dict(target, dimensions):
    if not dimensions:
        values = list(target.values()) if isinstance(target, dict) else [target]
        if len(values) != 1:
            raise ValueError("A total must have exactly one reference count")
        target = {"all": values[0]}
    result = {_key(k, dimensions): float(v) for k, v in target.items()}
    if any(not np.isfinite(v) or v < 0 for v in result.values()):
        raise ValueError("Validation reference counts must be finite and nonnegative")
    return result


def _category_label(key):
    return " | ".join(str(x) for x in key) if key else "All"


def compare_area(area, references, fitted, final, definitions, calibrated):
    """Build cell comparisons for joint distributions and all marginals."""
    rows = []
    for name, target in references.items():
        definition = definitions[name]
        dimensions = tuple(definition["dimensions"])
        complete = definition.get("complete", True)
        target = _reference_dict(target, dimensions)
        before = {_key(k, dimensions): v for k, v in fitted[name].items()}
        after = {_key(k, dimensions): v for k, v in final[name].items()}
        unexpected = {k for k in before.keys() | after.keys()
                      if k not in target and (before.get(k, 0) > 0 or after.get(k, 0) > 0)}
        # Deterministic order independent of worker completion order.
        cells = list(target) + sorted(unexpected, key=repr)
        subsets = [tuple(range(len(dimensions)))]
        subsets += [subset for k in range(len(dimensions)-1, 0, -1)
                    for subset in combinations(range(len(dimensions)), k)]
        for subset in subsets:
            projected = defaultdict(lambda: [0., 0., 0., set()])
            for key in cells:
                # Keep unreferenced partial cells out of even the derived margins.
                status = ("specified" if key in target else
                          "unlisted: assumed zero" if complete else "unlisted: no reference")
                project = tuple(key[i] for i in subset)
                excluded = not complete and key not in target
                slot = projected[(project, excluded)]
                slot[0] += target.get(key, 0.)
                slot[1] += before.get(key, 0.)
                slot[2] += after.get(key, 0.)
                slot[3].add(status)
            dims = tuple(dimensions[i] for i in subset)
            for (key, excluded), (ref, pre, post, statuses) in projected.items():
                rows.append(dict(area=area, margin=name, dimensions=dims, category_key=key,
                                 distribution=" x ".join(dims) if dims else name,
                                 category=_category_label(key), level=definition["level"],
                                 role="calibrated" if name in calibrated else "validation only",
                                 coverage="complete" if complete else "partial",
                                 source=definition.get("source", "Prepared census/reference target"),
                                 status="; ".join(sorted(statuses)), reference=np.nan if excluded else ref,
                                 weighted=pre, final=post))
    return rows


def _group_key(row):
    return row["margin"], row["dimensions"], row["level"], row["role"], row["coverage"], row["source"]


def aggregate_study(rows):
    """Collapse area-category cells, keeping partial unlisted cells separate."""
    grouped = {}
    for row in rows:
        excluded = not np.isfinite(row["reference"])
        key = (_group_key(row), row["category_key"], excluded)
        if key not in grouped:
            grouped[key] = {**row, "area": "Study area", "reference": np.nan if excluded else 0.,
                            "weighted": 0., "final": 0., "status": set()}
        out = grouped[key]
        if not excluded:
            out["reference"] += row["reference"]
        out["weighted"] += row["weighted"]
        out["final"] += row["final"]
        out["status"].add(row["status"])
    for row in grouped.values():
        row["status"] = "; ".join(sorted(row["status"]))
    return list(grouped.values())


def summarize(rows, scope, by_area=False):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["area"] if by_area else scope, _group_key(row))].append(row)
    output = []
    for (area, _), group in groups.items():
        first = group[0]
        valid = [r for r in group if np.isfinite(r["reference"])]
        for phase in ("weighted", "final"):
            result = metrics([r["reference"] for r in valid], [r[phase] for r in valid])
            output.append(dict(scope=scope, area=area, margin=first["margin"],
                               distribution=first["distribution"], level=first["level"],
                               role=first["role"], coverage=first["coverage"], source=first["source"],
                               phase=phase, **result))
    return output


def evaluate(prepared, generated):
    rows = []
    population = generated["population"]
    area_col, hh_col = prepared["area_id_column"], prepared["household_id_column"]
    definitions = prepared["target_definitions"]
    if not set(population[area_col]).issubset(prepared["targets"]):
        raise ValueError("Generated population contains an unexpected synthesis area")
    groups = {area: df for area, df in population.groupby(area_col, sort=False, observed=True)}
    for area in sorted(prepared["targets"]):
        references = area_references(prepared, area)
        final = count_distributions(groups.get(area, population.iloc[:0]), references, definitions, hh_col)
        rows.extend(compare_area(area, references, generated["weighted_counts"][area], final,
                                 definitions, prepared["targets"][area]))
    study = aggregate_study(rows)
    summary = (summarize(rows, "Pooled area-category") + summarize(study, "Study area") +
               summarize(rows, "Individual area", by_area=True))
    detail = [{**row, "scope": "Individual area"} for row in rows] + [
              {**row, "scope": "Study area"} for row in study]
    for row in detail:
        for phase in ("weighted", "final"):
            ref = row["reference"]
            row[f"{phase}_error"] = row[phase] - ref
            row[f"{phase}_pct"] = 100 * (row[phase] - ref) / ref if ref > 0 else np.nan
    return summary, detail


def _number(value, decimals=2, signed=False):
    return f"{value:{'+' if signed else ''},.{decimals}f}" if np.isfinite(value) else "N/A"


def _table(headers, rows, numeric=()):
    """Plain-text aligned table, with no dependency on tabulate."""
    rows = [[str(v) for v in row] for row in rows]
    widths = [max([len(header)] + [len(row[i]) for row in rows]) for i, header in enumerate(headers)]
    def line(row):
        return " | ".join(value.rjust(widths[i]) if i in numeric else value.ljust(widths[i])
                          for i, value in enumerate(row))
    separator = "-+-".join("-" * width for width in widths)
    lines = [line(headers), separator]
    for row in rows:
        if row[0] == "TOTAL (compared)":
            lines.append(separator)
        lines.append(line(row))
    return "\n".join(lines)


def _heading(title):
    return f"\n{title}\n{'=' * len(title)}\n"


def write_reports(directory, summary, detail, method, apply_trs, save_csv=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    header = ("SYNTHETIC POPULATION VALIDATION\n" + "=" * 31 + "\n"
              f"Calibration: {method.upper()} | TRS: {'enabled' if apply_trs else 'disabled'}\n\n")
    summary_text = [header, METRIC_GUIDE]
    groups = defaultdict(list)
    for row in summary:
        groups[(row["scope"], row["area"])].append(row)
    for (scope, area), group in groups.items():
        summary_text.append(_heading(scope if scope != "Individual area" else f"Area {area}"))
        margins = defaultdict(list)
        for row in group:
            margins[row["margin"]].append(row)
        for name, entries in margins.items():
            first = entries[0]
            summary_text.append(f'{name}  [{first["level"]}; {first["role"]}; {first["coverage"]}]')
            summary_text.append(_table(
                ["Distribution", "Phase", "Cells", "Reference", "Synthetic",
                 "R2", "MAE", "RMSE", "SRMSE", "WAPE %", "Bias %"],
                [[r["distribution"], r["phase"], r["n"], _number(r["reference"]),
                  _number(r["synthetic"]), _number(r["r2"], 6), _number(r["mae"]),
                  _number(r["rmse"]), _number(r["srmse"], 6), _number(r["wape"], 4),
                  _number(r["bias"], 4, True)] for r in entries], numeric=range(2, 11)))
    sources = {r["margin"]: r["source"] for r in summary}
    summary_text.extend([_heading("Reference definitions"), "\n".join(f"{k}: {v}" for k, v in sources.items())])
    (directory / "summary.txt").write_text("\n\n".join(summary_text) + "\n", encoding="utf-8")
    details_text = [header, METRIC_GUIDE]
    groups = defaultdict(list)
    for row in detail:
        groups[(row["scope"], row["area"], _group_key(row))].append(row)
    for (scope, area, _), group in groups.items():
        r = group[0]
        details_text.append(_heading(f'{scope}: {area} / {r["margin"]} / {r["distribution"]}'))
        details_text.append(f'{r["level"].title()} | {r["role"]} | {r["coverage"]}\nReference: {r["source"]}')
        table_rows = [[r["category"], _number(r["reference"]), _number(r["weighted"]),
                       _number(r["weighted_error"], 2, True), _number(r["weighted_pct"], 3, True),
                       _number(r["final"]), _number(r["final_error"], 2, True), _number(r["final_pct"], 3, True), r["status"]]
                      for r in group]
        valid = [r for r in group if np.isfinite(r["reference"])]
        if valid:
            ref, pre, post = [sum(r[k] for r in valid) for k in ("reference", "weighted", "final")]
            table_rows.append(["TOTAL (compared)", _number(ref), _number(pre), _number(pre-ref, 2, True),
                               _number(100*(pre-ref)/ref if ref else np.nan, 3, True), _number(post),
                               _number(post-ref, 2, True), _number(100*(post-ref)/ref if ref else np.nan, 3, True), ""])
        details_text.append(_table(["Category", "Reference", "Weighted", "W. diff", "W. %", "Final", "F. diff", "F. %", "Status"],
                                   table_rows, numeric=range(1, 8)))
    (directory / "details.txt").write_text("\n\n".join(details_text) + "\n", encoding="utf-8")
    for filename, data in (("summary.csv", summary), ("details.csv", detail)):
        path = directory / filename
        if save_csv:
            pd.DataFrame(data).to_csv(path, index=False)
        elif path.exists():
            # Remove stale exports from an earlier CSV-enabled run in this folder.
            path.unlink()


def execute(context):
    prepared = context.stage("synpop.prepare")
    generated = context.stage("synpop.generate")
    summary, detail = evaluate(prepared, generated)
    base = context.config("synpop_validation_path")
    directory = Path(base if base is not None else context.path()) / "synpop_validation"
    write_reports(directory, summary, detail, generated["method"], generated["apply_trs"],
                  save_csv=context.config("synpop_validation_csv"))
    print(f"Population validation reports: {directory}")
    return str(directory)
