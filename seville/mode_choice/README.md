<!-- @Leopold new file: Seville's mode choice guide. -->
# Seville's mode choice adapter

## Run

| What | How, from sutLab's root, in sutlab_env |
| --- | --- |
| Pipeline | `python -m synpp config_local_seville_mode_choice.yml`: the survey cleaning, then every mode choice stage |
| Dashboard | `python -m mode_choice.dashboard.serve config_local_seville_mode_choice.yml`, then http://localhost:8767 |

The stages are the `mode-choice` package, a folder beside sutLab, installed once in sutlab_env: `pip install --no-deps -e ../mode-choice`. What a city provides, and the config keys, are in its README.

## Files

| File | Holds |
| --- | --- |
| [survey.py](survey.py) | `seville.mode_choice.survey`: the households, persons and trips of `seville.data.hts.entd.motorbike`, in the contract's columns, with each household's travel weekday from the survey file |
| [fares.py](fares.py) | `seville.mode_choice.fares`: one row per trip transit answered, its fares from transit's time_and_cost's `rides` and whether its rider rides free, from the prepared survey's ages |
| [options.py](options.py) | `declare()`: the names, symbols and descriptions of Seville's fares and discounts, their prices and ages from `transit` and `adapter` |
| [pipeline_spec.json](pipeline_spec.json), [biogeme.toml](biogeme.toml) | the spec the pipeline estimates and Biogeme's settings |

## Aliases, in `config_local_seville_mode_choice.yml`

| Generic name | Seville's stage |
| --- | --- |
| `mode_choice.adapter.survey` | `seville.mode_choice.survey` |
| `mode_choice.adapter.fares` | `seville.mode_choice.fares` |

## Seville's config

`config_local_seville_mode_choice.yml`, at sutLab's root, gitignored as every `config_local_*.yml` is. It holds the survey cleaning's settings, `output_path`, the run list, the aliases and the `mode_choice_config` section.

| Key, under `mode_choice_config` | Seville's |
| --- | --- |
| `region` | `crs` EPSG:25830, `time_zone` Europe/Madrid |
| `boundary` | the municipality of Sevilla |
| `walk`, `bicycle`, `car`, `motorbike` | Île-de-France's speeds, detour factors and costs per km |
| `parking` | Casco Antiguo, its hourly fee |
| `transit` | TUSSAM's single ticket, also the bus and tram ticket; the service date; gtfstools' Rscript; `osm` Andalucía's OpenStreetMap and `gtfs` the feeds in `gtfs/Line1`, the files the rest of the pipeline reads as `data_path` with `osm_path_seville` and `gtfs_path` |
| `adapter` | the Metro's and Renfe's single tickets, the ages that ride free, MATSim's included; `fares.py` computes with them, `options.py` shows them |
| `caches` | sutLab's `local/caches/` |
| `car_traffic` | `week` 2027-01-18: Monday 18 to Friday 22 January 2027, more than 60 days after the requests of November 2026, with no public holiday in Seville |
| `model` | `pipeline_spec.json` and `biogeme.toml` here, `starred.json` and `runs/` in sutLab's `local/`, and `options`, this folder's `options.py` |

## Seville's survey

| Column | In Seville's survey |
| --- | --- |
| `number_of_vehicles` | `Total_vehiculos`: own cars, company cars, motorbikes and other vehicles, not bicycles |
| `number_of_motorbikes` | added by `seville.data.hts.entd.motorbike` |
| `travel_weekday` | the day before `FECHAINI`, the interview's start date, as the survey asks about yesterday (`VIAJA_AYER`); Monday to Friday, and under 10 households on a weekend (counted 2026-11-10) |
| `euclidean_distance` | a geodesic on the WGS84 ellipsoid, as `seville/data/hts/entd/cleaned.py` computes it |

## Seville elsewhere

| What | Where |
| --- | --- |
| Car passenger walk | eqasim-java's `SevilleCarPassengerPredictor.java` adds it at each end |
| Metro's timetabled feed | `3c_Metro_de_Sevilla_timetabled`: the Metro's headways as gtfstools timetables them, the feed name `fares.py` prices |
