<!-- @Leopold new file: Leopold's changes on this branch, one row per feature. -->
# Leopold's changes on this branch

| # | Feature | In the e2e run | What it does | Files |
| --- | --- | --- | --- | --- |
| 1 | **Calibration scenario** | Step 1, population | • Raises untagged secondary roads from 30 to 90 km/h where fewer than 5 location candidates lie within 200 m<br>• Adds an 11.25 s wait to every car link into a junction with a traffic light within 30 m<br>• Switch: the alias `matsim.simulation.prepare` | [prepare_calibration.py](../seville/matsim/simulation/prepare_calibration.py) (new)<br>[environment.yml](../environment/environment.yml) (adds pyosmium) |
| 2 | **Motorbike split** | Step 2, mode choice | • Relabels the survey's motorbike trips, which the lab's cleaning gives as car<br>• Counts each household's motorbikes | [motorbike.py](../seville/data/hts/entd/motorbike.py) (new) |
| 3 | **Mode choice adapter** | Step 2, mode choice | • Seville's survey, fares, estimated spec and Biogeme settings, for the `mode-choice` package<br>• Switch: the aliases `mode_choice.adapter.survey` and `mode_choice.adapter.fares` | [README.md](../seville/mode_choice/README.md) (new)<br>[survey.py](../seville/mode_choice/survey.py) (new)<br>[fares.py](../seville/mode_choice/fares.py) (new)<br>[options.py](../seville/mode_choice/options.py) (new)<br>[pipeline_spec.json](../seville/mode_choice/pipeline_spec.json) (new)<br>[biogeme.toml](../seville/mode_choice/biogeme.toml) (new)<br>[\_\_init\_\_.py](../seville/mode_choice/__init__.py) (new) |
| 4 | **Local state ignored** | No effect | Keeps the TomTom key, the caches and the dashboard's fits out of git | [.gitignore](../.gitignore) |
