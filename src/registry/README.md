# Model registry

I register the six trained models here so the rest of the system always loads the current best version of each one. Every registration gets a version folder under `registry/<target>/v<n>/` with the model file and its metrics, and `registry/index.json` points at the latest version of each target. Each entry saves the model name, MAE, RMSE and R² against the naive baseline, the training dates, the validation dates, and a `current` flag. When a new version is promoted, the old version's flag is set to false. A new model only replaces the current one if its MAE is better. If it is worse or equal, the current version stays and the script prints why. If nothing changed, nothing is re-registered.

The same script also evaluates the registered models on the test year (Nov 2025 to Nov 2026, 8,736 hours): overall error, error by month, and the features each model leans on most, measured by permutation importance. That goes into `registry/evaluation.json`.

Current versions after my optimisation round:

| Target | Model | Version | MAE | Naive MAE |
| --- | --- | --- | --- | --- |
| Temperature | Extra Trees | v2 | 0.718 °C | 1.011 |
| AQI | HistGradientBoosting | v2 | 13.900 | 18.210 |
| Precipitation | Two-stage HGB | v2 | 0.013 mm | 0.022 |
| Humidity | Extra Trees | v2 | 7.077 % | 9.462 |
| Wind speed | Ridge | v1 | 2.349 km/h | 3.258 |
| Wind direction | Ridge | v1 | 22.525° | 30.477 |

The monthly split shows where each model struggles. AQI is worst in December (MAE 23.7, winter smog) and wind direction too (40.2°). Precipitation is worst in August (0.031 mm, monsoon). Temperature holds up all year, worst month February at 1.04 °C.

The features that matter most are mostly persistence: current temperature and its 24h lag for temperature, current AQI and its 24h lag for AQI, current humidity for humidity, current wind speed and its rolling means for wind speed. For precipitation I measured the amount half of the two-stage model, where wind and temperature rolling means come out on top.

Run it with `python -m src.registry.registry`. Adding `--upload` also registers the models in the Hopsworks model registry, using `HOPSWORKS_API_KEY` from `.env`. The agents load models through `load_model(target)` in this module, so they never touch the raw training files.
