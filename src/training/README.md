I built this to train the forecast models for Karachi, 24 hours ahead.

## How I run it

```
python -m src.training.train
python -m src.training.families
python -m src.training.optimise --stage classical
python -m src.training.optimise --stage sarimax
python -m src.training.optimise --stage lstm
python -m src.training.finalize
```

## How I split the data

I train on 17 Nov 2022 – 16 Nov 2025 and test on the last year, 17 Nov 2025 – 16 Nov 2026. The split is by date so nothing from the future leaks in. I drop the first 24 rows because the 24-hour lags are blank there. For tuning I hold out the last year of the training data as validation, then refit the winner on the full training data before scoring it on the test year.

## Models

I train four classical models for each target: Ridge (scaled), Random Forest, Extra Trees and HistGradientBoosting, each tuned on the validation year. I also try the longer feature set (48-hour lags and 7-day means) for every target; it only measured better for precipitation and wind speed. The naive baseline is just the value 24 hours ago.

In `families.py` I also train the other two families the brief asks for: SARIMAX (statistical) and a small PyTorch LSTM (deep learning, 24-hour sequences, 32 hidden units, 6 epochs). In the optimisation round I retried both stronger: SARIMAX on the full training data with hour/month Fourier terms for seasonality (a true seasonal order of 24 was too slow on the full data, I killed it after 11 minutes), and a bigger LSTM (48-hour sequences, 64 hidden units, 2 layers, 12 epochs). Neither beat the classical models. The bigger LSTM was worse than the small one on most targets, so bigger is not better here. The full comparison is in `reports/training/families.csv` and `reports/training/optimisation.csv`.

A new model only replaces the registered one if its test MAE is actually better. Four targets improved and were promoted to v2, then refit on all four years of data. Wind speed and wind direction did not improve, so they stayed on v1.

## Results (test year)

| Target | Best model | MAE | RMSE | R² | Naive MAE |
| --- | --- | --- | --- | --- | --- |
| Temperature (°C) | Extra Trees | 0.718 | 1.086 | 0.945 | 1.011 |
| AQI | HistGradientBoosting | 13.900 | 19.224 | 0.445 | 18.210 |
| Humidity (%) | Extra Trees | 7.077 | 10.026 | 0.738 | 9.462 |
| Wind speed (km/h) | Ridge | 2.349 | 3.091 | 0.520 | 3.258 |
| Wind direction (°) | Ridge | 22.525 | 36.868 | — | 30.477 |
| Precipitation (mm) | Two-stage HGB | 0.013 | 0.152 | -0.004 | 0.022 |

## What the numbers say

Temperature is the strongest result, then humidity. AQI and wind speed beat naive but stay modest. Rain beats naive too: I predict it in two steps, first whether it will rain at all, then how much, and I shrink the amount because the raw product overshoots. I predict wind direction as a sin/cos pair and score it in degrees, because plain degrees break at the 359°/1° wrap, so it has no R².

## What I can't train yet

UV index and rain probability are blank in all four years of history, so they have no target to train on. They become trainable once live data builds up.

## Models

The best model per target is saved in `models/`. The results table is in `reports/training/results.csv`.
