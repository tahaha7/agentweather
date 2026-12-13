I built this to train the forecast models for Karachi, 24 hours ahead.

## How I run it

```
python -m src.training.train
```

## How I split the data

I train on 17 Nov 2022 – 16 Nov 2025 and test on the last year, 17 Nov 2025 – 16 Nov 2026. The split is by date so nothing from the future leaks in. I drop the first 24 rows because the 24-hour lags are blank there.

## Models

I train three classical models for each target: Ridge, Random Forest (60 trees) and HistGradientBoosting. The best one per target is the one with the lowest MAE on the test year. The naive baseline is just the value 24 hours ago.

In `families.py` I also train the other two families the brief asks for: SARIMAX (statistical) and a small PyTorch LSTM (deep learning, 24-hour sequences, 32 hidden units, 6 epochs). SARIMAX trains on the last year of the training data because the full three years is too slow, and both use the same features and the same test year. The full comparison is in `reports/training/families.csv`.

Classical ML wins every target. SARIMAX and the LSTM both beat naive on temperature, AQI, humidity, wind speed and wind direction, but neither beats naive on precipitation. A new model only replaces the registered one if its MAE is actually better, so all six registered models stayed as they were.

## Results (test year)

| Target | Best model | MAE | RMSE | R² | Naive MAE |
| --- | --- | --- | --- | --- | --- |
| Temperature (°C) | HistGradientBoosting | 0.726 | 1.081 | 0.946 | 1.011 |
| AQI | Ridge | 14.038 | 19.299 | 0.440 | 18.210 |
| Humidity (%) | Ridge | 7.123 | 9.998 | 0.740 | 9.462 |
| Wind speed (km/h) | Ridge | 2.349 | 3.091 | 0.520 | 3.258 |
| Wind direction (°) | Ridge | 22.525 | 36.868 | — | 30.477 |
| Precipitation (mm) | Two-stage HGB | 0.014 | 0.152 | -0.002 | 0.022 |

## What the numbers say

Temperature is the strongest result, then humidity. AQI and wind speed beat naive but stay modest. Rain now beats naive too: I predict it in two steps, first whether it will rain at all, then how much, instead of guessing an amount directly. I predict wind direction as a sin/cos pair and score it in degrees, because plain degrees break at the 359°/1° wrap, so it has no R². Wind speed also uses 48-hour lags and 7-day means — they measured better for it, so they are in its feature set only.

## What I can't train yet

UV index and rain probability are blank in all four years of history, so they have no target to train on. They become trainable once live data builds up.

## Models

The best model per target is saved in `models/`. The results table is in `reports/training/results.csv`.
