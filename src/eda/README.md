# Module 4 — EDA

Exploratory analysis of the full year of backfill history for Karachi,
so the training pipeline in Module 6 starts from facts about the data
instead of guesses.

## Run it

```bash
pip install -r requirements.txt
python -m src.eda.eda
python -m src.eda.eda --input data/processed/backfill_features.csv --out reports/eda
```

## What it writes

Everything goes under `reports/eda/` (generated locally, not committed):

- `summary.md` — the findings in plain text, also printed to the terminal
- `describe.csv`, `monthly_means.csv`, `hourly_means.csv`,
  `persistence.csv`, `correlations.csv`, `aqi_categories.csv`,
  `wind_sectors.csv`
- `plots/` — monthly and hourly temperature/AQI, distributions,
  correlation heatmap, wet hours by month, wind sectors

## What the year looks like

8,760 hourly rows, 17 Nov 2025 – 16 Nov 2026, zero missing hours.
Temperature runs 9.3–41.2°C (mean 26.5, median 27.4). June is the
hottest month (mean 30.6°C), January the coldest (18.7°C). Over a day
it swings from 23.5°C at 06:00 to 30.2°C at 14:00.

AQI (US) runs 15–172 (mean 85.4, median 79). December is the worst
month (mean 105.3), August the cleanest (71.5). By category: Good
2.1% of hours, Moderate 76.1%, Unhealthy for Sensitive Groups 17.6%,
Unhealthy 4.2%. AQI peaks in the morning (mean 94.2 at 09:00) and is
lowest at 05:00 (77.6).

Rain is rare and concentrated: 553 wet hours out of 8,760 (6.3%),
111.4 mm for the whole year, heaviest hour 7.8 mm. July (149 wet
hours) and August (164) hold most of it; December has 3.

Humidity averages 66.4% (August 77.9%, December 48.7%). Wind
averages 10.9 km/h, strongest in June (15.4 km/h), and blows from
the south-west half the time (50.6% of hours).

## How predictable each metric is 24 hours ahead

Correlation of each metric with its own value 24 hours later, plus
the naive baseline error (predicting today's value again tomorrow):

| Metric | Corr with 24h-ahead | Naive MAE |
| --- | --- | --- |
| Temperature | 0.97 | 0.75°C |
| Humidity | 0.84 | 7.27% |
| Wind speed | 0.71 | 2.56 km/h |
| AQI | 0.62 | 15.56 |
| Precipitation | 0.01 | 0.02 mm |
| Wind direction | — (circular) | 24.6° |

Temperature is almost perfectly persistent, so the naive baseline
will be hard to beat on it. Precipitation has no persistence at
all — knowing it rained today says nothing about tomorrow.

## Gaps and things training has to handle

- **UV index and rain probability are blank for the whole year.**
  The archive returns them empty, so neither can be trained from
  history — only live collection from Module 2 builds that data.
- **Precipitation is 93.7% zeros.** A plain regression on mm will
  mostly learn to predict dry hours.
- **Wind direction is circular.** The script scores it with a
  circular error (24.6°) and it needs a sin/cos encoding before
  training — a plain mean of degrees is meaningless.
- **AQI is PM2.5 in disguise.** It correlates 0.99 with PM2.5
  because it is converted from it, so training should use one of
  them, not both.
- **PM10 has dust-event spikes.** Max 504.8 against a mean of 53.6,
  with 124 hours above 150.
