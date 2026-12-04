# Module 4 — EDA

Exploratory analysis of the four years of backfill history for Karachi,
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

## What the four years look like

35,064 hourly rows, 17 Nov 2022 – 16 Nov 2026, zero missing hours.
Temperature runs 8.9–41.6°C (mean 26.5, median 27.4). June is the
hottest month (mean 30.6°C), January the coldest (19.1°C). Over a day
it swings from 23.4°C at 06:00 to 30.4°C at 14:00.

AQI (US) runs 2–389 (mean 87.0, median 78). January is the worst
month (mean 114.4), August the cleanest (69.9). By category: Good
2.9% of hours, Moderate 73.2%, Unhealthy for Sensitive Groups 16.6%,
Unhealthy 7.2%, Very Unhealthy 0.1%, Hazardous 0.0%. AQI peaks in the
morning (mean 92.6 at 09:00) and is lowest at 05:00 (80.1).

Rain is rare and concentrated: 2,219 wet hours out of 35,064 (6.3%),
831.6 mm over the four years, heaviest hour 16.5 mm. July (536 wet
hours) and August (833) hold most of it; December has 3.

Humidity averages 66.0% (August 80.1%, December 46.0%). Wind
averages 13.9 km/h, strongest in June (18.7 km/h), and blows from
the south-west 46.5% of hours.

## How predictable each metric is 24 hours ahead

Correlation of each metric with its own value 24 hours later, plus
the naive baseline error (predicting today's value again tomorrow):

| Metric | Corr with 24h-ahead | Naive MAE |
| --- | --- | --- |
| Temperature | 0.97 | 0.78°C |
| Humidity | 0.83 | 7.86% |
| Wind speed | 0.76 | 3.42 km/h |
| AQI | 0.69 | 16.06 |
| Precipitation | 0.08 | 0.04 mm |
| Wind direction | — (circular) | 27.1° |

Temperature is almost perfectly persistent, so the naive baseline
will be hard to beat on it. Precipitation has almost no persistence
— knowing it rained today says little about tomorrow.

## Gaps and things training has to handle

- **UV index and rain probability are blank for the whole four years.**
  The archive returns them empty, so neither can be trained from
  history — only live collection from Module 2 builds that data.
- **Precipitation is 93.7% zeros.** A plain regression on mm will
  mostly learn to predict dry hours.
- **Wind direction is circular.** The script scores it with a
  circular error (27.1°) and it needs a sin/cos encoding before
  training — a plain mean of degrees is meaningless.
- **AQI is PM2.5 in disguise.** It correlates 0.96 with PM2.5
  because it is converted from it, so training should use one of
  them, not both.
- **PM10 has dust-event spikes.** Max 504.8 against a mean of 62.5,
  with 1,014 hours above 150.
