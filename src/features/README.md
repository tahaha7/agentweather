# Module 5 — Features + Hopsworks

Builds the training-ready feature frame from the processed hourly data
and uploads it to the Hopsworks feature store, so Module 6 trains from
one versioned place instead of loose CSVs.

## Run it

```bash
pip install -r requirements.txt
python -m src.features.features
python -m src.features.features --input data/processed/hourly_features.csv
python -m src.features.features --upload
```

The `hopsworks` library lives in the project venv
(`.venv/bin/python`), because the system pip cannot install it. Use the
venv python for the `--upload` run.

## What it writes

`data/processed/featured_features.csv` (generated locally, not
committed): the processed frame plus the 19 new features below, with
the 8 `*_target` columns kept alongside. 35,064 rows in, 35,064 rows
out, same date range.

## The 19 new features

Built on top of what ingestion (Module 2) already computes — hour,
day of week, month, the 6h rolling means, the 1h temperature change
and the 6h precipitation sum are reused, not recomputed.

| Feature | How it is built |
| --- | --- |
| `aqi_lag24`, `temperature_lag24`, `precipitation_lag24`, `humidity_lag24`, `wind_speed_lag24`, `wind_direction_lag24` | Value 24 hours ago. First 24 rows are blank (warm-up) |
| `temp_24h_mean`, `humidity_24h_mean`, `wind_24h_mean`, `aqi_24h_mean` | Mean of the last 24 hours |
| `precip_24h_sum` | Rain total of the last 24 hours (same sum convention as the 6h precipitation sum) |
| `hour_sin`, `hour_cos` | Hour of day on a circle (period 24) |
| `month_sin`, `month_cos` | Month on a circle (period 12) |
| `wind_dir_sin`, `wind_dir_cos` | Wind direction on a circle (period 360°) |
| `is_wet` | 1 when precipitation > 0, else 0 |
| `wet_24h_count` | Wet hours in the last 24 hours |

## What is left out, and why

- **PM2.5 is dropped.** It correlates 0.96 with AQI because AQI is
  converted from it, so keeping both would feed the model the same
  signal twice. The raw backfill file still has it.
- **UV index and rain probability have no features yet.** Both are
  100% blank in the four-year backfill — the archive returns them
  empty — so there is nothing to lag or average. They stay in the
  frame as columns and will fill up from live collection, and the
  features get added once live data builds up.
- **Wind direction is circular.** The raw degree lag is kept, but the
  sin/cos pair is the one training should use — a plain mean of
  degrees is meaningless (359° and 1° average to 180°, not 0°).

## Feature groups in Hopsworks

Project `agentweather_khi_online`, three groups, all keyed on event
time (`time`):

| Group | Contents |
| --- | --- |
| `weather` | Weather metrics, their 6h and 24h features, wind sin/cos, wet-hour features, and the 7 weather `*_target` columns |
| `aqi` | AQI, AQI (OWM scale), PM10, AQICN AQI, fused AQI, AQI 6h/24h features and lag, and `aqi_target` |
| `calendar` | Hour, day of week, month, hour sin/cos, month sin/cos |

The upload (`--upload`) creates each group if it does not exist,
inserts the frame, reads it back and checks the row count matches.
Event time is converted to UTC on upload. The `*_target` columns
travel with the features so training reads features and labels from
the same groups. The newest 24 rows have blank targets — they are
forecast-only, same as in the backfill.

## Hopsworks upload — NOT yet tested live

The upload code is written but has never run against live Hopsworks.
The VM egress proxy refuses connections to `c.app.hopsworks.ai`
(`ProxyError`, remote end closed the connection), retried
2026-12-04 and still refused. The API key itself was never evaluated,
so this is a network block, not a bad key. The same proxy reaches
`api.openweathermap.org` normally.

Do not treat the feature groups as existing until a run prints
`HOPSWORKS UPLOAD OK` with matching read-back counts. When the proxy
clears, run:

```bash
.venv/bin/python ~/workspace/custom-connectors/custom.hopsworks/bin/live_test_hopsworks.py
.venv/bin/python -m src.features.features --upload
```

The login uses the registered `custom.hopsworks` connection through
the surrogate pattern (same as the live-test helper) — the key is
never read, logged or put in a file. The key needs the feature store,
project and jobs scopes.
