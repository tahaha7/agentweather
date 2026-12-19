# Module 3 — Backfill

I pull four years of past hourly Karachi weather + AQI from the Open-Meteo archive APIs, so I have real history to train on instead of only the hours collected live since Module 2.

## Why the archive, not OpenWeather history

Open-Meteo is my primary source for live data too. For history I use its archive: OpenWeather's timemachine endpoint returns one hour per call, so four years of hourly history would take 35,064 calls, and it carries no precipitation, UV index or rain probability at all. The archive gives the full four years in two calls, with precipitation included.

## Run it

```bash
pip install -r requirements.txt
python -m src.backfill.backfill
python -m src.backfill.backfill --start 2025-01-01 --end 2025-12-31
```

Defaults cover 17 Nov 2022 – 16 Nov 2026 (4 years), ending the day before live collection started, so it never overlaps `hourly_features.csv`. Re-running the same range only adds new rows — old ones are deduped by timestamp.

## What it writes

- `data/raw/backfill_YYYYMMDD_HHMMSS.json` — raw API replies, one per run
- `data/processed/backfill_features.csv` — cleaned hourly rows, same columns as Module 2's `hourly_features.csv` (same cleaning and rolling features, shared code from `src/ingestion/ingest.py`), plus a `*_target` column for each of the eight predicted series holding the value 24 hours ahead. Rows are marked `source=open-meteo`, same as live rows, since both come from Open-Meteo.

Both are git-ignored.

## Targets and the newest 24 hours

Every row except the newest 24 has targets (the value 24 hours ahead). The newest 24 rows have blank targets — nothing 24 hours ahead of them exists in this file yet — and are for forecasting only. Module 6 trains on the rows with targets.

## Two limits of archive data

- **No UV index or rain probability.** The archive API returns them empty, so those two columns stay blank in this file. Live collection from Module 2 is how that history gets built.
- **It is reanalysis data**, not the forecast API, so values for the same hour can differ slightly from live rows. That is why it is kept in its own file instead of merged into `hourly_features.csv` — Module 6 merges the two and prefers live rows on overlap.
