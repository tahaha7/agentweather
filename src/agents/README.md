# Agents

I built four agents as nodes in one LangGraph graph. They share one state, and the state is saved to `logs/agent_state.json` after every run.

## How I run it

```
python -m src.agents.agents --mode hourly
python -m src.agents.agents --mode daily
```

Hourly mode runs Forecast, Alert and Drift. The Weather Report agent runs in daily mode, and also right after a new alert. Adding `--upload-logs` also sends the three logs to the Hopsworks feature store.

## The four agents

**Forecast** takes the latest live hour, builds its features the same way as training, loads the registered models and forecasts all six metrics 24 hours ahead. UV index and rain probability have no trained model yet because the history is blank, so for now I carry the latest live value forward and label it as persistence in the ledger. Every forecast is written to the Forecast Ledger in `logs/forecast_ledger.csv` with the time, metric, forecast, model and version.

**Alert** checks the forecast against fixed hazard rules for all six metrics: AQI bands, heat, heavy rain, rain probability, humidity, UV and wind. If a rule triggers, it writes the alert for the public, sensitive groups and outdoor workers. It uses the Groq API when `GROQ_API_KEY` is set and falls back to a template when it is not, or when the call fails. Every call is logged in `logs/agent_calls.csv` with the prompt, response, latency and status, so failed calls are the failure log.

**Weather Report** writes one news-style report from the forecast and alerts, with the same Groq-or-template setup and the same logging.

For both, I keep the Groq temperature at 0.2 and the numbers come from my forecast, not the model. I check every number in the reply against the numbers I put in the prompt (rounding is fine, so 18 for 17.6 passes). If a number does not match, I throw the reply away, use the template, and log it as `fallback_number_mismatch`.

**Drift** checks two things. Data drift compares the last 168 live hours against the same calendar month in the training years with PSI per key feature, limit 0.25. Model drift compares recent forecast error from the ledger against the validation MAE in the registry, limit 1.5x, and needs at least 10 matched forecasts before it judges. Every check goes to `logs/drift_log.csv`. If a threshold is crossed it writes `logs/retrain.flag`, which is the signal to retrain. Flagged ingestion rows and missing hours from the last 168 hours also go in the drift log as `outage` rows, once each.

The three logs also live in Hopsworks as the `forecast_ledger`, `agent_calls` and `drift_log` feature groups.
