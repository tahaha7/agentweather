# Dashboard

My Streamlit dashboard for AgentWeather. It shows the 24h forecasts, the news-style weather report, agent activity, drift events, failed and fallback calls, EDA, SHAP and the model registry.

Run it locally:

```
streamlit run src/dashboard/app.py
```

It reads my local logs and reports when they exist. On Streamlit Community Cloud there are no local logs, so it falls back to the snapshot in `src/dashboard/data/` that I bundle with the app. The EDA, SHAP and training reports come from `reports/`, which is in the repo.

To deploy: share.streamlit.io, pick this repo and branch `main`, set the main file path to `src/dashboard/app.py`. No secrets are needed for the snapshot. `HOPSWORKS_API_KEY` and `GROQ_API_KEY` are only needed if I wire live reads in later.
