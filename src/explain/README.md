# Explainability

I use SHAP to explain the registered models. For each target I take 2,000 rows from the test year and measure how much each feature moves the prediction. Tree models use TreeExplainer, Ridge models use LinearExplainer, and wind direction averages its sin and cos halves. For precipitation I explain the amount half of the two-stage model.

Results go to `reports/shap/<target>.json` (top 10 features by mean |SHAP|) and `reports/shap/<target>.png` (bar chart). The dashboard will show these.

```
python -m src.explain.shap_report
```
