# AI-Driven Financial Data Solutions

A small base project showing four practical AI/ML techniques on personal or
business transaction data. It runs fully offline: no API keys needed.

| Capability | Technique | Where |
|------------|-----------|-------|
| Auto-categorize transactions | TF-IDF character n-grams + Logistic Regression | `models.py` -> `TransactionCategorizer` |
| Detect unusual charges | Robust z-score (median/MAD) per category | `models.py` -> `detect_anomalies` |
| Forecast future spending | Linear regression on monthly totals | `models.py` -> `forecast_spending` |
| Plain-language insights | Rule-based summaries of the results | `models.py` -> `generate_insights` |

## Files

- `generate_data.py` - creates realistic synthetic transactions (with a few injected anomalies)
- `models.py` - the AI components
- `main.py` - runs the full pipeline and saves results to `output/`
- `test_ai_finance.py` - unit tests

## Quick start

```bash
pip install -r requirements.txt
python -m unittest -v     # run tests
python main.py            # generates sample data, trains, reports
```

## Using your own data

Provide a CSV with columns `date` (YYYY-MM-DD), `description`, `amount`
(spending negative, income positive) and a `category` column for at least some
history so the model can learn your labels:

```bash
python main.py --data my_transactions.csv --months-ahead 6
```

## Output

`output/categorized_transactions.csv`, `output/anomalies.csv`, `output/forecast.csv`

## Ideas for next steps

- Swap the forecast for Prophet / ARIMA, or per-category forecasts
- Use an LLM to write the insights or answer questions about the data
- Add a Streamlit dashboard
- Connect to real bank data (Plaid, open banking APIs)
