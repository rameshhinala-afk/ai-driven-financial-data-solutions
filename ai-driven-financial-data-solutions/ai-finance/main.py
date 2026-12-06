"""AI-Driven Financial Data Solutions: end-to-end demo pipeline.

Usage:
    python main.py                       # generates sample data if missing, runs everything
    python main.py --data my_file.csv    # your own CSV: date, description, amount [, category]
"""
import argparse
import os

import pandas as pd

from generate_data import generate
from models import (TransactionCategorizer, detect_anomalies, forecast_spending,
                    generate_insights)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="transactions.csv", help="input CSV (created if it doesn't exist)")
    parser.add_argument("--out", default="output", help="folder for result files")
    parser.add_argument("--months-ahead", type=int, default=3, help="forecast horizon in months")
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"{args.data} not found - generating sample data.")
        generate().to_csv(args.data, index=False)
    df = pd.read_csv(args.data)
    missing = {"date", "description", "amount"} - set(df.columns)
    if missing:
        raise SystemExit(f"Input CSV is missing required columns: {sorted(missing)}")
    os.makedirs(args.out, exist_ok=True)
    print(f"Loaded {len(df)} transactions ({df['date'].min()} to {df['date'].max()})\n")

    # 1. Categorization
    categorizer = TransactionCategorizer()
    if "category" in df.columns:
        accuracy = categorizer.evaluate(df)
        print(f"[1] Categorizer accuracy on held-out data: {accuracy:.1%}")
        categorizer.fit(df["description"], df["category"])
    else:
        raise SystemExit("Add a 'category' column with some labelled rows so the model can learn from them.")
    labels, confidence = categorizer.predict(df["description"])
    df["predicted_category"] = labels
    df["confidence"] = confidence.round(3)
    print(f"    Lowest-confidence prediction: {confidence.min():.2f}\n")

    # 2. Anomalies
    anomalies = detect_anomalies(df, category_col="predicted_category")
    print(f"[2] Unusual charges found: {len(anomalies)}")
    for _, r in anomalies.head(5).iterrows():
        print(f"    {r['date']}  {r['description']:<32} ${abs(r['amount']):>9,.2f}  (score {r['anomaly_score']:.1f})")
    print()

    # 3. Forecast (anomalies removed so one-off spikes don't distort the trend)
    forecast = forecast_spending(df.drop(index=anomalies.index), args.months_ahead)
    print("[3] Spending forecast:")
    for _, r in forecast.iterrows():
        print(f"    {r['month']}: ${r['predicted_spend']:,.0f}")
    print()

    # 4. Insights
    print("[4] Insights:")
    for line in generate_insights(df, anomalies, forecast, category_col="predicted_category"):
        print(f"    - {line}")

    df.to_csv(os.path.join(args.out, "categorized_transactions.csv"), index=False)
    anomalies.to_csv(os.path.join(args.out, "anomalies.csv"), index=False)
    forecast.to_csv(os.path.join(args.out, "forecast.csv"), index=False)
    print(f"\nResults saved in ./{args.out}/")


if __name__ == "__main__":
    main()
