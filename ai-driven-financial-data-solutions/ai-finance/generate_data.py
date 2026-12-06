"""Generate realistic synthetic personal-finance transactions for the demo.

Usage: python generate_data.py [--months 8] [--out transactions.csv]
"""
import argparse

import numpy as np
import pandas as pd

# category -> (merchant names, min amount, max amount, avg transactions per month)
MERCHANTS = {
    "groceries": (["Whole Foods Market", "Trader Joes", "Walmart Supercenter", "Kroger Fresh Market"], 40, 140, 8),
    "dining": (["Starbucks Coffee", "McDonalds", "Pizza Palace Restaurant", "Local Cafe Bistro"], 6, 60, 10),
    "transport": (["Uber Trip", "Lyft Ride", "Shell Gas Station", "Chevron Fuel"], 8, 70, 6),
    "subscriptions": (["Netflix", "Spotify Premium", "iCloud Storage", "Amazon Prime Membership"], 8, 20, 3),
    "utilities": (["Electric Company Bill", "City Water Department", "Verizon Internet", "Gas Utility Co"], 40, 150, 3),
    "shopping": (["Amazon Marketplace", "Target Store", "Best Buy Electronics", "Nike Store"], 20, 200, 4),
    "health": (["CVS Pharmacy", "Walgreens", "City Dental Clinic", "Fitness Gym Membership"], 15, 120, 2),
}


def generate(months: int = 8, seed: int = 42, end: str = "2026-11-30", n_anomalies: int = 4) -> pd.DataFrame:
    """Return a DataFrame: date, description, amount, category, injected_anomaly.

    Spending is negative, income positive. `injected_anomaly` is ground truth
    for testing the anomaly detector; the models never look at it.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for period in pd.period_range(end=end, periods=months, freq="M"):
        days = period.days_in_month
        rows.append((period.start_time, "ACME Corp Payroll Deposit", 5500.00, "income"))
        rows.append((period.start_time + pd.Timedelta(days=2), "Rent Payment Apartment", -1500.00, "rent"))
        for cat, (names, lo, hi, rate) in MERCHANTS.items():
            for _ in range(rng.poisson(rate)):
                day = int(rng.integers(0, days))
                name = names[int(rng.integers(0, len(names)))]
                desc = f"{name} #{int(rng.integers(1000, 9999))}"
                amount = -round(float(rng.uniform(lo, hi)), 2)
                rows.append((period.start_time + pd.Timedelta(days=day), desc, amount, cat))

    df = pd.DataFrame(rows, columns=["date", "description", "amount", "category"])
    df["injected_anomaly"] = False

    # Inject a few unusually large charges into everyday spending categories.
    candidates = df.index[~df["category"].isin(["income", "rent"])]
    for idx in rng.choice(candidates, size=n_anomalies, replace=False):
        df.loc[idx, "amount"] = -round(float(rng.uniform(600, 1500)), 2)
        df.loc[idx, "injected_anomaly"] = True

    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df.sort_values("date").reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", type=int, default=8)
    parser.add_argument("--out", default="transactions.csv")
    args = parser.parse_args()
    data = generate(months=args.months)
    data.to_csv(args.out, index=False)
    print(f"Wrote {len(data)} transactions to {args.out}")
