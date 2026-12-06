"""AI / ML building blocks: categorization, anomaly detection, forecasting, insights."""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


# --------------------------------------------------------------------------- #
# 1. Transaction categorization (text classification)
# --------------------------------------------------------------------------- #
def _clean_text(text: str) -> str:
    """Lowercase and drop digits / '#' so reference numbers don't matter."""
    return re.sub(r"[#\d]+", " ", text.lower()).strip()


class TransactionCategorizer:
    """TF-IDF character n-grams + logistic regression on the description text."""

    def __init__(self):
        self.pipeline = make_pipeline(
            TfidfVectorizer(preprocessor=_clean_text, analyzer="char_wb", ngram_range=(2, 4)),
            LogisticRegression(C=20, max_iter=1000),  # weak regularization -> more confident probabilities
        )

    def fit(self, descriptions, labels):
        self.pipeline.fit(list(descriptions), list(labels))
        return self

    def predict(self, descriptions):
        """Return (predicted_labels, confidence) for each description."""
        descriptions = list(descriptions)
        proba = self.pipeline.predict_proba(descriptions)
        labels = self.pipeline.classes_[proba.argmax(axis=1)]
        return labels, proba.max(axis=1)

    def evaluate(self, df: pd.DataFrame, test_size: float = 0.25, seed: int = 42) -> float:
        """Train on a split, return accuracy on the held-out part."""
        X_train, X_test, y_train, y_test = train_test_split(
            df["description"], df["category"], test_size=test_size, random_state=seed
        )
        self.fit(X_train, y_train)
        preds, _ = self.predict(X_test)
        return float(accuracy_score(y_test, preds))


# --------------------------------------------------------------------------- #
# 2. Anomaly detection (robust z-score within each category)
# --------------------------------------------------------------------------- #
def detect_anomalies(df: pd.DataFrame, category_col: str = "category", threshold: float = 3.5) -> pd.DataFrame:
    """Flag spending far outside what's normal for its category.

    Uses the modified z-score (median / MAD), which isn't thrown off by the
    outliers it is trying to find. Returns flagged rows sorted by score.
    """
    spend = df[df["amount"] < 0].copy()
    spend["abs_amount"] = spend["amount"].abs()
    spend["anomaly_score"] = 0.0
    for _, group in spend.groupby(category_col):
        median = group["abs_amount"].median()
        mad = (group["abs_amount"] - median).abs().median()
        if mad == 0:  # e.g. fixed rent: nothing to compare against
            continue
        spend.loc[group.index, "anomaly_score"] = 0.6745 * (group["abs_amount"] - median) / mad
    flagged = spend[spend["anomaly_score"] > threshold]
    return flagged.sort_values("anomaly_score", ascending=False).drop(columns="abs_amount")


# --------------------------------------------------------------------------- #
# 3. Spending forecast (linear trend on monthly totals)
# --------------------------------------------------------------------------- #
def monthly_spending(df: pd.DataFrame) -> pd.Series:
    spend = df[df["amount"] < 0].copy()
    spend["month"] = pd.to_datetime(spend["date"]).dt.to_period("M")
    return spend.groupby("month")["amount"].sum().abs().sort_index()


def forecast_spending(df: pd.DataFrame, months_ahead: int = 3) -> pd.DataFrame:
    series = monthly_spending(df)
    if len(series) < 3:
        raise ValueError("Need at least 3 months of data to forecast.")
    x = np.arange(len(series)).reshape(-1, 1)
    model = LinearRegression().fit(x, series.values)
    future_x = np.arange(len(series), len(series) + months_ahead).reshape(-1, 1)
    predicted = np.clip(model.predict(future_x), 0, None)
    months = [str(series.index[-1] + i) for i in range(1, months_ahead + 1)]
    return pd.DataFrame({"month": months, "predicted_spend": predicted.round(2)})


# --------------------------------------------------------------------------- #
# 4. Plain-language insights
# --------------------------------------------------------------------------- #
def generate_insights(df: pd.DataFrame, anomalies: pd.DataFrame, forecast: pd.DataFrame,
                      category_col: str = "category") -> list[str]:
    insights = []
    income = df.loc[df["amount"] > 0, "amount"].sum()
    spending = -df.loc[df["amount"] < 0, "amount"].sum()
    if income > 0:
        rate = (income - spending) / income * 100
        verdict = "healthy" if rate >= 20 else "low" if rate >= 0 else "negative"
        insights.append(f"Savings rate is {rate:.1f}% ({verdict}): income ${income:,.0f} vs spending ${spending:,.0f}.")

    by_cat = (-df[(df["amount"] < 0)].groupby(category_col)["amount"].sum()).sort_values(ascending=False)
    if not by_cat.empty:
        top = by_cat.index[0]
        insights.append(f"Biggest expense category is '{top}' at ${by_cat.iloc[0]:,.0f} ({by_cat.iloc[0] / spending:.0%} of spending).")
        discretionary = by_cat.drop(labels=["rent", "utilities"], errors="ignore")
        if not discretionary.empty:
            insights.append(f"Largest discretionary category: '{discretionary.index[0]}' (${discretionary.iloc[0]:,.0f}).")

    monthly = monthly_spending(df)
    if len(monthly) >= 2:
        change = (monthly.iloc[-1] - monthly.iloc[-2]) / monthly.iloc[-2] * 100
        direction = "up" if change > 0 else "down"
        insights.append(f"Spending in {monthly.index[-1]} is {direction} {abs(change):.1f}% vs {monthly.index[-2]}.")

    if len(anomalies):
        worst = anomalies.iloc[0]
        insights.append(f"{len(anomalies)} unusual charge(s) detected; largest: {worst['description']} "
                        f"for ${abs(worst['amount']):,.2f} on {worst['date']}. Please review.")
    else:
        insights.append("No unusual charges detected.")

    if len(forecast):
        first = forecast.iloc[0]
        insights.append(f"Forecast: about ${first['predicted_spend']:,.0f} of spending expected in {first['month']}.")
    return insights
