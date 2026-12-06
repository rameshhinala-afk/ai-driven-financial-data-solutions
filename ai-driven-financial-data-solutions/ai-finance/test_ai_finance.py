import unittest

from generate_data import generate
from models import (TransactionCategorizer, detect_anomalies, forecast_spending,
                    generate_insights)


class AIFinanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate(months=8, seed=7)

    def test_data_shape(self):
        self.assertGreater(len(self.df), 100)
        self.assertEqual(int(self.df["injected_anomaly"].sum()), 4)
        self.assertTrue((self.df.loc[self.df["category"] == "income", "amount"] > 0).all())

    def test_categorizer_accuracy(self):
        accuracy = TransactionCategorizer().evaluate(self.df)
        self.assertGreaterEqual(accuracy, 0.9)

    def test_categorizer_predicts_known_merchants(self):
        model = TransactionCategorizer().fit(self.df["description"], self.df["category"])
        labels, conf = model.predict(["Starbucks Coffee #5555", "Netflix #1234", "ACME Corp Payroll Deposit"])
        self.assertEqual(list(labels), ["dining", "subscriptions", "income"])
        # 8 classes -> random guessing would give ~0.125 confidence
        self.assertTrue((conf > 0.25).all())

    def test_anomalies_found_with_few_false_alarms(self):
        flagged = detect_anomalies(self.df)
        injected = set(self.df.index[self.df["injected_anomaly"]])
        self.assertTrue(injected.issubset(set(flagged.index)))
        self.assertLessEqual(len(flagged) - len(injected), 3)

    def test_forecast(self):
        clean = self.df.drop(index=detect_anomalies(self.df).index)
        forecast = forecast_spending(clean, months_ahead=3)
        self.assertEqual(len(forecast), 3)
        self.assertTrue((forecast["predicted_spend"] > 0).all())

    def test_forecast_needs_history(self):
        with self.assertRaises(ValueError):
            forecast_spending(generate(months=2))

    def test_insights(self):
        anomalies = detect_anomalies(self.df)
        forecast = forecast_spending(self.df, 1)
        insights = generate_insights(self.df, anomalies, forecast)
        text = " ".join(insights)
        self.assertIn("Savings rate", text)
        self.assertIn("unusual charge", text)
        self.assertIn("Forecast", text)


if __name__ == "__main__":
    unittest.main()
