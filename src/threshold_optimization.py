import os
import joblib
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)


class ThresholdOptimizer:
    """Evaluates classification thresholds for business decision-making."""

    def __init__(
        self,
        model_path,
        test_dataset,
    ):
        self.model_path = model_path
        self.df = test_dataset.copy()

        self.feature_columns = [
            "Recency",
            "Frequency",
            "GrossRevenue",
            "Monetary",
            "TotalReturns",
            "UniqueProducts",
            "CustomerLifetime",
            "AverageOrderValue",
            "ReturnRate",
        ]

        self.target_column = "Repurchased"

    def evaluate(self):

        model = joblib.load(self.model_path)

        X_test = self.df[self.feature_columns]
        y_test = self.df[self.target_column]

        probabilities = model.predict_proba(X_test)[:, 1]

        thresholds = [
            0.20,
            0.25,
            0.30,
            0.35,
            0.40,
            0.45,
            0.50,
            0.55,
            0.60,
            0.65,
            0.70,
            0.75,
            0.80,
        ]

        results = []

        for threshold in thresholds:

            predictions = (
                probabilities >= threshold
            ).astype(int)

            results.append(
                {
                    "Threshold": threshold,
                    "Accuracy": accuracy_score(
                        y_test,
                        predictions,
                    ),
                    "Precision": precision_score(
                        y_test,
                        predictions,
                        zero_division=0,
                    ),
                    "Recall": recall_score(
                        y_test,
                        predictions,
                        zero_division=0,
                    ),
                    "F1": f1_score(
                        y_test,
                        predictions,
                        zero_division=0,
                    ),
                    "Customers Targeted": int(
                        predictions.sum()
                    ),
                }
            )

        results_df = pd.DataFrame(results)

        print(
            "\n========== THRESHOLD OPTIMIZATION ==========\n"
        )

        print(
            results_df.round(4).to_string(
                index=False
            )
        )

        os.makedirs("reports", exist_ok=True)

        output_path = (
            "reports/threshold_metrics.csv"
        )

        results_df.to_csv(
            output_path,
            index=False,
        )

        print(
            f"\nThreshold results saved to '{output_path}'"
        )

        return results_df