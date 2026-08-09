import os
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


class ModelComparison:
    """Compares candidate models for customer repurchase prediction."""

    def __init__(self):
        self.feature_columns = [
            "Recency",
            "Frequency",
            "Monetary",
            "UniqueProducts",
            "CustomerLifetime",
            "AverageOrderValue",
            "OrdersPerMonth",
            "AvgDaysBetweenOrders",
            "RecentOrders30d",
            "RecentRevenue30d",
            "RecentOrders90d",
            "RecentRevenue90d",
            "ReturnRate",
            "ReturnCount",
            "RevenuePerMonth",
        ]

        self.target_column = "Repurchased"

        os.makedirs("models", exist_ok=True)
        os.makedirs("reports", exist_ok=True)

    def evaluate(self, model, X_train, X_test, y_train, y_test):

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        return {
            "Accuracy": accuracy_score(y_test, predictions),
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
            "ROC-AUC": roc_auc_score(
                y_test,
                probabilities,
            ),
        }

    def compare(self, train_dataset, test_dataset):

        X_train = train_dataset[self.feature_columns]
        y_train = train_dataset[self.target_column]

        X_test = test_dataset[self.feature_columns]
        y_test = test_dataset[self.target_column]

        print("\n========== MODEL COMPARISON ==========\n")

        print(f"Training customers: {len(X_train):,}")
        print(f"Testing customers: {len(X_test):,}")

        models = {
            "Logistic Regression": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=2000,
                            random_state=42,
                        ),
                    ),
                ]
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1,
            ),

            "XGBoost": XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                random_state=42,
                n_jobs=-1,
                eval_metric="logloss",
            ),
        }

        results = []

        best_roc_auc = -1
        best_model_name = None
        best_model = None

        for name, model in models.items():

            metrics = self.evaluate(
                model,
                X_train,
                X_test,
                y_train,
                y_test,
            )

            metrics["Model"] = name

            results.append(metrics)

            if metrics["ROC-AUC"] > best_roc_auc:

                best_roc_auc = metrics["ROC-AUC"]
                best_model_name = name
                best_model = model

        results_df = pd.DataFrame(results)

        results_df = results_df[
            [
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "ROC-AUC",
            ]
        ]

        print(
            results_df.round(4).to_string(index=False)
        )

        metrics_path = "reports/model_metrics.csv"

        results_df.to_csv(
            metrics_path,
            index=False,
        )

        print(
            f"\nMetrics saved to '{metrics_path}'"
        )

        if best_model is not None:

            safe_name = (
                best_model_name
                .replace(" ", "_")
                .lower()
            )

            model_path = (
                f"models/best_model_{safe_name}.pkl"
            )

            joblib.dump(
                best_model,
                model_path,
            )

            print(
                f"Best model: {best_model_name}"
            )

            print(
                f"Model saved to '{model_path}'"
            )

        return results_df