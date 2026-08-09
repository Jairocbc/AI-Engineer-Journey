import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


class CustomerRepurchaseModel:
    """Prepares customer data and trains a repurchase prediction model."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.copy()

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

    def prepare_data(self):

        X = self.df[self.feature_columns].copy()
        y = self.df[self.target_column].copy()

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y,
        )

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        return (
            X_train_scaled,
            X_test_scaled,
            y_train,
            y_test,
            scaler,
        )

    def train(self):

        (
            X_train,
            X_test,
            y_train,
            y_test,
            scaler,
        ) = self.prepare_data()

        model = LogisticRegression(
            max_iter=1000,
            random_state=42,
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        print("\n========== MODEL TRAINING ==========\n")

        print(f"Training samples: {len(y_train):,}")
        print(f"Testing samples: {len(y_test):,}")

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                predictions,
                digits=4,
            )
        )

        print("\nConfusion Matrix:")
        print(
            confusion_matrix(
                y_test,
                predictions,
            )
        )

        print("\nROC-AUC:")
        print(
            f"{roc_auc_score(y_test, probabilities):.4f}"
        )

        return model, scaler