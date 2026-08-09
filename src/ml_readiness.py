import pandas as pd


class MLReadinessChecker:
    """Validates customer features before machine learning."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.copy()

    def check(self):

        print("\n========== ML READINESS CHECK ==========\n")

        feature_columns = [
            "Recency",
            "Frequency",
            "GrossRevenue",
            "Monetary",
            "AverageOrderValue",
            "TotalReturns",
            "UniqueProducts",
            "CustomerLifetime",
            "ReturnRate",
        ]

        features = self.df[feature_columns]

        print(f"Customers: {len(features):,}")
        print(f"Features: {len(feature_columns)}")

        # --------------------------------------------------
        # Missing values
        # --------------------------------------------------

        print("\nMissing Values:")
        print(features.isna().sum())

        # --------------------------------------------------
        # Infinite values
        # --------------------------------------------------

        print("\nInfinite Values:")
        print(
            features.isin(
                [float("inf"), float("-inf")]
            ).sum()
        )

        # --------------------------------------------------
        # Negative values
        # --------------------------------------------------

        print("\nNegative Values:")

        for column in feature_columns:
            count = (features[column] < 0).sum()
            print(f"{column}: {count}")

        # --------------------------------------------------
        # Feature statistics
        # --------------------------------------------------

        print("\nFeature Statistics:")
        print(features.describe().T)

        # --------------------------------------------------
        # Customers with non-positive monetary value
        # --------------------------------------------------

        print("\nCustomers with Non-Positive Monetary:")
        print(
            (features["Monetary"] <= 0).sum()
        )

        # --------------------------------------------------
        # Return rate diagnostics
        # --------------------------------------------------

        print("\nReturnRate > 100%:")
        print(
            (features["ReturnRate"] > 1).sum()
        )

        print("\nReturnRate > 500%:")
        print(
            (features["ReturnRate"] > 5).sum()
        )

        # --------------------------------------------------
        # Correlation matrix
        # --------------------------------------------------

        print("\nCorrelation Matrix:")
        print(
            features.corr().round(2)
        )

        print("\n========== ML READINESS COMPLETE ==========\n")