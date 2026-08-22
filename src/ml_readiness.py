import pandas as pd
from src.config import FEATURE_COLUMNS

class MLReadinessChecker:
    """Validates customer features before machine learning."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.copy()

    def check(self):
        print("\n========== ML READINESS CHECK ==========\n")

        # Inyectamos la lista limpia desde nuestro config
        feature_columns = FEATURE_COLUMNS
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
        print(features.isin([float("inf"), float("-inf")]).sum())

        # --------------------------------------------------
        # Negative values
        # --------------------------------------------------
        print("\nNegative Values:")
        for column in feature_columns:
            # Solo verificamos negativos si la columna es numérica
            if pd.api.types.is_numeric_dtype(features[column]):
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
        if "Monetary" in feature_columns:
            print("\nCustomers with Non-Positive Monetary:")
            print((features["Monetary"] <= 0).sum())

        # --------------------------------------------------
        # Return rate diagnostics
        # --------------------------------------------------
        if "ReturnRate" in feature_columns:
            print("\nReturnRate > 100%:")
            print((features["ReturnRate"] > 1).sum())

            print("\nReturnRate > 500%:")
            print((features["ReturnRate"] > 5).sum())

        # --------------------------------------------------
        # Correlation matrix
        # --------------------------------------------------
        print("\nCorrelation Matrix:")
        print(features.corr().round(2))

        print("\n========== ML READINESS COMPLETE ==========\n")