import pandas as pd


class CustomerFeatureEngineer:
    """Builds customer-level features for machine learning."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.copy()

    def build_features(self):

        # ---------------------------------------------------------
        # 1. Reference date
        # ---------------------------------------------------------

        reference_date = self.df["InvoiceDate"].max() + pd.Timedelta(days=1)

        # ---------------------------------------------------------
        # 2. Separate purchases from returns
        # ---------------------------------------------------------

        purchases = self.df[self.df["Quantity"] > 0].copy()
        returns = self.df[self.df["Quantity"] < 0].copy()

        # ---------------------------------------------------------
        # 3. Customer-level purchase metrics
        # ---------------------------------------------------------

        customer_purchase = (
            purchases.groupby("Customer ID")
            .agg(
                LastPurchase=("InvoiceDate", "max"),
                FirstPurchase=("InvoiceDate", "min"),
                Frequency=("Invoice", "nunique"),
                GrossRevenue=("Revenue", "sum"),
                UniqueProducts=("StockCode", "nunique"),
            )
            .reset_index()
        )

        # ---------------------------------------------------------
        # 4. Customer-level return metrics
        # ---------------------------------------------------------

        customer_returns = (
            returns.groupby("Customer ID")
            .agg(
                TotalReturns=("Revenue", lambda x: x.abs().sum())
            )
            .reset_index()
        )

        # ---------------------------------------------------------
        # 5. Combine purchases and returns
        # ---------------------------------------------------------

        customer_features = customer_purchase.merge(
            customer_returns,
            on="Customer ID",
            how="left",
        )

        customer_features["TotalReturns"] = (
            customer_features["TotalReturns"].fillna(0)
        )

        # ---------------------------------------------------------
        # 6. Net revenue
        # ---------------------------------------------------------

        customer_features["Monetary"] = (
            customer_features["GrossRevenue"]
            - customer_features["TotalReturns"]
        )

        # ---------------------------------------------------------
        # 7. Average Order Value
        # ---------------------------------------------------------

        customer_features["AverageOrderValue"] = (
            customer_features["Monetary"]
            / customer_features["Frequency"]
        )

        # ---------------------------------------------------------
        # 8. Recency
        # ---------------------------------------------------------

        customer_features["Recency"] = (
            reference_date
            - customer_features["LastPurchase"]
        ).dt.days

        # ---------------------------------------------------------
        # 9. Customer lifetime
        # ---------------------------------------------------------

        customer_features["CustomerLifetime"] = (
            customer_features["LastPurchase"]
            - customer_features["FirstPurchase"]
        ).dt.days

        # ---------------------------------------------------------
        # 10. Return rate
        # ---------------------------------------------------------

        customer_features["ReturnRate"] = (
            customer_features["TotalReturns"]
            / customer_features["GrossRevenue"]
        )

        customer_features["ReturnRate"] = (
            customer_features["ReturnRate"].fillna(0)
        )

        # ---------------------------------------------------------
        # 11. Final feature order
        # ---------------------------------------------------------

        customer_features = customer_features[
            [
                "Customer ID",
                "LastPurchase",
                "FirstPurchase",
                "Frequency",
                "GrossRevenue",
                "Monetary",
                "TotalReturns",
                "UniqueProducts",
                "Recency",
                "CustomerLifetime",
                "AverageOrderValue",
                "ReturnRate",
            ]
        ]

        return customer_features