import pandas as pd


class DataCleaner:
    """Cleans and prepares retail transaction data for analysis and ML."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.copy()

    def clean(self):

        # --------------------------------------------------
        # 1. Remove exact duplicate transactions
        # --------------------------------------------------
        self.df = self.df.drop_duplicates()

        # --------------------------------------------------
        # 2. Remove transactions with invalid prices
        # --------------------------------------------------
        self.df = self.df[self.df["Price"] >= 0]

        # --------------------------------------------------
        # 3. Calculate transaction revenue
        # --------------------------------------------------
        self.df["Revenue"] = (
            self.df["Quantity"] * self.df["Price"]
        )

        # --------------------------------------------------
        # 4. Separate sales from returns
        # --------------------------------------------------
        self.df["Gross Revenue"] = self.df["Revenue"].where(
            self.df["Quantity"] > 0,
            0
        )

        self.df["Returns"] = self.df["Revenue"].where(
            self.df["Quantity"] < 0,
            0
        )

        # --------------------------------------------------
        # 5. Net revenue
        # --------------------------------------------------
        self.df["Net Revenue"] = (
            self.df["Gross Revenue"] + self.df["Returns"]
        )

        # --------------------------------------------------
        # 6. Remove rows without a valid customer identifier
        #    ONLY for customer-level ML.
        #
        #    Transaction-level analysis retains these rows.
        # --------------------------------------------------

        self.customer_df = self.df[
            self.df["Customer ID"].notna()
        ].copy()

        # --------------------------------------------------
        # 7. Validate resulting data
        # --------------------------------------------------

        if self.df["Revenue"].isna().any():
            raise ValueError("Revenue contains missing values.")

        if self.df["Net Revenue"].isna().any():
            raise ValueError("Net Revenue contains missing values.")

        if (self.df["Price"] < 0).any():
            raise ValueError("Negative prices remain after cleaning.")

        # --------------------------------------------------
        # 8. Return transaction-level cleaned dataset
        # --------------------------------------------------

        return self.df

    def customer_data(self):
        """Return cleaned transactions with valid Customer IDs."""

        if not hasattr(self, "customer_df"):
            raise RuntimeError(
                "Run clean() before requesting customer-level data."
            )

        return self.customer_df.copy()