import pandas as pd


class CustomerTargetEngineer:
    """Creates temporal customer features and a repurchase target."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        cutoff_date: str,
        prediction_window_days: int = 30,
    ):
        self.df = dataframe.copy()
        self.cutoff_date = pd.Timestamp(cutoff_date)
        self.prediction_window_days = prediction_window_days

    def build_target(self):

        prediction_end = (
            self.cutoff_date
            + pd.Timedelta(days=self.prediction_window_days)
        )

        # ============================================================
        # HISTORICAL DATA
        # Only information available BEFORE the cutoff is used.
        # ============================================================

        historical = self.df[
            self.df["InvoiceDate"] <= self.cutoff_date
        ].copy()

        historical = historical[
            historical["Customer ID"].notna()
        ].copy()

        # Positive purchases only for behavioral purchase metrics.
        purchases = historical[
            historical["Quantity"] > 0
        ].copy()

        # ============================================================
        # BASIC CUSTOMER FEATURES
        # ============================================================

        customer_features = (
            historical
            .groupby("Customer ID")
            .agg(
                LastPurchase=("InvoiceDate", "max"),
                FirstPurchase=("InvoiceDate", "min"),
                Frequency=("Invoice", "nunique"),
                GrossRevenue=("Gross Revenue", "sum"),
                Monetary=("Net Revenue", "sum"),
                TotalReturns=("Returns", "sum"),
                UniqueProducts=("StockCode", "nunique"),
            )
            .reset_index()
        )

        # ============================================================
        # RECENCY
        # ============================================================

        customer_features["Recency"] = (
            self.cutoff_date
            - customer_features["LastPurchase"]
        ).dt.days

        # ============================================================
        # CUSTOMER LIFETIME
        # ============================================================

        customer_features["CustomerLifetime"] = (
            customer_features["LastPurchase"]
            - customer_features["FirstPurchase"]
        ).dt.days

        # ============================================================
        # AVERAGE ORDER VALUE
        # ============================================================

        customer_features["AverageOrderValue"] = (
            customer_features["Monetary"]
            / customer_features["Frequency"].replace(0, 1)
        )

        # ============================================================
        # RETURN RATE
        # ============================================================

        gross_revenue_safe = (
            customer_features["GrossRevenue"]
            .replace(0, pd.NA)
        )

        customer_features["ReturnRate"] = (
            customer_features["TotalReturns"].abs()
            / gross_revenue_safe
        )

        customer_features["ReturnRate"] = (
            customer_features["ReturnRate"]
            .replace([float("inf"), -float("inf")], 0)
            .fillna(0)
        )

        # ============================================================
        # MONTHLY ACTIVITY
        # ============================================================

        customer_features["CustomerLifetimeMonths"] = (
            customer_features["CustomerLifetime"]
            .clip(lower=1)
            / 30.0
        )

        customer_features["OrdersPerMonth"] = (
            customer_features["Frequency"]
            / customer_features["CustomerLifetimeMonths"]
        )

        customer_features["RevenuePerMonth"] = (
            customer_features["Monetary"]
            / customer_features["CustomerLifetimeMonths"]
        )

        # ============================================================
        # ORDER INTERVAL
        # ============================================================

        order_dates = (
            purchases[
                [
                    "Customer ID",
                    "Invoice",
                    "InvoiceDate",
                ]
            ]
            .drop_duplicates()
            .sort_values(
                ["Customer ID", "InvoiceDate"]
            )
        )

        order_dates["DaysBetweenOrders"] = (
            order_dates
            .groupby("Customer ID")["InvoiceDate"]
            .diff()
            .dt.days
        )

        avg_days_between = (
            order_dates
            .groupby("Customer ID")["DaysBetweenOrders"]
            .mean()
            .rename("AvgDaysBetweenOrders")
        )

        customer_features = customer_features.merge(
            avg_days_between,
            on="Customer ID",
            how="left",
        )

        # Customers with only one order have no interval.
        customer_features["AvgDaysBetweenOrders"] = (
            customer_features["AvgDaysBetweenOrders"]
            .fillna(customer_features["CustomerLifetime"])
            .fillna(0)
        )

        # ============================================================
        # RECENT BEHAVIOR — 30 DAYS
        # ============================================================

        recent_30_start = (
            self.cutoff_date
            - pd.Timedelta(days=30)
        )

        recent_30 = purchases[
            purchases["InvoiceDate"] > recent_30_start
        ]

        recent_30_features = (
            recent_30
            .groupby("Customer ID")
            .agg(
                RecentOrders30d=("Invoice", "nunique"),
                RecentRevenue30d=("Net Revenue", "sum"),
            )
            .reset_index()
        )

        customer_features = customer_features.merge(
            recent_30_features,
            on="Customer ID",
            how="left",
        )

        # ============================================================
        # RECENT BEHAVIOR — 90 DAYS
        # ============================================================

        recent_90_start = (
            self.cutoff_date
            - pd.Timedelta(days=90)
        )

        recent_90 = purchases[
            purchases["InvoiceDate"] > recent_90_start
        ]

        recent_90_features = (
            recent_90
            .groupby("Customer ID")
            .agg(
                RecentOrders90d=("Invoice", "nunique"),
                RecentRevenue90d=("Net Revenue", "sum"),
            )
            .reset_index()
        )

        customer_features = customer_features.merge(
            recent_90_features,
            on="Customer ID",
            how="left",
        )

        # ============================================================
        # RETURN COUNT
        # ============================================================

        returns = historical[
            historical["Quantity"] < 0
        ]

        return_counts = (
            returns
            .groupby("Customer ID")
            .size()
            .rename("ReturnCount")
            .reset_index()
        )

        customer_features = customer_features.merge(
            return_counts,
            on="Customer ID",
            how="left",
        )

        # ============================================================
        # FILL FEATURES CREATED BY WINDOWS
        # ============================================================

        zero_fill_columns = [
            "RecentOrders30d",
            "RecentRevenue30d",
            "RecentOrders90d",
            "RecentRevenue90d",
            "ReturnCount",
        ]

        for column in zero_fill_columns:
            customer_features[column] = (
                customer_features[column]
                .fillna(0)
            )

        # ============================================================
        # CLEAN NUMERIC VALUES
        # ============================================================

        numeric_columns = [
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

        customer_features[numeric_columns] = (
            customer_features[numeric_columns]
            .replace([float("inf"), -float("inf")], 0)
            .fillna(0)
        )

        # ============================================================
        # FUTURE PURCHASE TARGET
        #
        # IMPORTANT:
        # The future period is ONLY used to create the target.
        # It must never enter the features.
        # ============================================================

        future_purchases = self.df[
            (self.df["InvoiceDate"] > self.cutoff_date)
            & (self.df["InvoiceDate"] <= prediction_end)
            & (self.df["Quantity"] > 0)
            & (self.df["Customer ID"].notna())
        ]

        future_customers = set(
            future_purchases["Customer ID"].unique()
        )

        customer_features["Repurchased"] = (
            customer_features["Customer ID"]
            .isin(future_customers)
            .astype(int)
        )

        # ============================================================
        # FINAL FEATURE ORDER
        # ============================================================

        final_columns = [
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
            "OrdersPerMonth",
            "AvgDaysBetweenOrders",
            "RecentOrders30d",
            "RecentRevenue30d",
            "RecentOrders90d",
            "RecentRevenue90d",
            "ReturnRate",
            "ReturnCount",
            "RevenuePerMonth",
            "Repurchased",
        ]

        return customer_features[final_columns]