import pandas as pd
from src.config import FEATURE_COLUMNS, TARGET_COLUMN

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
        # HISTORICAL DATA (Strictly before cutoff)
        # ============================================================
        historical = self.df[self.df["InvoiceDate"] <= self.cutoff_date].copy()
        historical = historical[historical["Customer ID"].notna()].copy()
        purchases = historical[historical["Quantity"] > 0].copy()

        # ============================================================
        # BASIC CUSTOMER FEATURES & RFM
        # ============================================================
        customer_features = (
            historical.groupby("Customer ID")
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

        customer_features["Recency"] = (
            self.cutoff_date - customer_features["LastPurchase"]
        ).dt.days

        customer_features["CustomerLifetime"] = (
            customer_features["LastPurchase"] - customer_features["FirstPurchase"]
        ).dt.days

        # ============================================================
        # RETURN RATE
        # ============================================================
        gross_revenue_safe = customer_features["GrossRevenue"].replace(0, pd.NA)
        customer_features["ReturnRate"] = (
            customer_features["TotalReturns"].abs() / gross_revenue_safe
        )
        customer_features["ReturnRate"] = (
            customer_features["ReturnRate"]
            .replace([float("inf"), -float("inf")], 0)
            .fillna(0)
        )

        # ============================================================
        # ORDER INTERVAL (Fixing the 0 logic)
        # ============================================================
        order_dates = (
            purchases[["Customer ID", "Invoice", "InvoiceDate"]]
            .drop_duplicates()
            .sort_values(["Customer ID", "InvoiceDate"])
        )

        order_dates["DaysBetweenOrders"] = (
            order_dates.groupby("Customer ID")["InvoiceDate"]
            .diff()
            .dt.days
        )

        avg_days_between = (
            order_dates.groupby("Customer ID")["DaysBetweenOrders"]
            .mean()
            .rename("AvgDaysBetweenOrders")
        )

        customer_features = customer_features.merge(
            avg_days_between, on="Customer ID", how="left"
        )

        # Creamos una bandera binaria explícita. 
        # AvgDaysBetweenOrders se queda como NaN intencionalmente para clientes de 1 compra.
        customer_features["HasMultipleOrders"] = (
            customer_features["Frequency"] > 1
        ).astype(int)

        # ============================================================
        # RECENT BEHAVIOR — 30 & 90 DAYS
        # ============================================================
        for days in [30, 90]:
            recent_start = self.cutoff_date - pd.Timedelta(days=days)
            recent_purchases = purchases[purchases["InvoiceDate"] > recent_start]
            
            recent_features = (
                recent_purchases.groupby("Customer ID")
                .agg(
                    **{
                        f"RecentOrders{days}d": ("Invoice", "nunique"),
                        f"RecentRevenue{days}d": ("Net Revenue", "sum"),
                    }
                )
                .reset_index()
            )
            
            customer_features = customer_features.merge(
                recent_features, on="Customer ID", how="left"
            )
            
            # Fill NAs for recent windows with 0
            customer_features[f"RecentOrders{days}d"] = customer_features[f"RecentOrders{days}d"].fillna(0)
            customer_features[f"RecentRevenue{days}d"] = customer_features[f"RecentRevenue{days}d"].fillna(0)

        # ============================================================
        # FUTURE PURCHASE TARGET
        # ============================================================
        future_purchases = self.df[
            (self.df["InvoiceDate"] > self.cutoff_date)
            & (self.df["InvoiceDate"] <= prediction_end)
            & (self.df["Quantity"] > 0)
            & (self.df["Customer ID"].notna())
        ]

        future_customers = set(future_purchases["Customer ID"].unique())
        customer_features[TARGET_COLUMN] = (
            customer_features["Customer ID"].isin(future_customers).astype(int)
        )

        # ============================================================
        # FINAL FEATURE SELECTION FROM CONFIG
        # ============================================================
        # Aseguramos que solo salgan las variables declaradas en config.py
        final_columns = ["Customer ID"] + FEATURE_COLUMNS + [TARGET_COLUMN]
        
        return customer_features[final_columns]