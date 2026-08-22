"""
config.py
Centralización de variables y configuraciones críticas para el pipeline de ML.
"""
TARGET_COLUMN = "Repurchased"

FEATURE_COLUMNS = [
    "Recency", "Frequency", "Monetary", "HasMultipleOrders",
    "UniqueProducts", "ReturnRate", "CustomerLifetime",
    "AvgDaysBetweenOrders", "RecentOrders30d", "RecentRevenue30d",
    "RecentOrders90d", "RecentRevenue90d"
]

DEFAULT_CUTOFF_DATE = "2010-09-01"
PREDICTION_WINDOW_DAYS = 30
