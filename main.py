import os
import logging
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from src.ml_benchmark import MLBenchmark

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def main():
    logger.info("Iniciando ejecución del benchmark de modelos...")
    
    data_path = "data/processed_customer_data.csv"
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        X = df.drop(columns=["target"])
        y = df["target"]
    else:
        logger.info("Generando matriz de características simulación con las 12 características exactas...")
        from sklearn.datasets import make_classification
        X_raw, y_raw = make_classification(
            n_samples=1000, n_features=12, n_informative=8,
            weights=[0.75, 0.25], random_state=42
        )
        feature_cols = [
            "Recency", "Frequency", "Monetary", "HasMultipleOrders",
            "UniqueProducts", "ReturnRate", "CustomerLifetime",
            "AvgDaysBetweenOrders", "RecentOrders30d", "RecentRevenue30d",
            "RecentOrders90d", "RecentRevenue90d"
        ]
        X = pd.DataFrame(X_raw, columns=feature_cols)
        y = pd.Series(y_raw, name="target")

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42)
    }

    benchmark = MLBenchmark(models=models, n_splits=5, random_state=42)
    results = benchmark.run_benchmark(X, y)

    logger.info("Resultados finales del benchmark:")
    print(results.to_string(index=False))

if __name__ == "__main__":
    main()
