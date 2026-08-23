import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

# Generamos un dataset de referencia simulado (baseline de entrenamiento)
reference_data = pd.DataFrame({
    "Recency": [10.0, 20.0, 15.0, 30.0, 5.0],
    "Frequency": [2.0, 5.0, 3.0, 1.0, 8.0],
    "Monetary": [500.0, 1200.0, 800.0, 150.0, 3000.0],
    "HasMultipleOrders": [0, 1, 1, 0, 1],
    "UniqueProducts": [10.0, 25.0, 15.0, 2.0, 50.0],
    "ReturnRate": [0.0, 0.01, 0.02, 0.05, 0.0],
    "CustomerLifetime": [100.0, 200.0, 150.0, 30.0, 400.0],
    "AvgDaysBetweenOrders": [40.0, 30.0, 35.0, 10.0, 20.0],
    "RecentOrders30d": [1.0, 2.0, 1.0, 0.0, 4.0],
    "RecentRevenue30d": [200.0, 500.0, 300.0, 0.0, 1200.0],
    "RecentOrders90d": [2.0, 4.0, 3.0, 1.0, 7.0],
    "RecentRevenue90d": [400.0, 1000.0, 700.0, 150.0, 2500.0]
})

def calculate_drift(current_data_dict: dict) -> dict:
    current_df = pd.DataFrame([current_data_dict])
    
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_data, current_data=current_df)
    
    result = report.as_dict()
    drift_detected = result["metrics"][0]["result"]["dataset_drift"]
    
    return {
        "dataset_drift_detected": drift_detected,
        "metrics_summary": result["metrics"][0]["result"]
    }
