import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.inference import CustomerPredictor
from src.data_loader import DataLoader
from src.data_cleaning import DataCleaner
from src.target_engineering import CustomerTargetEngineer

def test_pipeline():
    print("1️⃣ Cargando y limpiando datos para prueba...")
    loader = DataLoader()
    raw_df = loader.load_excel("online_retail_II.xlsx")
    cleaner = DataCleaner(raw_df)
    clean_df = cleaner.clean()

    print("2️⃣ Generando dataset de prueba temporal (cutoff_date: 2010-10-02)...")
    engineer = CustomerTargetEngineer(clean_df, cutoff_date="2010-10-02", prediction_window_days=30)
    test_df = engineer.build_target()

    sample_customers = test_df.sample(5, random_state=42)

    print("3️⃣ Inicializando motor de inferencia único (src.inference.CustomerPredictor)...")
    predictor = CustomerPredictor()

    print("4️⃣ Ejecutando predicción en lote...")
    results = predictor.predict(sample_customers)

    print("\n========== RESULTADOS DE INFERENCIA DE PRUEBA ==========\n")
    cols_to_show = ["Customer ID", "Frequency", "Monetary", "RepurchaseProbability", "RiskSegment"]
    print(results[cols_to_show].to_string(index=False))

if __name__ == "__main__":
    test_pipeline()
