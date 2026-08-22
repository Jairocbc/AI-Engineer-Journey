import os
import joblib
import pandas as pd
from src.config import FEATURE_COLUMNS

class CustomerPredictor:
    """
    Motor de inferencia en lote para el modelo de predicción de recompra.
    Carga el pipeline serializado y procesa datos nuevos bajo las mismas
    garantías de ingeniería del entrenamiento.
    """

    def __init__(self, model_path: str = "models/best_benchmark_random_forest.pkl"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"El artefacto del modelo no existe en la ruta: {model_path}. "
                "Ejecuta 'python main.py' para entrenar y serializar el modelo."
            )
        
        self.pipeline = joblib.load(model_path)
        self.feature_columns = FEATURE_COLUMNS

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            raise ValueError("El DataFrame de entrada está vacío.")

        missing_cols = [col for col in self.feature_columns if col not in df.columns]
        if missing_cols:
            raise KeyError(
                f"El dataset de inferencia no cumple con el esquema requerido. "
                f"Faltan las siguientes columnas: {missing_cols}"
            )

        X_inference = df[self.feature_columns]

        try:
            probabilities = self.pipeline.predict_proba(X_inference)[:, 1]
        except Exception as e:
            raise RuntimeError(f"Fallo crítico durante la ejecución del modelo: {str(e)}")

        output_df = df.copy()
        output_df["RepurchaseProbability"] = probabilities
        
        output_df["RiskSegment"] = pd.cut(
            probabilities,
            bins=[-float("inf"), 0.30, 0.50, float("inf")],
            labels=["Frío / Bajo Valor", "Potencial Moderado", "Alta Prioridad (Retención)"]
        )

        return output_df