import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class ModelInsights:
    """Extrae explicabilidad de negocio a partir de un modelo entrenado."""

    def __init__(self, model_path: str, feature_names: list):
        self.model_path = model_path
        self.feature_names = feature_names

        # Cargar el modelo guardado
        self.model = joblib.load(self.model_path)

        os.makedirs("reports", exist_ok=True)

    def plot_feature_importance(self):
        # Extraer el modelo interno si está dentro de un Pipeline
        if hasattr(self.model, "named_steps"):
            model = self.model.named_steps.get("model")
        else:
            model = self.model

        # Extraer importancia de variables
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_

        elif hasattr(model, "coef_"):
            importances = abs(model.coef_[0])

        else:
            raise AttributeError(
                "El modelo no soporta feature importance."
            )

        # Crear DataFrame ordenado
        df_imp = pd.DataFrame({
            "Variable": self.feature_names,
            "Importancia": importances
        }).sort_values(
            by="Importancia",
            ascending=False
        )

        print("\n========== FEATURE IMPORTANCE ==========\n")
        print(df_imp.to_string(index=False))

        # Generar y guardar gráfico
        plt.figure(figsize=(10, 6))

        sns.barplot(
            x="Importancia",
            y="Variable",
            data=df_imp
        )

        plt.title(
            "Importancia de las Variables para la Recompra"
        )
        plt.xlabel("Importancia")
        plt.ylabel("Variable")
        plt.tight_layout()

        save_path = "reports/feature_importance.png"

        plt.savefig(save_path)

        print(
            f"\n✅ Gráfico de negocio guardado en '{save_path}'"
        )
