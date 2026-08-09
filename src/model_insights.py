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
        # Extraer el peso matemático de cada variable
        importances = self.model.feature_importances_
        
        # Crear un DataFrame ordenado
        df_imp = pd.DataFrame({
            'Variable': self.feature_names,
            'Importancia': importances
        }).sort_values(by='Importancia', ascending=False)
        
        print("\n========== FEATURE IMPORTANCE ==========\n")
        print(df_imp.to_string(index=False))
        
        # Generar y guardar el gráfico
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Importancia', y='Variable', data=df_imp, palette='viridis')
        plt.title('Importancia de las Variables para la Recompra (Random Forest)')
        plt.xlabel('Peso en la decisión del modelo')
        plt.ylabel('Variable')
        plt.tight_layout()
        
        save_path = 'reports/feature_importance.png'
        plt.savefig(save_path)
        print(f"\n✅ Gráfico de negocio guardado en '{save_path}'")