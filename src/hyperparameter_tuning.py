import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV

class HyperparameterTuner:
    """Busca la mejor configuración de hiperparámetros para el modelo."""
    
    def __init__(self, train_dataset: pd.DataFrame):
        self.df = train_dataset.copy()
        self.feature_columns = [
            "Recency", "Frequency", "GrossRevenue", "Monetary",
            "TotalReturns", "UniqueProducts", "CustomerLifetime",
            "AverageOrderValue", "ReturnRate"
        ]
        self.target_column = "Repurchased"
        os.makedirs("models", exist_ok=True)

    def tune_random_forest(self):
        X_train = self.df[self.feature_columns]
        y_train = self.df[self.target_column]

        # 1. Definir el espacio de búsqueda (las opciones a probar)
        # Nota: 'class_weight': ['balanced'] es la clave secreta para mejorar nuestro Recall
        param_dist = {
            'n_estimators': [100, 200, 300, 500],
            'max_depth': [5, 8, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 5, 10],
            'class_weight': ['balanced', None] 
        }

        rf = RandomForestClassifier(random_state=42, n_jobs=-1)

        # 2. Configurar la búsqueda aleatoria
        # Probará 10 combinaciones distintas al azar usando Validación Cruzada (cv=3)
        random_search = RandomizedSearchCV(
            estimator=rf,
            param_distributions=param_dist,
            n_iter=10, 
            scoring='roc_auc',
            cv=3, 
            random_state=42,
            n_jobs=-1,
            verbose=1
        )

        print("\n========== HYPERPARAMETER TUNING ==========\n")
        print("Iniciando búsqueda de hiperparámetros para Random Forest...")
        print("Esto puede tardar unos segundos...\n")
        
        # 3. Entrenar y buscar
        random_search.fit(X_train, y_train)

        best_model = random_search.best_estimator_
        
        print("\n✅ Búsqueda completada.")
        print(f"Mejor ROC-AUC en validación cruzada: {random_search.best_score_:.4f}")
        print("\nMejores hiperparámetros encontrados:")
        for param, value in random_search.best_params_.items():
            print(f" - {param}: {value}")

        # 4. Guardar el modelo optimizado como nuestra nueva arma secreta
        save_path = "models/tuned_random_forest.pkl"
        joblib.dump(best_model, save_path)
        print(f"\n✅ Modelo optimizado guardado en '{save_path}'")

        return best_model