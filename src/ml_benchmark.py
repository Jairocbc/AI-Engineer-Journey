import os
import warnings
import joblib
import pandas as pd

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Importamos las variables centralizadas
from src.config import FEATURE_COLUMNS, TARGET_COLUMN

warnings.filterwarnings("ignore")

class MLBenchmark:
    """
    Compares and optimizes multiple machine learning models
    for temporal customer repurchase prediction.
    """

    def __init__(self, train_dataset, test_dataset):
        self.train_df = train_dataset.copy()
        self.test_df = test_dataset.copy()

        self.feature_columns = FEATURE_COLUMNS
        self.target_column = TARGET_COLUMN

        os.makedirs("models", exist_ok=True)
        os.makedirs("reports", exist_ok=True)

    def prepare_data(self):
        X_train = self.train_df[self.feature_columns]
        y_train = self.train_df[self.target_column]

        X_test = self.test_df[self.feature_columns]
        y_test = self.test_df[self.target_column]

        return X_train, X_test, y_train, y_test

    def evaluate_model(self, model, X_test, y_test):
        predictions = model.predict(X_test)
        
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_test)[:, 1]
        else:
            probabilities = model.decision_function(X_test)

        return {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
        }

    def optimize_model(self, name, model, param_distributions, X_train, y_train, n_iter=10):
        print(f"\nOptimizing {name}...")

        # Validación temporal para evitar Data Leakage
        cv = TimeSeriesSplit(n_splits=3)

        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv,
            random_state=42,
            n_jobs=-1,
            verbose=0,
        )

        search.fit(X_train, y_train)

        print(f"Best CV ROC-AUC: {search.best_score_:.4f}")
        for key, value in search.best_params_.items():
            print(f"- {key}: {value}")

        return search.best_estimator_, search.best_score_

    def run(self):
        X_train, X_test, y_train, y_test = self.prepare_data()

        print("\n========== ML BENCHMARK ==========\n")
        print(f"Training customers: {len(X_train):,}")
        print(f"Testing customers: {len(X_test):,}")
        print(f"Features: {len(self.feature_columns)}")

        results = []
        trained_models = {}

        # --------------------------------------------------------
        # 1. LOGISTIC REGRESSION (Necesita Imputación + Scaler)
        # --------------------------------------------------------
        logistic = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=42)),
        ])
        logistic_params = {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__class_weight": [None, "balanced"],
        }
        logistic, _ = self.optimize_model("Logistic Regression", logistic, logistic_params, X_train, y_train)
        trained_models["Logistic Regression"] = logistic

        # --------------------------------------------------------
        # 2. RANDOM FOREST (Necesita Imputación en Scikit-Learn)
        # --------------------------------------------------------
        rf = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=-999)),
            ("model", RandomForestClassifier(random_state=42, n_jobs=-1)),
        ])
        rf_params = {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [5, 7, 10, None],
            "model__min_samples_split": [2, 5, 10],
            "model__class_weight": [None, "balanced"],
        }
        rf, _ = self.optimize_model("Random Forest", rf, rf_params, X_train, y_train)
        trained_models["Random Forest"] = rf

        # --------------------------------------------------------
        # 3. XGBOOST (Maneja NaNs Nativamente)
        # --------------------------------------------------------
        xgboost = XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=42, n_jobs=-1)
        xgb_params = {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 4, 5, 6],
            "learning_rate": [0.01, 0.05, 0.1],
            "scale_pos_weight": [1, 2, 5]
        }
        xgboost, _ = self.optimize_model("XGBoost", xgboost, xgb_params, X_train, y_train)
        trained_models["XGBoost"] = xgboost

        # --------------------------------------------------------
        # 4. LIGHTGBM (Maneja NaNs Nativamente)
        # --------------------------------------------------------
        lightgbm = LGBMClassifier(objective="binary", random_state=42, n_jobs=-1, verbosity=-1)
        lgbm_params = {
            "n_estimators": [100, 200, 300],
            "max_depth": [-1, 3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
            "class_weight": [None, "balanced"]
        }
        lightgbm, _ = self.optimize_model("LightGBM", lightgbm, lgbm_params, X_train, y_train)
        trained_models["LightGBM"] = lightgbm

        # --------------------------------------------------------
        # FINAL EVALUATION & LEADERBOARD
        # --------------------------------------------------------
        print("\n========== FINAL TEST EVALUATION ==========\n")
        for name, model in trained_models.items():
            metrics = self.evaluate_model(model, X_test, y_test)
            metrics["Model"] = name
            results.append(metrics)
            print(f"{name:<25} ROC-AUC: {metrics['ROC-AUC']:.4f}")

        results_df = pd.DataFrame(results)[
            ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
        ].sort_values("ROC-AUC", ascending=False)

        print("\n========== MODEL LEADERBOARD ==========\n")
        print(results_df.round(4).to_string(index=False))

        # Guardar resultados
        results_df.to_csv("reports/ml_benchmark_results.csv", index=False)

        # Guardar mejor modelo
        best_model_name = results_df.iloc[0]["Model"]
        best_model = trained_models[best_model_name]
        model_filename = best_model_name.lower().replace(" ", "_")
        best_model_path = f"models/best_benchmark_{model_filename}.pkl"
        joblib.dump(best_model, best_model_path)
        print(f"\nBest model ({best_model_name}) saved to '{best_model_path}'")

        return results_df