import os
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import RandomizedSearchCV, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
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

warnings.filterwarnings("ignore")


class MLBenchmark:
    """
    Compares and optimizes multiple machine learning models
    for temporal customer repurchase prediction.
    """

    def __init__(self, train_dataset, test_dataset):

        self.train_df = train_dataset.copy()
        self.test_df = test_dataset.copy()

        self.feature_columns = [
    "Recency",
    "Frequency",
    "Monetary",
    "UniqueProducts",
    "CustomerLifetime",
    "AverageOrderValue",
    "OrdersPerMonth",
    "AvgDaysBetweenOrders",
    "RecentOrders30d",
    "RecentRevenue30d",
    "RecentOrders90d",
    "RecentRevenue90d",
    "ReturnRate",
    "ReturnCount",
    "RevenuePerMonth",
]

        self.target_column = "Repurchased"

        os.makedirs("models", exist_ok=True)
        os.makedirs("reports", exist_ok=True)

    # ============================================================
    # DATA
    # ============================================================

    def prepare_data(self):

        X_train = self.train_df[self.feature_columns]
        y_train = self.train_df[self.target_column]

        X_test = self.test_df[self.feature_columns]
        y_test = self.test_df[self.target_column]

        return X_train, X_test, y_train, y_test

    # ============================================================
    # EVALUATION
    # ============================================================

    def evaluate_model(self, model, X_test, y_test):

        predictions = model.predict(X_test)

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_test)[:, 1]

        else:
            probabilities = model.decision_function(X_test)

        return {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "Recall": recall_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "F1": f1_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "ROC-AUC": roc_auc_score(
                y_test,
                probabilities
            ),
        }

    # ============================================================
    # SEARCH
    # ============================================================

    def optimize_model(
        self,
        name,
        model,
        param_distributions,
        X_train,
        y_train,
        search_type="random",
        n_iter=10,
    ):

        print(f"\nOptimizing {name}...")

        cv = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=42,
        )

        if search_type == "grid":

            search = GridSearchCV(
                estimator=model,
                param_grid=param_distributions,
                scoring="roc_auc",
                cv=cv,
                n_jobs=-1,
                verbose=0,
            )

        else:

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

        print(
            f"Best CV ROC-AUC: "
            f"{search.best_score_:.4f}"
        )

        print("Best parameters:")

        for key, value in search.best_params_.items():
            print(f"- {key}: {value}")

        return search.best_estimator_, search.best_score_

    # ============================================================
    # BENCHMARK
    # ============================================================

    def run(self):

        X_train, X_test, y_train, y_test = self.prepare_data()

        print("\n========== ML BENCHMARK ==========\n")

        print(
            f"Training customers: {len(X_train):,}"
        )

        print(
            f"Testing customers: {len(X_test):,}"
        )

        print(
            f"Features: {len(self.feature_columns)}"
        )

        results = []
        trained_models = {}

        # ========================================================
        # 1. LOGISTIC REGRESSION
        # ========================================================

        logistic = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=42,
                    ),
                ),
            ]
        )

        logistic_params = {
            "model__C": [
                0.01,
                0.1,
                1,
                10,
                100,
            ],
            "model__class_weight": [
                None,
                "balanced",
            ],
        }

        logistic, _ = self.optimize_model(
            "Logistic Regression",
            logistic,
            logistic_params,
            X_train,
            y_train,
            search_type="grid",
        )

        trained_models["Logistic Regression"] = logistic

        # ========================================================
        # 2. RANDOM FOREST
        # ========================================================

        random_forest = RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
        )

        rf_params = {
            "n_estimators": [
                200,
                300,
                500,
            ],
            "max_depth": [
                4,
                5,
                7,
                10,
                None,
            ],
            "min_samples_split": [
                2,
                5,
                10,
                20,
            ],
            "min_samples_leaf": [
                1,
                5,
                10,
                20,
            ],
            "class_weight": [
                None,
                "balanced",
            ],
        }

        random_forest, _ = self.optimize_model(
            "Random Forest",
            random_forest,
            rf_params,
            X_train,
            y_train,
            n_iter=15,
        )

        trained_models["Random Forest"] = random_forest

        # ========================================================
        # 3. XGBOOST
        # ========================================================

        xgboost = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )

        xgb_params = {
            "n_estimators": [
                100,
                200,
                300,
                500,
            ],
            "max_depth": [
                2,
                3,
                4,
                5,
                6,
            ],
            "learning_rate": [
                0.01,
                0.03,
                0.05,
                0.1,
            ],
            "subsample": [
                0.7,
                0.8,
                1.0,
            ],
            "colsample_bytree": [
                0.7,
                0.8,
                1.0,
            ],
            "min_child_weight": [
                1,
                3,
                5,
            ],
        }

        xgboost, _ = self.optimize_model(
            "XGBoost",
            xgboost,
            xgb_params,
            X_train,
            y_train,
            n_iter=15,
        )

        trained_models["XGBoost"] = xgboost

        # ========================================================
        # 4. LIGHTGBM
        # ========================================================

        lightgbm = LGBMClassifier(
            objective="binary",
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )

        lgbm_params = {
            "n_estimators": [
                100,
                200,
                300,
                500,
            ],
            "max_depth": [
                -1,
                3,
                5,
                7,
                10,
            ],
            "num_leaves": [
                7,
                15,
                31,
                63,
            ],
            "learning_rate": [
                0.01,
                0.03,
                0.05,
                0.1,
            ],
            "min_child_samples": [
                10,
                20,
                30,
                50,
            ],
            "subsample": [
                0.7,
                0.8,
                1.0,
            ],
        }

        lightgbm, _ = self.optimize_model(
            "LightGBM",
            lightgbm,
            lgbm_params,
            X_train,
            y_train,
            n_iter=15,
        )

        trained_models["LightGBM"] = lightgbm

        # ========================================================
        # 5. HISTOGRAM GRADIENT BOOSTING
        # ========================================================

        hist_gradient = HistGradientBoostingClassifier(
            random_state=42,
        )

        hist_params = {
            "max_iter": [
                100,
                200,
                300,
            ],
            "learning_rate": [
                0.03,
                0.05,
                0.1,
            ],
            "max_leaf_nodes": [
                7,
                15,
                31,
            ],
            "max_depth": [
                None,
                3,
                5,
                7,
            ],
            "min_samples_leaf": [
                10,
                20,
                30,
            ],
            "l2_regularization": [
                0,
                0.1,
                1,
            ],
        }

        hist_gradient, _ = self.optimize_model(
            "HistGradientBoosting",
            hist_gradient,
            hist_params,
            X_train,
            y_train,
            n_iter=15,
        )

        trained_models["HistGradientBoosting"] = hist_gradient

        # ========================================================
        # 6. SVM
        # ========================================================

        svm = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        probability=True,
                        random_state=42,
                    ),
                ),
            ]
        )

        svm_params = {
            "model__C": [
                0.1,
                1,
                10,
                100,
            ],
            "model__gamma": [
                "scale",
                "auto",
                0.001,
                0.01,
                0.1,
            ],
            "model__kernel": [
                "rbf",
                "linear",
            ],
            "model__class_weight": [
                None,
                "balanced",
            ],
        }

        svm, _ = self.optimize_model(
            "SVM",
            svm,
            svm_params,
            X_train,
            y_train,
            n_iter=10,
        )

        trained_models["SVM"] = svm

        # ========================================================
        # 7. KNN
        # ========================================================

        knn = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    KNeighborsClassifier(),
                ),
            ]
        )

        knn_params = {
            "model__n_neighbors": [
                5,
                10,
                15,
                20,
                30,
                50,
            ],
            "model__weights": [
                "uniform",
                "distance",
            ],
            "model__metric": [
                "euclidean",
                "manhattan",
                "minkowski",
            ],
        }

        knn, _ = self.optimize_model(
            "KNN",
            knn,
            knn_params,
            X_train,
            y_train,
            search_type="grid",
        )

        trained_models["KNN"] = knn

        # ========================================================
        # 8. NEURAL NETWORK
        # ========================================================

        neural_network = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        max_iter=1000,
                        early_stopping=True,
                        validation_fraction=0.15,
                        random_state=42,
                    ),
                ),
            ]
        )

        nn_params = {
            "model__hidden_layer_sizes": [
                (16,),
                (32,),
                (64,),
                (32, 16),
                (64, 32),
            ],
            "model__activation": [
                "relu",
                "tanh",
            ],
            "model__alpha": [
                0.0001,
                0.001,
                0.01,
                0.1,
            ],
            "model__learning_rate_init": [
                0.0005,
                0.001,
                0.005,
            ],
        }

        neural_network, _ = self.optimize_model(
            "Neural Network",
            neural_network,
            nn_params,
            X_train,
            y_train,
            n_iter=10,
        )

        trained_models["Neural Network"] = neural_network

        # ========================================================
        # FINAL TEST EVALUATION
        # ========================================================

        print(
            "\n========== FINAL TEST EVALUATION ==========\n"
        )

        for name, model in trained_models.items():

            metrics = self.evaluate_model(
                model,
                X_test,
                y_test,
            )

            metrics["Model"] = name

            results.append(metrics)

            print(
                f"{name:<25} "
                f"ROC-AUC: {metrics['ROC-AUC']:.4f}"
            )

        # ========================================================
        # RESULTS TABLE
        # ========================================================

        results_df = pd.DataFrame(results)

        results_df = results_df[
            [
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "ROC-AUC",
            ]
        ]

        results_df = results_df.sort_values(
            "ROC-AUC",
            ascending=False,
        )

        print(
            "\n========== MODEL LEADERBOARD ==========\n"
        )

        print(
            results_df.round(4).to_string(
                index=False
            )
        )

        # ========================================================
        # SAVE RESULTS
        # ========================================================

        results_path = "reports/ml_benchmark_results.csv"

        results_df.to_csv(
            results_path,
            index=False,
        )

        print(
            f"\nResults saved to '{results_path}'"
        )

        # ========================================================
        # BEST MODEL
        # ========================================================

        best_model_name = results_df.iloc[0]["Model"]

        best_model = trained_models[
            best_model_name
        ]

        model_filename = (
            best_model_name
            .lower()
            .replace(" ", "_")
        )

        best_model_path = (
            f"models/best_benchmark_{model_filename}.pkl"
        )

        joblib.dump(
            best_model,
            best_model_path,
        )

        print(
            f"Best model: {best_model_name}"
        )

        print(
            f"Best test ROC-AUC: "
            f"{results_df.iloc[0]['ROC-AUC']:.4f}"
        )

        print(
            f"Best model saved to "
            f"'{best_model_path}'"
        )

        return results_df