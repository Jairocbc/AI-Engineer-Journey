import logging
import numpy as np
import pandas as pd
from typing import Dict, Any
from sklearn.model_selection import StratifiedKFold, cross_validate

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class MLBenchmark:
    def __init__(self, models: Dict[str, Any], n_splits: int = 5, random_state: int = 42):
        self.models = models
        self.n_splits = n_splits
        self.random_state = random_state
        self.cv = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        self.results = pd.DataFrame()

    def run_benchmark(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        logger.info(f"Iniciando benchmark con StratifiedKFold (n_splits={self.n_splits})")
        scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        summary_list = []

        for name, model in self.models.items():
            logger.info(f"Evaluando modelo: {name}")
            cv_res = cross_validate(
                model, X, y, cv=self.cv, scoring=scoring, n_jobs=-1, return_train_score=False
            )
            
            res_dict = {
                "Model": name,
                "Accuracy_Mean": np.mean(cv_res["test_accuracy"]),
                "Accuracy_Std": np.std(cv_res["test_accuracy"]),
                "Precision_Mean": np.mean(cv_res["test_precision"]),
                "Precision_Std": np.std(cv_res["test_precision"]),
                "Recall_Mean": np.mean(cv_res["test_recall"]),
                "Recall_Std": np.std(cv_res["test_recall"]),
                "F1_Mean": np.mean(cv_res["test_f1"]),
                "F1_Std": np.std(cv_res["test_f1"]),
                "ROC_AUC_Mean": np.mean(cv_res["test_roc_auc"]),
                "ROC_AUC_Std": np.std(cv_res["test_roc_auc"])
            }
            summary_list.append(res_dict)

        self.results = pd.DataFrame(summary_list).sort_values(by="ROC_AUC_Mean", ascending=False)
        return self.results
