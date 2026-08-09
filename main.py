from src.sales_analysis import SalesAnalyzer
from src.data_inspector import DataInspector
from src.data_loader import DataLoader
from src.data_profiler import DataProfiler
from src.data_validator import DataValidator
from src.data_cleaning import DataCleaner
from src.customer_features import CustomerFeatureEngineer
from src.ml_readiness import MLReadinessChecker
from src.target_engineering import CustomerTargetEngineer
from src.model_comparison import ModelComparison
from src.ml_benchmark import MLBenchmark
from src.model_insights import ModelInsights
from src.hyperparameter_tuning import HyperparameterTuner

print("Loading dataset...")

loader = DataLoader()
df = loader.load_excel("online_retail_II.xlsx")

# ============================================================
# DATA PROFILING
# ============================================================
profiler = DataProfiler(df)
profiler.summary()

# ============================================================
# DATA VALIDATION
# ============================================================
validator = DataValidator(df)
validator.validate()

# ============================================================
# DATA INSPECTION
# ============================================================
inspector = DataInspector(df)
inspector.inspect()

# ============================================================
# DATA CLEANING
# ============================================================
cleaner = DataCleaner(df)
df_clean = cleaner.clean()

print("\n========== CLEANING RESULTS ==========\n")
print(f"Original rows: {len(df):,}")
print(f"Clean rows: {len(df_clean):,}")
print(f"Rows removed: {len(df) - len(df_clean):,}")

# ============================================================
# SALES ANALYSIS
# ============================================================
analyzer = SalesAnalyzer(df_clean)
analyzer.run()

# ============================================================
# CUSTOMER FEATURES
# ============================================================
feature_engineer = CustomerFeatureEngineer(df_clean)
customer_features = feature_engineer.build_features()

print("\n========== CUSTOMER FEATURES ==========\n")
print(f"Customers: {len(customer_features):,}")
print(f"Features: {len(customer_features.columns)}")

print("\nFeature Columns:")
print(customer_features.columns.tolist())

# ============================================================
# ML READINESS
# ============================================================
ml_checker = MLReadinessChecker(customer_features)
ml_checker.check()

# ============================================================
# TEMPORAL MODEL DATASETS
# ============================================================
train_target_engineer = CustomerTargetEngineer(
    df_clean,
    cutoff_date="2010-09-01",
    prediction_window_days=30,
)
train_dataset = train_target_engineer.build_target()

test_target_engineer = CustomerTargetEngineer(
    df_clean,
    cutoff_date="2010-10-02",
    prediction_window_days=30,
)
test_dataset = test_target_engineer.build_target()

print("\n========== TEMPORAL DATASETS ==========\n")
print(f"Training customers: {len(train_dataset):,}")
print(f"Testing customers: {len(test_dataset):,}")

print("\nTraining target:")
print(train_dataset["Repurchased"].value_counts())

print("\nTesting target:")
print(test_dataset["Repurchased"].value_counts())

# ============================================================
# MODEL COMPARISON
# ============================================================
model_comparison = ModelComparison()
results = model_comparison.compare(
    train_dataset=train_dataset,
    test_dataset=test_dataset,
)
# ============================================================
# FULL ML BENCHMARK
# ============================================================

benchmark = MLBenchmark(
    train_dataset=train_dataset,
    test_dataset=test_dataset,
)

benchmark_results = benchmark.run()
# ============================================================
# HYPERPARAMETER TUNING
# ============================================================
tuner = HyperparameterTuner(train_dataset)
tuned_rf = tuner.tune_random_forest()
# ============================================================
# TUNED MODEL - TEMPORAL TEST EVALUATION
# ============================================================

import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

print("\n========== TUNED MODEL TEST EVALUATION ==========\n")

features = [
    "Recency",
    "Frequency",
    "GrossRevenue",
    "Monetary",
    "TotalReturns",
    "UniqueProducts",
    "CustomerLifetime",
    "AverageOrderValue",
    "ReturnRate",
]

X_test = test_dataset[features]
y_test = test_dataset["Repurchased"]

tuned_model = joblib.load(
    "models/tuned_random_forest.pkl"
)

predictions = tuned_model.predict(X_test)
probabilities = tuned_model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test, predictions, zero_division=0
)
recall = recall_score(
    y_test, predictions, zero_division=0
)
f1 = f1_score(
    y_test, predictions, zero_division=0
)
roc_auc = roc_auc_score(
    y_test, probabilities
)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1:        {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nBaseline Random Forest ROC-AUC: 0.6972")
print(f"Tuned Random Forest ROC-AUC:    {roc_auc:.4f}")
print(f"ROC-AUC improvement:            {roc_auc - 0.6972:+.4f}")

# ============================================================
# MODEL INSIGHTS
# ============================================================
print("\n========== MODEL INSIGHTS ==========\n")

features = [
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

insights = ModelInsights(
    model_path="models/best_model_random_forest.pkl",
    feature_names=features,
)

insights.plot_feature_importance()