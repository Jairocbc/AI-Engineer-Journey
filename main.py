import joblib
from src.data_loader import DataLoader
from src.data_profiler import DataProfiler
from src.data_validator import DataValidator
from src.data_inspector import DataInspector
from src.data_cleaning import DataCleaner
from src.sales_analysis import SalesAnalyzer
from src.target_engineering import CustomerTargetEngineer
from src.ml_readiness import MLReadinessChecker
from src.ml_benchmark import MLBenchmark
from src.model_insights import ModelInsights
from src.threshold_optimization import ThresholdOptimizer

# ============================================================
# LA MAGIA ESTÁ AQUÍ: Importamos del config
# ============================================================
from src.config import FEATURE_COLUMNS, TARGET_COLUMN

print("🚀 Loading dataset...")
loader = DataLoader()
df = loader.load_excel("online_retail_II.xlsx")

# ============================================================
# 1. EDA & CLEANING
# ============================================================
profiler = DataProfiler(df)
profiler.summary()

validator = DataValidator(df)
validator.validate()

inspector = DataInspector(df)
inspector.inspect()

cleaner = DataCleaner(df)
df_clean = cleaner.clean()

print("\n========== CLEANING RESULTS ==========\n")
print(f"Original rows: {len(df):,}")
print(f"Clean rows: {len(df_clean):,}")
print(f"Rows removed: {len(df) - len(df_clean):,}")

analyzer = SalesAnalyzer(df_clean)
analyzer.run()

# ============================================================
# 2. TEMPORAL MODEL DATASETS (Ingeniería de Características)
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

# ML READINESS (Revisamos que no haya NaNs extraños en Train)
ml_checker = MLReadinessChecker(train_dataset)
ml_checker.check()

# ============================================================
# 3. FULL ML BENCHMARK (Entrena, Optimiza y Compara)
# ============================================================
# Aquí matamos 3 pájaros de un tiro: compara, busca hiperparámetros 
# con TimeSeriesSplit y guarda el mejor modelo.
benchmark = MLBenchmark(
    train_dataset=train_dataset,
    test_dataset=test_dataset,
)
benchmark_results = benchmark.run()

# ============================================================
# 4. BUSINESS CALIBRATION & INSIGHTS
# ============================================================
print("\n========== BUSINESS CALIBRATION ==========\n")

# Extraemos dinámicamente el nombre del mejor modelo que ganó el benchmark
best_model_name = benchmark_results.iloc[0]["Model"]
model_filename = best_model_name.lower().replace(" ", "_")
best_model_path = f"models/best_benchmark_{model_filename}.pkl"

# 4.1 Optimización de Umbrales
optimizer = ThresholdOptimizer(
    model_path=best_model_path,
    test_dataset=test_dataset
)
optimizer.evaluate()

# 4.2 Explicabilidad del modelo (SHAP / Feature Importance)
insights = ModelInsights(
    model_path=best_model_path,
    feature_names=FEATURE_COLUMNS, # <-- Inyectamos la lista limpia de config.py
)
insights.plot_feature_importance()

print("\n✅ Pipeline de AI Engineer completado exitosamente.")