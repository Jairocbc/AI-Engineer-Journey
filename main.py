from src.data_loader import DataLoader
from src.data_profiler import DataProfiler

print("Loading dataset...")

loader = DataLoader()

df = loader.load_excel("online_retail_II.xlsx")

profiler = DataProfiler(df)

profiler.summary()