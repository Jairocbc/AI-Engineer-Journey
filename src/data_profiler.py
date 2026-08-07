import pandas as pd


class DataProfiler:
    """Genera un resumen básico del dataset."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe

    def summary(self):
        print("\n========== DATASET SUMMARY ==========\n")

        print(f"Rows: {self.df.shape[0]}")
        print(f"Columns: {self.df.shape[1]}")

        print("\nColumn Names:")
        for column in self.df.columns:
            print(f"- {column}")

        print("\nMissing Values:")
        print(self.df.isnull().sum())

        print("\nData Types:")
        print(self.df.dtypes)