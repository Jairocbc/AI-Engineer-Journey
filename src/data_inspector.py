import pandas as pd


class DataInspector:
    """Inspects suspicious records in the dataset."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe

    def inspect(self):

        print("\n========== DATA INSPECTION ==========\n")

        print("\nNegative Quantities\n")
        print(self.df[self.df["Quantity"] < 0].head(10))

        print("\nNegative Prices\n")
        print(self.df[self.df["Price"] < 0])

        print("\nDuplicate Rows\n")
        print(self.df[self.df.duplicated()].head(10))