import pandas as pd


class DataValidator:
    """Performs basic data quality validation."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe

    def validate(self):

        print("\n========== DATA VALIDATION ==========\n")

        print(f"Duplicate rows: {self.df.duplicated().sum()}")

        print(f"Missing Customer IDs: {self.df['Customer ID'].isna().sum()}")

        print(f"Missing Descriptions: {self.df['Description'].isna().sum()}")

        print(f"Negative quantities: {(self.df['Quantity'] < 0).sum()}")

        print(f"Negative prices: {(self.df['Price'] < 0).sum()}")

        print(f"Unique invoices: {self.df['Invoice'].nunique()}")

        print(f"Unique products: {self.df['StockCode'].nunique()}")

        print(f"Unique customers: {self.df['Customer ID'].nunique()}")

        print(f"Countries: {self.df['Country'].nunique()}")

        print(f"Oldest invoice: {self.df['InvoiceDate'].min()}")

        print(f"Newest invoice: {self.df['InvoiceDate'].max()}")