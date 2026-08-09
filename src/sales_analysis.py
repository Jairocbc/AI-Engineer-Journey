import pandas as pd


class SalesAnalyzer:
    """Business analysis for retail sales."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.copy()

    def run(self):

        print("\n========== SALES ANALYSIS ==========\n")

        gross_revenue = self.df["Gross Revenue"].sum()
        returns = self.df["Returns"].sum()
        net_revenue = self.df["Net Revenue"].sum()

        return_rate = abs(returns) / gross_revenue if gross_revenue else 0

        print(f"Gross Revenue: £{gross_revenue:,.2f}")
        print(f"Returns: £{returns:,.2f}")
        print(f"Net Revenue: £{net_revenue:,.2f}")
        print(f"Return Rate: {return_rate:.2%}")

        total_orders = self.df["Invoice"].nunique()

        print(f"Total Orders: {total_orders}")

        average_order_value = (
            self.df.groupby("Invoice")["Net Revenue"]
            .sum()
            .mean()
        )

        print(f"Average Net Order Value: £{average_order_value:,.2f}")

        print("\nTop 10 Countries by Net Revenue\n")

        country_sales = (
            self.df.groupby("Country")["Net Revenue"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )

        print(country_sales)

        print("\nTop 10 Products by Net Revenue\n")

        product_sales = (
            self.df.groupby("Description")["Net Revenue"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )

        print(product_sales)