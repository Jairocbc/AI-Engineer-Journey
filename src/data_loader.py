from pathlib import Path
import pandas as pd


class DataLoader:
    """Loads datasets from the project's data directory."""

    def __init__(self):
        self.project_root = Path(__file__).resolve().parent.parent
        self.raw_data_path = self.project_root / "data" / "raw"

    def load_excel(self, filename: str) -> pd.DataFrame:
        file_path = self.raw_data_path / filename

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        return pd.read_excel(file_path)