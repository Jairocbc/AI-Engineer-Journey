"""
preprocessing.py

Funciones para limpiar y preparar datos antes del análisis.
"""

import pandas as pd


def load_csv(file_path: str) -> pd.DataFrame:
    """
    Carga un archivo CSV y devuelve un DataFrame de pandas.

    Parameters
    ----------
    file_path : str
        Ruta del archivo CSV.

    Returns
    -------
    pd.DataFrame
        DataFrame con los datos cargados.
    """

    return pd.read_csv(file_path)