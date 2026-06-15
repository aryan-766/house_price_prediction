"""
data_loader.py
Loads and does an initial sanity-check on the Ames Housing dataset.
Uses sklearn's built-in fetch_california_housing as fallback if no CSV present.
"""
import os
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing


def load_raw(csv_path: str = None) -> pd.DataFrame:
    """Return a raw DataFrame. Uses California Housing if no CSV supplied."""
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"[data_loader] Loaded {df.shape[0]:,} rows from {csv_path}")
        return df

    print("[data_loader] No CSV found – using California Housing dataset.")
    data = fetch_california_housing(as_frame=True)
    df = data.frame.copy()
    df.rename(columns={"MedHouseVal": "SalePrice"}, inplace=True)
    # Inject synthetic categorical columns to demonstrate preprocessing
    rng = np.random.default_rng(42)
    n = len(df)
    df["Neighborhood"] = rng.choice(["Downtown", "Suburbs", "Rural", "Coastal"], size=n)
    df["HouseStyle"] = rng.choice(["1Story", "2Story", "Split", "Ranch"], size=n)
    df["GarageType"] = rng.choice(["Attached", "Detached", "None"], size=n, p=[0.5, 0.3, 0.2])
    # Inject 2% missing values for realism
    for col in ["MedInc", "AveRooms", "Neighborhood"]:
        mask = rng.random(n) < 0.02
        df.loc[mask, col] = np.nan
    return df


def basic_info(df: pd.DataFrame) -> dict:
    """Return a dict of quick summary statistics."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.to_dict(),
        "null_counts": df.isnull().sum().to_dict(),
        "null_pct": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        "describe": df.describe().to_dict(),
    }