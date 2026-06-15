"""
feature_engineer.py
Domain-specific feature creation before the sklearn preprocessor runs.
"""
import pandas as pd
import numpy as np


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ── Interaction & ratio features ──────────────────────────────────────────
    if "AveRooms" in df.columns and "AveBedrms" in df.columns:
        df["RoomBedRatio"] = df["AveRooms"] / (df["AveBedrms"] + 1e-6)

    if "Population" in df.columns and "AveOccup" in df.columns:
        df["HouseholdsPerPop"] = df["AveOccup"] / (df["Population"] + 1e-6)

    if "MedInc" in df.columns:
        df["IncomePerRoom"] = df["MedInc"] / (df["AveRooms"] + 1e-6)
        df["HighIncome"] = (df["MedInc"] > df["MedInc"].quantile(0.75)).astype(int)

    # ── Geographic binning ────────────────────────────────────────────────────
    if "Latitude" in df.columns and "Longitude" in df.columns:
        df["LatBin"] = pd.cut(df["Latitude"], bins=5, labels=False)
        df["LngBin"] = pd.cut(df["Longitude"], bins=5, labels=False)
        df["GeoCluster"] = df["LatBin"].astype(str) + "_" + df["LngBin"].astype(str)

    # ── Age / era buckets ────────────────────────────────────────────────────
    if "HouseAge" in df.columns:
        df["AgeBucket"] = pd.cut(
            df["HouseAge"],
            bins=[0, 10, 20, 35, 52],
            labels=["New", "Recent", "Mid", "Old"],
        )

    return df


def get_feature_groups(df: pd.DataFrame, target: str = "SalePrice"):
    """Identify numeric and categorical columns for the preprocessor."""
    drop_cols = {target, "SalePrice"}
    num_cols, cat_cols = [], []
    for col in df.columns:
        if col in drop_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            num_cols.append(col)
        else:
            cat_cols.append(col)
    return num_cols, cat_cols