"""
preprocessor.py
Full sklearn Pipeline: imputation → encoding → scaling → optional log-transform target.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, RobustScaler
import joblib


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clips numeric features at 1.5× IQR (fitted on train, applied to test)."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor
        self.lower_: dict = {}
        self.upper_: dict = {}

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        for col in X.columns:
            q1, q3 = X[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            self.lower_[col] = q1 - self.factor * iqr
            self.upper_[col] = q3 + self.factor * iqr
        return self

    def transform(self, X, y=None):
        X = pd.DataFrame(X).copy()
        for col in X.columns:
            X[col] = X[col].clip(lower=self.lower_.get(col), upper=self.upper_.get(col))
        return X.values


def build_preprocessor(num_cols: list, cat_cols: list, strategy: str = "median") -> ColumnTransformer:
    """
    Returns a fitted-ready ColumnTransformer.

    numeric  → KNN impute → clip outliers → robust scale
    categoric → most-frequent impute → one-hot encode
    """
    numeric_pipe = Pipeline([
        ("impute", KNNImputer(n_neighbors=5)),
        ("clip",   OutlierClipper(factor=1.5)),
        ("scale",  RobustScaler()),
    ])

    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipe, num_cols),
        ("cat", categorical_pipe, cat_cols),
    ], remainder="drop")

    return preprocessor


def split_features_target(df: pd.DataFrame, target: str = "SalePrice"):
    X = df.drop(columns=[target])
    y = df[target].copy()
    return X, y


def log_transform_target(y: pd.Series) -> pd.Series:
    return np.log1p(y)


def inverse_log_transform(y_pred: np.ndarray) -> np.ndarray:
    return np.expm1(y_pred)


def save_preprocessor(preprocessor, path: str = "models/preprocessor.pkl"):
    joblib.dump(preprocessor, path)
    print(f"[preprocessor] Saved to {path}")


def load_preprocessor(path: str = "models/preprocessor.pkl"):
    return joblib.load(path)