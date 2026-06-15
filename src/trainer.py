"""
trainer.py
Trains Ridge, GBM, XGBoost individually, then stacks them with a meta-learner.
All models sit inside a sklearn Pipeline (preprocessor + estimator).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, KFold
# pyrefly: ignore [missing-import]
from xgboost import XGBRegressor
import joblib
import warnings
warnings.filterwarnings("ignore")


# ── Individual model factories ─────────────────────────────────────────────────

def ridge_pipeline(preprocessor):
    return Pipeline([
        ("prep", preprocessor),
        ("model", Ridge(alpha=10.0)),
    ])


def gbm_pipeline(preprocessor):
    return Pipeline([
        ("prep", preprocessor),
        ("model", GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=42,
        )),
    ])


def xgb_pipeline(preprocessor):
    return Pipeline([
        ("prep", preprocessor),
        ("model", XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0,
        )),
    ])


def rf_pipeline(preprocessor):
    return Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )),
    ])


# ── Ensemble: Stacking ─────────────────────────────────────────────────────────

def stacking_pipeline(preprocessor):
    """
    Level-0 estimators: Ridge + GBM + XGB + RF
    Level-1 meta-learner: Ridge (avoids overfitting)
    Passthrough=True adds original features to meta-learner input.
    """
    estimators = [
        ("ridge", Ridge(alpha=10.0)),
        ("gbm",   GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)),
        ("xgb",   XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=42, verbosity=0)),
        ("rf",    RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1)),
    ]
    stacker = StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=5.0),
        cv=5,
        passthrough=False,
        n_jobs=-1,
    )
    return Pipeline([
        ("prep", preprocessor),
        ("model", stacker),
    ])


# ── Ensemble: Voting ───────────────────────────────────────────────────────────

def voting_pipeline(preprocessor):
    estimators = [
        ("gbm", GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42)),
        ("xgb", XGBRegressor(n_estimators=300, learning_rate=0.05, random_state=42, verbosity=0)),
        ("rf",  RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
    ]
    voter = VotingRegressor(estimators=estimators, n_jobs=-1)
    return Pipeline([
        ("prep", preprocessor),
        ("model", voter),
    ])


# ── Training helpers ───────────────────────────────────────────────────────────

def train_all(X_train, y_train, preprocessor, log_target=True):
    """Fit all pipelines. Returns dict {name: fitted_pipeline}."""
    y = np.log1p(y_train) if log_target else y_train
    models = {
        "Ridge":    ridge_pipeline(preprocessor),
        "GBM":      gbm_pipeline(preprocessor),
        "XGBoost":  xgb_pipeline(preprocessor),
        "RF":       rf_pipeline(preprocessor),
        "Stacking": stacking_pipeline(preprocessor),
        "Voting":   voting_pipeline(preprocessor),
    }
    fitted = {}
    for name, pipe in models.items():
        print(f"  Training {name}...", end=" ", flush=True)
        pipe.fit(X_train, y)
        fitted[name] = pipe
        print("done")
    return fitted


def cv_score(pipe, X, y, log_target=True, n_splits=5):
    """Return mean ± std RMSE via cross-validation (on log scale if applicable)."""
    y_ = np.log1p(y) if log_target else y
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = -cross_val_score(pipe, X, y_, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1)
    return scores.mean(), scores.std()


def save_model(pipe, path: str):
    joblib.dump(pipe, path)


def load_model(path: str):
    return joblib.load(path)

    