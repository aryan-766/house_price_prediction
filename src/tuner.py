"""
tuner.py
GridSearchCV  →  fine-grained exhaustive search
RandomizedSearchCV → fast exploration
Optuna        →  Bayesian optimisation (most efficient)
"""
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, KFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from sklearn.ensemble import GradientBoostingRegressor
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)


CV = KFold(n_splits=5, shuffle=True, random_state=42)
SCORING = "neg_root_mean_squared_error"


# ── Grid Search ────────────────────────────────────────────────────────────────

def grid_search_xgb(preprocessor, X_train, y_train):
    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", XGBRegressor(random_state=42, verbosity=0)),
    ])
    param_grid = {
        "model__n_estimators":   [200, 400],
        "model__max_depth":      [3, 5],
        "model__learning_rate":  [0.05, 0.1],
        "model__subsample":      [0.7, 0.9],
        "model__colsample_bytree": [0.7, 1.0],
    }
    gs = GridSearchCV(pipe, param_grid, cv=CV, scoring=SCORING, n_jobs=-1, verbose=1)
    gs.fit(X_train, np.log1p(y_train))
    print(f"[grid_search_xgb] Best RMSE: {-gs.best_score_:.4f}")
    print(f"[grid_search_xgb] Best params: {gs.best_params_}")
    return gs


def grid_search_gbm(preprocessor, X_train, y_train):
    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", GradientBoostingRegressor(random_state=42)),
    ])
    param_grid = {
        "model__n_estimators":  [100, 300],
        "model__max_depth":     [3, 4, 5],
        "model__learning_rate": [0.05, 0.1],
        "model__subsample":     [0.7, 0.9],
    }
    gs = GridSearchCV(pipe, param_grid, cv=CV, scoring=SCORING, n_jobs=-1, verbose=1)
    gs.fit(X_train, np.log1p(y_train))
    print(f"[grid_search_gbm] Best RMSE: {-gs.best_score_:.4f}")
    return gs


# ── Randomized Search ──────────────────────────────────────────────────────────

def random_search_xgb(preprocessor, X_train, y_train, n_iter=30):
    from scipy.stats import randint, uniform
    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", XGBRegressor(random_state=42, verbosity=0)),
    ])
    param_dist = {
        "model__n_estimators":     randint(100, 600),
        "model__max_depth":        randint(3, 8),
        "model__learning_rate":    uniform(0.01, 0.2),
        "model__subsample":        uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_alpha":        uniform(0, 1),
        "model__reg_lambda":       uniform(0.5, 2),
    }
    rs = RandomizedSearchCV(pipe, param_dist, n_iter=n_iter, cv=CV,
                            scoring=SCORING, n_jobs=-1, random_state=42, verbose=1)
    rs.fit(X_train, np.log1p(y_train))
    print(f"[random_search] Best RMSE: {-rs.best_score_:.4f}")
    return rs


# ── Optuna (Bayesian) ──────────────────────────────────────────────────────────

def optuna_xgb(preprocessor, X_train, y_train, n_trials=50):
    from sklearn.model_selection import cross_val_score

    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 100, 600),
            "max_depth":        trial.suggest_int("max_depth", 3, 8),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 5),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        }
        pipe = Pipeline([
            ("prep", preprocessor),
            ("model", XGBRegressor(**params, random_state=42, verbosity=0)),
        ])
        scores = -cross_val_score(pipe, X_train, np.log1p(y_train),
                                   cv=CV, scoring=SCORING, n_jobs=-1)
        return scores.mean()

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"[optuna] Best RMSE: {study.best_value:.4f}")
    print(f"[optuna] Best params: {study.best_params}")
    # Refit best model on full training data
    best = study.best_params
    best_pipe = Pipeline([
        ("prep", preprocessor),
        ("model", XGBRegressor(**best, random_state=42, verbosity=0)),
    ])
    best_pipe.fit(X_train, np.log1p(y_train))
    return best_pipe, study