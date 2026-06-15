"""
evaluator.py
Regression metrics + residual plots + feature importance.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance


def regression_metrics(y_true, y_pred, log_target=True) -> dict:
    """Return MAE, RMSE, R² on the original scale."""
    if log_target:
        y_true = np.expm1(y_true)
        y_pred = np.expm1(y_pred)
    return {
        "MAE":  round(mean_absolute_error(y_true, y_pred), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 4),
        "R2":   round(r2_score(y_true, y_pred), 4),
        "MAPE": round(np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100, 2),
    }


def compare_models(fitted_models: dict, X_test, y_test, log_target=True) -> pd.DataFrame:
    rows = []
    for name, pipe in fitted_models.items():
        y_pred = pipe.predict(X_test)
        m = regression_metrics(y_test, y_pred, log_target)
        m["Model"] = name
        rows.append(m)
    df = pd.DataFrame(rows).set_index("Model").sort_values("RMSE")
    return df


def plot_residuals(y_true, y_pred, model_name="Model", log_target=True, save_path=None):
    if log_target:
        y_true = np.expm1(np.array(y_true))
        y_pred = np.expm1(np.array(y_pred))
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"{model_name} — Residual Analysis", fontsize=13)

    # Actual vs Predicted
    axes[0].scatter(y_true, y_pred, alpha=0.4, s=15)
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lim, lim, "r--", lw=1.5)
    axes[0].set_xlabel("Actual"); axes[0].set_ylabel("Predicted")
    axes[0].set_title("Actual vs Predicted")

    # Residuals vs Predicted
    axes[1].scatter(y_pred, residuals, alpha=0.4, s=15)
    axes[1].axhline(0, color="r", lw=1.5, ls="--")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Residual")
    axes[1].set_title("Residuals vs Predicted")

    # Residual distribution
    axes[2].hist(residuals, bins=40, edgecolor="white", color="steelblue")
    axes[2].set_xlabel("Residual"); axes[2].set_title("Residual Distribution")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def feature_importance_plot(pipe, feature_names, top_n=20, save_path=None):
    """Extract feature importances from the last step of the pipeline."""
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_)
    else:
        return None

    # Align lengths (after OneHotEncoding the feature count changes)
    n = min(len(imp), top_n)
    idx = np.argsort(imp)[::-1][:n]
    names = [feature_names[i] if i < len(feature_names) else f"f{i}" for i in idx]

    fig, ax = plt.subplots(figsize=(8, n * 0.35 + 1))
    ax.barh(names[::-1], imp[idx[::-1]], color="steelblue")
    ax.set_xlabel("Importance"); ax.set_title(f"Top {n} Feature Importances")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig