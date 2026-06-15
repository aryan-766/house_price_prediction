"""
app.py  —  House Price Prediction · Streamlit Frontend
Run:  streamlit run app.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from src.data_loader import load_raw, basic_info
from src.feature_engineer import engineer, get_feature_groups
from src.preprocessor import build_preprocessor, split_features_target
from src.trainer import train_all, cv_score
from src.evaluator import regression_metrics, compare_models, plot_residuals, feature_importance_plot

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card{background:#f8f9fa;border-radius:10px;padding:1rem;text-align:center;border:1px solid #e9ecef}
    .metric-value{font-size:1.8rem;font-weight:600;color:#1a1a2e}
    .metric-label{font-size:0.8rem;color:#6c757d;text-transform:uppercase;letter-spacing:.05em}
    .stTabs [data-baseweb="tab-list"]{gap:8px}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("🏠 House Price Predictor")
st.sidebar.markdown("---")

test_size   = st.sidebar.slider("Test split %", 10, 40, 20) / 100
log_target  = st.sidebar.checkbox("Log-transform target", True)
n_cv_folds  = st.sidebar.slider("CV folds", 3, 10, 5)
selected_models = st.sidebar.multiselect(
    "Models to train",
    ["Ridge", "GBM", "XGBoost", "RF", "Stacking", "Voting"],
    default=["Ridge", "GBM", "XGBoost", "Stacking"],
)
run_btn = st.sidebar.button("🚀  Train models", use_container_width=True)

# ── Main ───────────────────────────────────────────────────────────────────────
st.title("🏠 House Price Prediction Pipeline")
st.markdown("End-to-end ML: EDA → preprocessing → ensemble training → evaluation")
st.markdown("---")

tabs = st.tabs(["📊 EDA", "🔧 Preprocessing", "🤖 Training & CV", "📈 Evaluation", "🎛️ Predict"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 – EDA
# ─────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    st.header("Exploratory Data Analysis")
    df_raw = load_raw()
    info = basic_info(df_raw)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{info['shape'][0]:,}")
    c2.metric("Columns", info['shape'][1])
    c3.metric("Missing cells", sum(info['null_counts'].values()))
    c4.metric("Numeric features", sum(1 for t in info['dtypes'].values() if np.issubdtype(t, np.number)))

    st.subheader("Sample data")
    st.dataframe(df_raw.head(10), use_container_width=True)

    st.subheader("Missing values")
    null_df = pd.DataFrame({"Count": info["null_counts"], "Pct (%)": info["null_pct"]})
    null_df = null_df[null_df["Count"] > 0]
    if not null_df.empty:
        st.dataframe(null_df, use_container_width=True)
    else:
        st.success("No missing values!")

    st.subheader("Target distribution")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    df_raw["SalePrice"].hist(bins=50, ax=axes[0], color="steelblue", edgecolor="white")
    axes[0].set_title("SalePrice — raw"); axes[0].set_xlabel("Price")
    np.log1p(df_raw["SalePrice"]).hist(bins=50, ax=axes[1], color="darkorange", edgecolor="white")
    axes[1].set_title("SalePrice — log1p"); axes[1].set_xlabel("log1p(Price)")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Correlation heatmap")
    num_df = df_raw.select_dtypes(include=np.number).dropna(axis=1)
    fig2, ax2 = plt.subplots(figsize=(10, 7))
    sns.heatmap(num_df.corr(), annot=False, cmap="coolwarm", center=0, ax=ax2, linewidths=0.5)
    ax2.set_title("Feature Correlation Matrix")
    st.pyplot(fig2)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 – Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.header("Preprocessing Pipeline")
    df_eng = engineer(df_raw)

    st.subheader("After feature engineering")
    new_cols = [c for c in df_eng.columns if c not in df_raw.columns]
    st.info(f"✅  {len(new_cols)} new features created: `{'`, `'.join(new_cols)}`")
    st.dataframe(df_eng.head(8), use_container_width=True)

    st.subheader("Pipeline architecture")
    st.code("""
ColumnTransformer
├── Numeric columns
│   ├── KNNImputer(n_neighbors=5)
│   ├── OutlierClipper(factor=1.5)   ← custom transformer
│   └── RobustScaler()
└── Categorical columns
    ├── SimpleImputer(most_frequent)
    └── OneHotEncoder(handle_unknown=ignore)
""")

    X, y = split_features_target(df_eng)
    num_cols, cat_cols = get_feature_groups(df_eng)
    st.info(f"Numeric: {len(num_cols)} cols  |  Categorical: {len(cat_cols)} cols")

    prep = build_preprocessor(num_cols, cat_cols)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42)
    X_tr_t = prep.fit_transform(X_train_raw, y_train)
    X_te_t = prep.transform(X_test_raw)

    c1, c2 = st.columns(2)
    c1.metric("Train shape", f"{X_tr_t.shape[0]} × {X_tr_t.shape[1]}")
    c2.metric("Test shape",  f"{X_te_t.shape[0]} × {X_te_t.shape[1]}")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 – Training & CV
# ─────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.header("Model Training & Cross Validation")

    if run_btn:
        df_eng = engineer(load_raw())
        X, y   = split_features_target(df_eng)
        num_cols, cat_cols = get_feature_groups(df_eng)
        prep = build_preprocessor(num_cols, cat_cols)
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42)

        with st.spinner("Training models…"):
            fitted = train_all(X_train_raw, y_train, prep, log_target=log_target)
            # Keep only selected
            fitted = {k: v for k, v in fitted.items() if k in selected_models}

        st.session_state["fitted"]      = fitted
        st.session_state["X_test_raw"]  = X_test_raw
        st.session_state["y_test"]      = y_test
        st.session_state["prep"]        = prep
        st.session_state["log_target"]  = log_target
        st.success("✅  Training complete!")

        st.subheader(f"{n_cv_folds}-Fold Cross Validation RMSE")
        cv_rows = []
        for name, pipe in fitted.items():
            mu, std = cv_score(pipe, X_train_raw, y_train, log_target=log_target, n_splits=n_cv_folds)
            cv_rows.append({"Model": name, "Mean RMSE": round(mu, 4), "Std": round(std, 4)})
        cv_df = pd.DataFrame(cv_rows).sort_values("Mean RMSE")
        st.dataframe(cv_df.set_index("Model"), use_container_width=True)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(cv_df["Model"], cv_df["Mean RMSE"], color="steelblue")
        ax.set_xlabel("Mean CV RMSE (log scale)")
        ax.set_title("Cross Validation RMSE Comparison")
        st.pyplot(fig)
    else:
        st.info("👈  Configure options in the sidebar and click **Train models**.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 – Evaluation
# ─────────────────────────────────────────────────────────────────────────────
with tabs[3]:
    st.header("Test Set Evaluation")
    if "fitted" in st.session_state:
        fitted      = st.session_state["fitted"]
        X_test_raw  = st.session_state["X_test_raw"]
        y_test      = st.session_state["y_test"]
        log_target  = st.session_state["log_target"]

        metrics_df = compare_models(fitted, X_test_raw, y_test, log_target=log_target)
        st.subheader("Metrics comparison")
        st.dataframe(metrics_df.style.highlight_min(axis=0, color="#d4f1e4"), use_container_width=True)

        best_name = metrics_df.index[0]
        st.success(f"🏆  Best model: **{best_name}** (RMSE = {metrics_df.loc[best_name,'RMSE']})")

        st.subheader("Residual analysis")
        sel = st.selectbox("Select model for residual plot", list(fitted.keys()))
        y_pred = fitted[sel].predict(X_test_raw)
        fig_r = plot_residuals(y_test.values, y_pred, model_name=sel, log_target=log_target)
        st.pyplot(fig_r)
    else:
        st.info("Run training first (Tab 3).")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 – Live Predict
# ─────────────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.header("🎛️  Live Prediction")
    if "fitted" in st.session_state:
        fitted = st.session_state["fitted"]
        model_choice = st.selectbox("Model", list(fitted.keys()))

        with st.form("predict_form"):
            c1, c2, c3 = st.columns(3)
            med_inc   = c1.number_input("Median Income (×$10k)", 0.5, 15.0, 5.0, 0.5)
            house_age = c2.number_input("House age (years)", 1, 52, 20)
            ave_rooms = c3.number_input("Avg rooms", 1.0, 20.0, 5.0, 0.5)
            ave_bedrms= c1.number_input("Avg bedrooms", 1.0, 10.0, 1.2, 0.1)
            population= c2.number_input("Block population", 100, 5000, 1500)
            ave_occup = c3.number_input("Avg occupants", 1.0, 10.0, 3.0, 0.5)
            latitude  = c1.number_input("Latitude",  32.0, 42.0, 37.5, 0.1)
            longitude = c2.number_input("Longitude", -125.0, -114.0, -122.0, 0.1)
            neighborhood = c3.selectbox("Neighborhood", ["Downtown", "Suburbs", "Rural", "Coastal"])
            house_style  = c1.selectbox("House style", ["1Story", "2Story", "Split", "Ranch"])
            garage_type  = c2.selectbox("Garage type", ["Attached", "Detached", "None"])
            submitted = st.form_submit_button("Predict price →")

        if submitted:
            row = pd.DataFrame([{
                "MedInc": med_inc, "HouseAge": house_age, "AveRooms": ave_rooms,
                "AveBedrms": ave_bedrms, "Population": population, "AveOccup": ave_occup,
                "Latitude": latitude, "Longitude": longitude,
                "Neighborhood": neighborhood, "HouseStyle": house_style, "GarageType": garage_type,
            }])
            row = engineer(row)
            pred = fitted[model_choice].predict(row)[0]
            price = np.expm1(pred) if log_target else pred
            st.metric("Predicted median house value", f"${price * 100_000:,.0f}")
    else:
        st.info("Run training first (Tab 3).")

        