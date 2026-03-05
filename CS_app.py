# -*- coding: utf-8 -*-
"""
Created on Thu Mar  5 09:03:04 2026

@author: User
"""

# app.py
import os
import io
import json
import time
import zipfile
import warnings
from dataclasses import dataclass
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

import streamlit as st
import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Optional SHAP
try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = "Times New Roman"

# =========================
# Binder concrete config
# =========================
FEATURE_NAMES = [
    "Material category",
    "w/c", "s/c", "ca/c", "b/c", "su/c",
    "density_b", "curing"
]
TARGET_NAME = "CS"
CATEGORICAL_FEATURES = ["Material category"]

MODEL_DIRNAME = "models_CS"
MODEL_JSON = "CS_XGB_booster.json"
SCALER_PKL = "CS_XGB_scaler.pkl"
LE_PKL = "CS_label_encoder.pkl"
METRICS_PKL = "CS_XGB_metrics.pkl"
BEST_PARAMS_JSON = "CS_XGB_best_params.json"
META_JSON = "CS_meta.json"
PLOT_PNG = "CS_XGB_plot.png"

# =========================
# CFv constants
# =========================
CF_c  = 0.815
CF_s  = 0.008
CF_ca = 0.005
CF_su = 2.472
CF_w  = 0.0

uc  = 1440
us  = 1600
uca = 1500
uw  = 1000

CF_COL_TRAIN = "CF"  # training file should include CF to learn CF mapping


# =========================
# Utilities
# =========================
def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def report_metrics(y_tr, pred_tr, y_te, pred_te) -> Dict[str, float]:
    tr_rmse = rmse(y_tr, pred_tr)
    te_rmse = rmse(y_te, pred_te)
    tr_r2 = float(r2_score(y_tr, pred_tr))
    te_r2 = float(r2_score(y_te, pred_te))

    y_all_true = np.concatenate([y_tr, y_te])
    y_all_pred = np.concatenate([pred_tr, pred_te])
    tot_rmse = rmse(y_all_true, y_all_pred)
    tot_r2 = float(r2_score(y_all_true, y_all_pred))

    return {
        "Train_RMSE": tr_rmse, "Train_R2": tr_r2,
        "Test_RMSE": te_rmse,  "Test_R2": te_r2,
        "Total_RMSE": tot_rmse, "Total_R2": tot_r2
    }

def sample_params(rng: np.random.RandomState, seed: int) -> Dict[str, Any]:
    return {
        "objective": "reg:squarederror",
        "eta": float(rng.uniform(0.001, 0.5)),
        "max_depth": int(rng.randint(3, 23)),
        "subsample": float(rng.uniform(0.5, 1.0)),
        "colsample_bytree": float(rng.uniform(0.5, 1.0)),
        "min_child_weight": int(rng.randint(1, 11)),
        "gamma": float(rng.uniform(0.0, 1.0)),
        "alpha": float(rng.uniform(0.0, 1.0)),
        "lambda": float(rng.uniform(0.0, 1.0)),
        "seed": int(seed),
    }

def ensure_required_columns(df: pd.DataFrame, cols: List[str]) -> Tuple[bool, List[str]]:
    missing = [c for c in cols if c not in df.columns]
    return (len(missing) == 0, missing)

def make_actual_vs_pred_plot(y_train, y_train_pred, y_test, y_test_pred):
    fig = plt.figure(figsize=(5.2, 4.2), dpi=220)
    plt.scatter(y_train, y_train_pred, color="darkblue", s=18, label="Training Set")
    plt.scatter(y_test,  y_test_pred,  color="red",      s=18, label="Testing Set")
    plt.grid(True, linestyle="--", linewidth=0.5)

    lo = 0
    hi = max(120, np.nanmax([y_train.max(), y_test.max(), y_train_pred.max(), y_test_pred.max()]))
    plt.xlim((lo, hi)); plt.ylim((lo, hi))
    plt.plot([lo, hi], [lo, hi], color="k", linewidth=2)

    plt.xlabel("Measured CS [MPa]", fontsize=10)
    plt.ylabel("Predicted CS [MPa]", fontsize=10)
    plt.legend(prop={"family": "Times New Roman", "size": 9}, loc="upper left")
    plt.tight_layout()
    return fig

def pack_dir_to_zip(dir_path: str, zip_name: str) -> str:
    zip_path = os.path.join(dir_path, zip_name)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(dir_path):
            for fn in files:
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, dir_path)
                z.write(full, rel)
    return zip_path


# =========================
# CF mapping + CFv computation
# =========================
def build_cf_map_from_training_df(df: pd.DataFrame) -> Dict[str, float]:
    """
    Build Material category -> CF mapping.
    Requires a 'CF' column and 'Material category' column.
    Validates that each category has a single unique CF value.
    """
    if CF_COL_TRAIN not in df.columns:
        raise ValueError(f"Training dataset must include column '{CF_COL_TRAIN}' to build CF mapping per Material category.")

    raw_material = df["Material category"].astype(str)
    raw_cf = df[CF_COL_TRAIN].astype(float)

    nunique_per_cat = raw_cf.groupby(raw_material).nunique()
    bad = nunique_per_cat[nunique_per_cat > 1]
    if len(bad) > 0:
        msg = "CF is not fixed for these Material categories:\n" + "\n".join(
            [f"  {k}: {int(v)} unique CF values" for k, v in bad.items()]
        )
        raise ValueError(msg)

    cf_map = raw_cf.groupby(raw_material).first().to_dict()
    return {str(k): float(v) for k, v in cf_map.items()}

def compute_cfv_from_df_with_map(df: pd.DataFrame, cf_map: Dict[str, float]) -> pd.Series:
    """
    CFv = (CF_c + wc*CF_w + sc*CF_s + cac*CF_ca + suc*CF_su + bc*CF(mat)) /
          (1/uc + wc/uw + sc/us + cac/uca + bc/(density_b*0.46))

    CF(mat) is obtained from cf_map using Material category (raw string).
    """
    wc = df["w/c"].astype(float)
    sc = df["s/c"].astype(float)
    cac = df["ca/c"].astype(float)
    suc = df["su/c"].astype(float)
    bc = df["b/c"].astype(float)
    densb = df["density_b"].astype(float)

    mat = df["Material category"].astype(str)
    missing = sorted(set(mat.unique()) - set(cf_map.keys()))
    if missing:
        raise ValueError(f"CF mapping missing for Material category: {missing}")

    CFm = mat.map(cf_map).astype(float)

    numerator = (CF_c + wc * CF_w + sc * CF_s + cac * CF_ca + suc * CF_su + bc * CFm)
    denominator = (1.0/uc + wc/uw + sc/us + cac/uca + bc/(densb * 0.46))
    denominator = denominator.replace([0, np.inf, -np.inf], np.nan)

    return numerator / denominator


# =========================
# Model I/O
# =========================
@dataclass
class LoadedModel:
    booster: xgb.Booster
    scaler: Optional[StandardScaler]
    label_encoder: LabelEncoder
    feature_names: List[str]
    use_scaler: bool
    model_dir: str
    cf_map: Dict[str, float]

def save_artifacts(
    output_dir: str,
    booster: xgb.Booster,
    scaler: Optional[StandardScaler],
    label_encoder: LabelEncoder,
    metrics: Dict[str, float],
    best_params: Dict[str, Any],
    best_rounds: int,
    feature_names: List[str],
    use_scaler: bool,
    plot_png_bytes: bytes,
    cf_map: Dict[str, float]
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    models_dir = os.path.join(output_dir, MODEL_DIRNAME)
    os.makedirs(models_dir, exist_ok=True)

    booster_path = os.path.join(models_dir, MODEL_JSON)
    booster.save_model(booster_path)

    with open(os.path.join(models_dir, BEST_PARAMS_JSON), "w", encoding="utf-8") as f:
        json.dump({"best_params": best_params, "best_num_boost_round": int(best_rounds)}, f, indent=2)

    joblib.dump(metrics, os.path.join(models_dir, METRICS_PKL))
    joblib.dump(label_encoder, os.path.join(models_dir, LE_PKL))

    if use_scaler and scaler is not None:
        joblib.dump(scaler, os.path.join(models_dir, SCALER_PKL))

    meta = {
        "feature_names": feature_names,
        "target_name": TARGET_NAME,
        "categorical_features": CATEGORICAL_FEATURES,
        "use_scaler": bool(use_scaler),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cf_map": cf_map,
        "cfv_constants": {
            "CF_c": CF_c, "CF_s": CF_s, "CF_ca": CF_ca, "CF_su": CF_su, "CF_w": CF_w,
            "uc": uc, "us": us, "uca": uca, "uw": uw
        }
    }
    with open(os.path.join(models_dir, META_JSON), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    with open(os.path.join(output_dir, PLOT_PNG), "wb") as f:
        f.write(plot_png_bytes)

def load_model_from_folder(folder: str) -> LoadedModel:
    models_dir = os.path.join(folder, MODEL_DIRNAME)

    meta_path = os.path.join(models_dir, META_JSON)
    booster_path = os.path.join(models_dir, MODEL_JSON)
    le_path = os.path.join(models_dir, LE_PKL)

    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing {META_JSON} in {models_dir}")
    if not os.path.exists(booster_path):
        raise FileNotFoundError(f"Missing {MODEL_JSON} in {models_dir}")
    if not os.path.exists(le_path):
        raise FileNotFoundError(f"Missing {LE_PKL} in {models_dir}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    booster = xgb.Booster()
    booster.load_model(booster_path)

    label_encoder = joblib.load(le_path)
    use_scaler = bool(meta.get("use_scaler", True))

    scaler = None
    scaler_path = os.path.join(models_dir, SCALER_PKL)
    if use_scaler and os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)

    feature_names = meta.get("feature_names", FEATURE_NAMES)

    cf_map = meta.get("cf_map", {})
    if not cf_map:
        raise ValueError("No 'cf_map' found in meta. Retrain with CF column to build Material category -> CF mapping.")
    # ensure float
    cf_map = {str(k): float(v) for k, v in cf_map.items()}

    return LoadedModel(
        booster=booster,
        scaler=scaler,
        label_encoder=label_encoder,
        feature_names=feature_names,
        use_scaler=use_scaler,
        model_dir=models_dir,
        cf_map=cf_map
    )

def preprocess_for_prediction(df: pd.DataFrame, lm: LoadedModel) -> np.ndarray:
    ok, missing = ensure_required_columns(df, lm.feature_names)
    if not ok:
        raise ValueError(f"Missing columns for prediction: {missing}")

    df2 = df.copy()

    # LabelEncoder for categorical column
    for col in CATEGORICAL_FEATURES:
        unseen = set(df2[col].astype(str).unique()) - set(map(str, lm.label_encoder.classes_))
        if unseen:
            raise ValueError(
                f"Unseen categories in '{col}': {sorted(list(unseen))}. "
                f"Known: {list(map(str, lm.label_encoder.classes_))}"
            )
        df2[col] = lm.label_encoder.transform(df2[col])

    X = df2[lm.feature_names].values.astype(float)
    if lm.use_scaler and lm.scaler is not None:
        X = lm.scaler.transform(X)
    return X


# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="Binder CS + CFv Dashboard", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
      .metric-card { background: #fafafa; border: 1px solid #eee; padding: 12px; border-radius: 12px; }
      .small-note { color: #666; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🧱 Bio-based SCM Concrete — Compressive strength ($CS$) & Carbon footprint ($CF_{v}$) prediction")

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to", ["Train model", "Predict CS & CFv", "SHAP explainability"], index=0)

    st.divider()
    st.header("Model to use")
    model_source = st.selectbox("Model source", ["Use last trained in this session", "Load from folder"], index=0)

    loaded_model_folder = ""
    if model_source == "Load from folder":
        loaded_model_folder = st.text_input("Path to saved run folder", value="")
        st.caption("Example: output_CS_run_20260305_153012")

    st.divider()
    st.caption("Run command (Windows): `py -m streamlit run app.py`")

if "last_trained_model_folder" not in st.session_state:
    st.session_state.last_trained_model_folder = None

def get_active_model() -> Optional[LoadedModel]:
    if model_source == "Use last trained in this session":
        if st.session_state.last_trained_model_folder:
            try:
                return load_model_from_folder(st.session_state.last_trained_model_folder)
            except Exception as e:
                st.warning(f"Could not load last trained model: {e}")
                return None
        return None

    if loaded_model_folder and os.path.isdir(loaded_model_folder):
        try:
            return load_model_from_folder(loaded_model_folder)
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            return None

    return None


# =========================
# Page 1: Train model
# =========================
if page == "Train model":
    left, right = st.columns([1.25, 1], gap="large")

    with left:
        st.subheader("1) Upload dataset")
        uploaded = st.file_uploader("Excel (.xlsx)", type=["xlsx", "xls"])

        if uploaded is not None:
            try:
                df_preview = pd.read_excel(uploaded)
                st.dataframe(df_preview.head(25), use_container_width=True)
                st.caption(f"Rows: {len(df_preview)} | Columns: {len(df_preview.columns)}")
            except Exception as e:
                st.error(f"Could not read Excel: {e}")

            st.info(
                "Training file requirements:\n"
                "- Must include CS target column: 'CS'\n"
                "- Must include feature columns: "
                + ", ".join(FEATURE_NAMES) + "\n"
                "- Must include CF column: 'CF' (fixed per Material category) to build mapping."
            )

    with right:
        st.subheader("2) Training settings")
        test_size = st.slider("Test size", 0.10, 0.40, 0.25, 0.05)
        use_scaler = st.checkbox("Use StandardScaler (optional)", value=True)

        n_iter = st.number_input("Random search iterations (n_iter)", min_value=5, max_value=2000, value=300, step=5)
        nfold = st.number_input("CV folds (nfold)", min_value=2, max_value=10, value=5, step=1)

        num_boost_round = st.number_input("Max boost rounds (cap)", min_value=50, max_value=10000, value=2000, step=50)
        early_stop = st.number_input("Early stopping rounds", min_value=10, max_value=500, value=100, step=10)

        seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)

        run_btn = st.button("🚀 Train model", type="primary", use_container_width=True)

    st.divider()

    if run_btn:
        if uploaded is None:
            st.error("Please upload an Excel file first.")
            st.stop()

        run_id = time.strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.abspath(f"output_CS_run_{run_id}")
        os.makedirs(output_dir, exist_ok=True)

        status = st.empty()
        progress = st.progress(0)
        log_box = st.empty()
        logs = []

        def log(msg: str):
            logs.append(msg)
            log_box.code("".join(logs), language="text")

        try:
            status.info("Loading data...")
            data = pd.read_excel(uploaded)

            # Validate core columns
            required_cols = FEATURE_NAMES + [TARGET_NAME, CF_COL_TRAIN]
            ok, missing = ensure_required_columns(data, required_cols)
            if not ok:
                st.error(f"Missing required columns: {missing}")
                st.stop()

            # Build CF mapping BEFORE encoding categories
            status.info("Building CF mapping (Material category -> CF)...")
            cf_map = build_cf_map_from_training_df(data)

            # Encode categorical for training
            status.info("Encoding categorical features...")
            label_encoder = LabelEncoder()
            for col in CATEGORICAL_FEATURES:
                data[col] = label_encoder.fit_transform(data[col].astype(str))

            X = data[FEATURE_NAMES].values
            y = data[TARGET_NAME].values

            status.info("Splitting train/test...")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=float(test_size), random_state=int(seed), shuffle=True
            )

            scaler = None
            if use_scaler:
                status.info("Scaling features...")
                scaler = StandardScaler()
                X_train_s = scaler.fit_transform(X_train)
                X_test_s = scaler.transform(X_test)
            else:
                X_train_s, X_test_s = X_train, X_test

            dtrain = xgb.DMatrix(X_train_s, label=y_train)
            dtest  = xgb.DMatrix(X_test_s,  label=y_test)

            status.info("Running CV random search...")
            rng = np.random.RandomState(int(seed))
            best_score = np.inf
            best_params = None
            best_rounds = None

            log("Starting CV search...\n")
            for i in range(1, int(n_iter) + 1):
                params = sample_params(rng, seed=int(seed))
                cv_res = xgb.cv(
                    params=params,
                    dtrain=dtrain,
                    num_boost_round=int(num_boost_round),
                    nfold=int(nfold),
                    metrics=("rmse",),
                    early_stopping_rounds=int(early_stop),
                    seed=int(seed),
                    verbose_eval=False
                )

                rounds_run = len(cv_res)
                score = float(cv_res["test-rmse-mean"].iloc[-1])

                if score < best_score:
                    best_score = score
                    best_params = params
                    best_rounds = rounds_run
                    log(f"[{i:03d}/{int(n_iter)}] ✓ New best RMSE={score:.4f} | rounds={rounds_run}\n")
                else:
                    log(f"[{i:03d}/{int(n_iter)}]   RMSE={score:.4f} | best={best_score:.4f}\n")

                progress.progress(int(i / int(n_iter) * 75))

            status.info("Training final model...")
            booster = xgb.train(params=best_params, dtrain=dtrain, num_boost_round=int(best_rounds))

            y_train_pred = booster.predict(dtrain)
            y_test_pred  = booster.predict(dtest)
            metrics = report_metrics(y_train, y_train_pred, y_test, y_test_pred)

            fig = make_actual_vs_pred_plot(y_train, y_train_pred, y_test, y_test_pred)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=300)
            plt.close(fig)
            plot_bytes = buf.getvalue()

            status.info("Saving artifacts...")
            save_artifacts(
                output_dir=output_dir,
                booster=booster,
                scaler=scaler,
                label_encoder=label_encoder,
                metrics=metrics,
                best_params=best_params,
                best_rounds=int(best_rounds),
                feature_names=FEATURE_NAMES,
                use_scaler=bool(use_scaler),
                plot_png_bytes=plot_bytes,
                cf_map=cf_map
            )

            zip_path = pack_dir_to_zip(output_dir, "CS_XGB_artifacts.zip")
            st.session_state.last_trained_model_folder = output_dir

            progress.progress(100)
            status.success("Training finished ✅")

            st.subheader("Results")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Best CV RMSE", f"{best_score:.4f}")
                st.metric("Best rounds", f"{best_rounds}")
                st.markdown("</div>", unsafe_allow_html=True)
            with c2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Test RMSE", f"{metrics['Test_RMSE']:.4f}")
                st.metric("Test R²", f"{metrics['Test_R2']:.4f}")
                st.markdown("</div>", unsafe_allow_html=True)
            with c3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Total RMSE", f"{metrics['Total_RMSE']:.4f}")
                st.metric("Total R²", f"{metrics['Total_R2']:.4f}")
                st.markdown("</div>", unsafe_allow_html=True)

            st.image(plot_bytes, caption="Actual vs Predicted (Train/Test)", use_container_width=True)

            st.subheader("Downloads")
            with open(zip_path, "rb") as f:
                st.download_button(
                    "⬇️ Download all artifacts (ZIP)",
                    data=f,
                    file_name=os.path.basename(zip_path),
                    mime="application/zip",
                    use_container_width=True
                )

            st.subheader("CF mapping preview")
            cf_map_df = pd.DataFrame(
                {"Material category": list(cf_map.keys()), "CF": list(cf_map.values())}
            ).sort_values("Material category")
            st.dataframe(cf_map_df, use_container_width=True)

            st.caption(f"Saved run folder: {output_dir}")

        except Exception as e:
            status.error("Training failed ❌")
            st.exception(e)
            progress.progress(0)


# =========================
# Page 2: Predict CS & CFv
# =========================
elif page == "Predict CS & CFv":
    lm = get_active_model()

    # --- Page-specific styling (bigger variable labels + nicer metrics) ---
    st.markdown("""
    <style>
    /* --- Make input labels larger (robust across Streamlit versions) --- */
    div[data-testid="stNumberInput"] label,
    div[data-testid="stSelectbox"] label,
    div[data-testid="stNumberInput"] p,
    div[data-testid="stSelectbox"] p {
    font-size: 20px !important;
    font-weight: 600 !important;
    line-height: 1.5 !important;
    }

    /* Captions */
    div[data-testid="stCaptionContainer"] ,
    .stMarkdown {
    font-size: 16px !important;
    }

    /* --- METRIC LABEL: target container AND the inner text elements --- */
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"]* {
    font-size: 30px !important;
    font-weight: 700 !important;
    line-height: 1.1 !important;
    }

    /* --- METRIC VALUE: target container AND inner text --- */
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] * {
    font-size: 30px !important;
    font-weight: 800 !important;
    line-height: 1.1 !important;
    }

    /* Slightly tighter columns */
    div[data-testid="column"] {
    padding-left: 6px !important;
    padding-right: 6px !important;
    }
    </style>
    """, unsafe_allow_html=True)

    st.subheader("Model status")
    if lm is None:
        st.warning("No model loaded. Train a model first, or load a saved run folder in the sidebar.")
        st.stop()
    st.success(f"Model loaded from: {os.path.dirname(lm.model_dir)}")

    tabs = st.tabs(["Single prediction", "Excel batch prediction"])

    # ---- Single ----
    with tabs[0]:
        st.subheader("3) Single mix design → Predict CS + CFv")

        known_classes = list(map(str, lm.label_encoder.classes_))

        # Compact professional 2-row grid
        r1c1, r1c2, r1c3 = st.columns(3, gap="small")
        with r1c1:
            mat = st.selectbox("Material category", options=known_classes, index=0)
        with r1c2:
            wc = st.number_input("w/c", value=0.40, step=0.01, format="%.4f")
        with r1c3:
            sc = st.number_input("s/c", value=1.50, step=0.01, format="%.4f")

        r2c1, r2c2, r2c3 = st.columns(3, gap="small")
        with r2c1:
            cac = st.number_input("ca/c", value=2.50, step=0.01, format="%.4f")
        with r2c2:
            bc = st.number_input("b/c", value=0.00, step=0.01, format="%.4f")
        with r2c3:
            suc = st.number_input("su/c", value=0.00, step=0.01, format="%.4f")

        r3c1, r3c2 = st.columns(2, gap="small")
        with r3c1:
            densb = st.number_input("density_b [kg/m³]", value=1400.0, step=10.0, format="%.4f")
        with r3c2:
            curing = st.number_input("curing [day]", value=28.0, step=1.0, format="%.4f")

        st.divider()

        pred_btn = st.button("Predict CS & CFv", type="primary", use_container_width=True)

        if pred_btn:
            try:
                row = {
                    "Material category": str(mat),
                    "w/c": wc, "s/c": sc, "ca/c": cac, "b/c": bc, "su/c": suc,
                    "density_b": densb, "curing": curing
                }
                df_in = pd.DataFrame([row])

                # CS prediction
                Xp = preprocess_for_prediction(df_in[lm.feature_names], lm)
                y_pred = float(lm.booster.predict(xgb.DMatrix(Xp))[0])

                # CFv from mapping
                cfv = float(compute_cfv_from_df_with_map(df_in, lm.cf_map).iloc[0])
                used_cf = float(lm.cf_map[str(mat)])

                m1, m2, m3 = st.columns(3, gap="small")
                with m1:
                    st.metric("Predicted $CS$ [MPa]", f"{y_pred:.3f}")
                with m2:
                    st.metric("Predicted $CF_{v}$ [kg CO₂/m³]", f"{cfv:.3f}")
                with m3:
                    st.metric("CF used [kg CO₂/kg]", f"{used_cf:.3f}")

                st.caption("CFv uses CF determined by Material category (fixed mapping learned during training).")

            except Exception as e:
                st.error(str(e))

    # ---- Batch ----
    with tabs[1]:
        st.subheader("Upload Excel → Predict CS + CFv for all rows")
        st.caption(
            "Required columns: " + ", ".join(lm.feature_names) + "\n\n"
            "CF column is NOT required (CF is derived from Material category)."
        )

        batch_file = st.file_uploader(
            "Excel file (.xlsx) for batch prediction",
            type=["xlsx", "xls"],
            key="batch_xlsx"
        )

        if batch_file is not None:
            try:
                dfb = pd.read_excel(batch_file)
                st.dataframe(dfb.head(15), use_container_width=True)

                ok, missing = ensure_required_columns(dfb, lm.feature_names)
                if not ok:
                    st.error(f"Missing required columns for prediction: {missing}")
                    st.stop()

                if st.button("Run batch prediction", type="primary", use_container_width=True):
                    # CS
                    Xp = preprocess_for_prediction(dfb[lm.feature_names], lm)
                    preds_cs = lm.booster.predict(xgb.DMatrix(Xp))

                    out = dfb.copy()
                    out["CS_pred"] = preds_cs

                    # CFv
                    out["CFv_pred"] = compute_cfv_from_df_with_map(out, lm.cf_map)

                    st.success("Batch prediction completed ✅")
                    st.dataframe(out.head(25), use_container_width=True)

                    # Download as Excel
                    out_buf = io.BytesIO()
                    with pd.ExcelWriter(out_buf, engine="openpyxl") as writer:
                        out.to_excel(writer, index=False, sheet_name="predictions")
                    out_bytes = out_buf.getvalue()

                    st.download_button(
                        "⬇️ Download predictions (Excel)",
                        data=out_bytes,
                        file_name="CS_CFV_predictions.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True
                    )

            except Exception as e:
                st.error(f"Could not process batch file: {e}")
                st.exception(e)


# =========================
# Page 3: SHAP explainability
# =========================
else:
    lm = get_active_model()

    st.subheader("4) SHAP Explainability")
    if not HAS_SHAP:
        st.warning(
            "SHAP is not installed.\n\n"
            "Install it with:\n"
            "`py -m pip install shap`\n\n"
            "Then restart Streamlit."
        )
        st.stop()

    if lm is None:
        st.warning("No model loaded. Train a model first or load a saved run folder.")
        st.stop()

    st.success(f"Model loaded from: {os.path.dirname(lm.model_dir)}")
    st.caption("SHAP explains the CS model only (CFv is formula-based).")

    st.divider()

    st.markdown("### Provide data for SHAP")
    shap_file = st.file_uploader(
        "Upload Excel (.xlsx) containing the feature columns",
        type=["xlsx", "xls"],
        key="shap_xlsx"
    )

    if shap_file is None:
        st.info("Upload an Excel file to compute SHAP (recommended).")
        st.stop()

    try:
        dfx = pd.read_excel(shap_file)
        ok, missing = ensure_required_columns(dfx, lm.feature_names)
        if not ok:
            st.error(f"Missing required columns: {missing}")
            st.stop()

        df_shap_raw = dfx[lm.feature_names].copy()
        st.dataframe(df_shap_raw.head(20), use_container_width=True)

        st.divider()
        max_rows = st.slider("Max rows to explain (speed control)", 20, 2000, min(300, len(df_shap_raw)))
        df_shap_raw = df_shap_raw.iloc[:max_rows].copy()

        if st.button("Compute SHAP", type="primary", use_container_width=True):

            # 1) Preprocess to numeric + scaling (same as model)
            Xp = preprocess_for_prediction(df_shap_raw, lm)

            # 2) Convert to DataFrame so SHAP uses real variable names
            Xp_df = pd.DataFrame(Xp, columns=lm.feature_names)

            explainer = shap.TreeExplainer(lm.booster)
            shap_values = explainer.shap_values(Xp_df)  # <-- pass DF (not np array)

            st.success("SHAP computed ✅")

            st.markdown("### Global importance (summary)")
            fig1 = plt.figure(figsize=(8, 5), dpi=300)
            shap.summary_plot(shap_values, Xp_df, feature_names=lm.feature_names, show=False)
            st.pyplot(fig1, clear_figure=True)

            st.markdown("### Mean |SHAP| (bar)")
            fig2 = plt.figure(figsize=(8, 4.5), dpi=300)
            shap.summary_plot(shap_values, Xp_df, feature_names=lm.feature_names, plot_type="bar", show=False)
            st.pyplot(fig2, clear_figure=True)

            st.markdown("### Local explanation (one row)")
            idx = st.slider("Row index", 0, len(Xp_df) - 1, 0)
            x_row = Xp_df.iloc[idx:idx+1]  # keep DF row with column names

            try:
                # Newer SHAP API
                sv = explainer(x_row)
                fig3 = plt.figure(figsize=(8, 4), dpi=300)
                shap.plots.waterfall(sv[0], show=False)
                st.pyplot(fig3, clear_figure=True)
            except Exception:
                # Fallback for older SHAP versions
                st.info("Waterfall not available in this SHAP version; showing force plot.")
                sv_row = explainer.shap_values(x_row)
                fp = shap.force_plot(
                    explainer.expected_value,
                    sv_row[0] if isinstance(sv_row, list) else sv_row[0],
                    x_row.iloc[0, :],
                    feature_names=lm.feature_names
                )
                shap_html = f"<head>{shap.getjs()}</head><body>{fp.html()}</body>"
                st.components.v1.html(shap_html, height=260, scrolling=True)

    except Exception as e:
        st.error(f"Failed to compute SHAP: {e}")
        st.exception(e)