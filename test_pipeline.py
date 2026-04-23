# test_pipeline.py
# ─────────────────────────────────────────────────────────────────────────────
# Pre-flight test — run this BEFORE python main.py to catch any errors.
# Takes about 30 seconds. Checks every step without running the full pipeline.
#
# Run with:  python test_pipeline.py
# ─────────────────────────────────────────────────────────────────────────────

import os, sys, warnings
warnings.filterwarnings("ignore")

FRED_API_KEY = "62f807c6799752bcc5f31073596237d6"

PASS = "\033[92m PASS\033[0m"
FAIL = "\033[91m FAIL\033[0m"
WARN = "\033[93m WARN\033[0m"

errors   = []
warnings_list = []

def check(label, fn):
    try:
        result = fn()
        print(f"  {PASS}  {label}" + (f" — {result}" if result else ""))
        return True
    except Exception as e:
        print(f"  {FAIL}  {label}")
        print(f"         Error: {e}")
        errors.append((label, str(e)))
        return False

print("\n" + "="*60)
print("  PRE-FLIGHT TEST — Credit Risk Dissertation Pipeline")
print("="*60)

# ── 1. Imports ────────────────────────────────────────────────────────────────
print("\n[1] Checking imports...")

check("pandas",              lambda: __import__("pandas").__version__)
check("numpy",               lambda: __import__("numpy").__version__)
check("sklearn",             lambda: __import__("sklearn").__version__)
check("xgboost",             lambda: __import__("xgboost").__version__)
check("lightgbm",            lambda: __import__("lightgbm").__version__)
check("shap",                lambda: __import__("shap").__version__)
check("optuna",              lambda: __import__("optuna").__version__)
check("statsmodels",         lambda: __import__("statsmodels").__version__)
check("fredapi",             lambda: __import__("fredapi") and "OK")
check("imblearn (SMOTE)",    lambda: __import__("imblearn").__version__)
check("matplotlib",          lambda: __import__("matplotlib").__version__)
check("joblib",              lambda: __import__("joblib").__version__)
check("src.data_loader",     lambda: __import__("src.data_loader") and "OK")
check("src.preprocessing",   lambda: __import__("src.preprocessing") and "OK")
check("src.regime_detection",lambda: __import__("src.regime_detection") and "OK")
check("src.models",          lambda: __import__("src.models") and "OK")
check("src.evaluation",      lambda: __import__("src.evaluation") and "OK")
check("src.explainability",  lambda: __import__("src.explainability") and "OK")
check("src.stress_test",     lambda: __import__("src.stress_test") and "OK")
check("src.validation",      lambda: __import__("src.validation") and "OK")

# ── 2. File & folder checks ───────────────────────────────────────────────────
print("\n[2] Checking files and folders...")

check("data/raw/ exists",
      lambda: os.path.isdir("data/raw") or (_ for _ in ()).throw(FileNotFoundError("data/raw/ missing")))
check("LendingClub CSV present",
      lambda: (
          next((f for f in os.listdir("data/raw")
                if f.endswith(".csv") and "loan" in f.lower()), None)
          or (_ for _ in ()).throw(FileNotFoundError("No CSV found in data/raw/"))
      ))
check("data/processed/ exists",  lambda: os.makedirs("data/processed", exist_ok=True) or "OK")
check("data/regime/ exists",      lambda: os.makedirs("data/regime", exist_ok=True) or "OK")
check("results/ exists",          lambda: os.makedirs("results", exist_ok=True) or "OK")
check("models/ exists",           lambda: os.makedirs("models", exist_ok=True) or "OK")

# ── 3. FRED API ───────────────────────────────────────────────────────────────
print("\n[3] Checking FRED API key...")

def test_fred():
    from fredapi import Fred
    fred = Fred(api_key=FRED_API_KEY)
    s = fred.get_series("UNRATE", "2020-01-01", "2020-03-01")
    assert len(s) > 0, "Empty series returned"
    return f"UNRATE fetched OK ({len(s)} obs)"

check("FRED API key valid + UNRATE fetch", test_fred)

# ── 4. Load a small sample of the LendingClub data ───────────────────────────
print("\n[4] Checking LendingClub data...")

import pandas as pd
import numpy as np

def get_csv_path():
    for f in os.listdir("data/raw"):
        if f.endswith(".csv") and "loan" in f.lower():
            return os.path.join("data/raw", f)
    raise FileNotFoundError("No loan CSV in data/raw/")

def test_csv_load():
    path = get_csv_path()
    # Read just 5000 rows to check structure quickly
    df = pd.read_csv(path, nrows=5000, low_memory=False)
    return f"{df.shape[1]} columns, sample of {len(df):,} rows loaded"

def test_required_cols():
    path = get_csv_path()
    df = pd.read_csv(path, nrows=100, low_memory=False)
    required = ["loan_amnt", "loan_status", "fico_range_low",
                "fico_range_high", "dti", "annual_inc", "issue_d"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return f"All required columns present"

def test_loan_status():
    path = get_csv_path()
    df = pd.read_csv(path, nrows=5000, low_memory=False)
    statuses = df["loan_status"].value_counts()
    has_default = any("Charged" in str(s) or "Default" in str(s)
                      for s in statuses.index)
    has_paid    = any("Fully Paid" in str(s) for s in statuses.index)
    if not has_default or not has_paid:
        raise ValueError(f"Unexpected loan_status values: {list(statuses.index)[:5]}")
    return "Charged Off and Fully Paid statuses found"

def test_issue_d():
    path = get_csv_path()
    df = pd.read_csv(path, nrows=1000, low_memory=False)
    parsed = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    n_parsed = parsed.notna().sum()
    if n_parsed < 100:
        raise ValueError(f"Only {n_parsed} dates parsed — check format")
    return f"{n_parsed}/1000 dates parsed correctly"

check("CSV loads without error",         test_csv_load)
check("Required columns present",        test_required_cols)
check("loan_status values correct",      test_loan_status)
check("issue_d date format parseable",   test_issue_d)

# ── 5. Pre-processing smoke test ──────────────────────────────────────────────
print("\n[5] Checking pre-processing on small sample...")

def test_preprocessing():
    from src.data_loader   import load_raw
    from src.preprocessing import (engineer_features, drop_high_missing,
                                    impute, encode_categoricals,
                                    build_feature_matrix)
    path = get_csv_path()
    # Load only 10k rows for speed
    df = pd.read_csv(path, nrows=10000, low_memory=False)
    # Minimal pre-processing
    DEFAULT = {"Charged Off", "Default", "Late (31-120 days)",
               "Does not meet the credit policy. Status:Charged Off"}
    PAID    = {"Fully Paid",
               "Does not meet the credit policy. Status:Fully Paid"}
    df = df[df["loan_status"].isin(DEFAULT | PAID)].copy()
    df["default"] = df["loan_status"].isin(DEFAULT).astype(int)
    df = df.drop(columns=["loan_status"])
    df["issue_d"]  = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df["issue_ym"] = df["issue_d"].dt.to_period("M")

    df = engineer_features(df)
    df = drop_high_missing(df)
    df = impute(df)
    df = encode_categoricals(df)

    # Check fico column survived
    if "fico" not in df.columns:
        raise ValueError("'fico' column missing after engineering — check engineer_features()")

    X, y = build_feature_matrix(df)
    return f"X shape: {X.shape}, default rate: {y.mean():.1%}"

check("Pre-processing pipeline (10k sample)", test_preprocessing)

# ── 6. Heatmap column availability ────────────────────────────────────────────
print("\n[6] Checking heatmap prerequisites...")

def test_heatmap_cols():
    """Check that fico and issue_d will be available for the heatmap."""
    path = get_csv_path()
    df_raw = pd.read_csv(path, nrows=5000, low_memory=False)

    # Simulate what main.py does
    DEFAULT = {"Charged Off", "Default", "Late (31-120 days)",
               "Does not meet the credit policy. Status:Charged Off"}
    PAID    = {"Fully Paid",
               "Does not meet the credit policy. Status:Fully Paid"}
    df = df_raw[df_raw["loan_status"].isin(DEFAULT | PAID)].copy()
    df["default"] = df["loan_status"].isin(DEFAULT).astype(int)
    df["issue_d"]  = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df["issue_ym"] = df["issue_d"].dt.to_period("M")

    from src.preprocessing import engineer_features, drop_high_missing, impute, encode_categoricals
    df = engineer_features(df)
    df = drop_high_missing(df)
    df = impute(df)
    df = encode_categoricals(df)

    # Check what the heatmap needs
    has_fico    = "fico" in df.columns
    has_issue_d = "issue_d" in df.columns
    has_issue_ym= "issue_ym" in df.columns
    has_default = "default" in df.columns

    if not has_fico:
        raise ValueError("'fico' column MISSING after preprocessing — heatmap will fail. "
                         "Check engineer_features() creates 'fico' from fico_range_low/high.")
    if not (has_issue_d or has_issue_ym):
        raise ValueError("Neither 'issue_d' nor 'issue_ym' found after preprocessing — "
                         "heatmap will fail. Check build_feature_matrix() isn't dropping these.")
    if not has_default:
        raise ValueError("'default' column missing.")

    # Test pivot construction
    bins   = [580, 620, 640, 660, 680, 700, 720, 740, 760, 800, 851]
    labels = ["580-619","620-639","640-659","660-679","680-699",
              "700-719","720-739","740-759","760-799","800+"]
    df["fico_band"] = pd.cut(df["fico"], bins=bins, labels=labels, right=False)
    df["year"] = df["issue_d"].dt.year if has_issue_d else \
                 pd.to_numeric(df["issue_ym"].astype(str).str[:4], errors="coerce")

    pivot = (
        df.dropna(subset=["fico_band", "year", "default"])
        .groupby(["fico_band", "year"])["default"]
        .mean()
        .unstack("year")
        .sort_index()
    ) * 100

    pivot = pivot.loc[:, pivot.count() > 2]  # relaxed threshold for small sample
    valid = pivot.values[~np.isnan(pivot.values)]

    if valid.size == 0:
        raise ValueError("Pivot is all NaN — FICO values may be out of the 580-851 bin range. "
                         f"FICO range in data: {df['fico'].min():.0f}–{df['fico'].max():.0f}")

    return (f"Pivot OK: {pivot.shape[0]} FICO bands × {pivot.shape[1]} years | "
            f"FICO range: {df['fico'].min():.0f}–{df['fico'].max():.0f}")

check("Heatmap columns + pivot construction", test_heatmap_cols)

# ── 7. Validation module ──────────────────────────────────────────────────────
print("\n[7] Checking validation module functions...")

def test_validation_import():
    from src.validation import (
        plot_calibration_curve,
        plot_default_rate_heatmap,
        simple_temporal_auc,
    )
    return "All three functions importable"

check("src.validation functions", test_validation_import)

# ── 8. Existing models check ──────────────────────────────────────────────────
print("\n[8] Checking for existing trained models...")

def test_models_exist():
    models = ["lgb_C.pkl", "xgb_C.pkl", "lr_C.pkl", "rf_C.pkl", "mlp_C.pkl"]
    found  = [m for m in models if os.path.exists(f"models/{m}")]
    missing= [m for m in models if m not in found]
    if missing:
        print(f"         (Not yet trained: {missing} — will be created by main.py)")
    return f"{len(found)}/{len(models)} models already trained"

check("Trained models in models/", test_models_exist)

# ── 9. Disk space ─────────────────────────────────────────────────────────────
print("\n[9] Checking disk space...")

def test_disk():
    import shutil
    total, used, free = shutil.disk_usage(".")
    free_gb = free / 1e9
    if free_gb < 2.0:
        raise ValueError(f"Only {free_gb:.1f}GB free — need at least 2GB for models and data")
    return f"{free_gb:.1f} GB free"

check("Disk space (need 2GB+)", test_disk)

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "="*60)
if errors:
    print(f"  RESULT: {len(errors)} issue(s) found — fix before running main.py\n")
    for label, err in errors:
        print(f"  ✗  {label}")
        print(f"     {err}\n")
    print("  Fix all issues above, then run:  python main.py")
else:
    print("  RESULT: All checks passed — safe to run:  python main.py")
print("="*60 + "\n")
