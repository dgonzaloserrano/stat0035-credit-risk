# src/preprocessing.py
# ─────────────────────────────────────────────────────────────────────────────
# Full pre-processing pipeline:
#   1. Feature engineering  (FICO midpoint, LTI ratio, emp_length parse, etc.)
#   2. Drop high-missing columns
#   3. Median / mode imputation
#   4. Rare-category collapsing + one-hot encoding
#   5. Train / validation / test split  (stratified)
#   6. SMOTE oversampling on training set only
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. Feature engineering
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features and parse raw columns into usable numerics.
    All transformations are reversible and use only origination-time information.
    """
    df = df.copy()

    # FICO midpoint — reduces two correlated columns to one
    if "fico_range_low" in df.columns and "fico_range_high" in df.columns:
        df["fico"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
        df = df.drop(columns=["fico_range_low", "fico_range_high"])

    # Employment length: '10+ years' → 10, '< 1 year' → 0, NaN → -1 (sentinel)
    def parse_emp(x):
        if pd.isna(x):
            return -1
        s = str(x)
        if "10+" in s:
            return 10
        if "< 1" in s:
            return 0
        digits = "".join(filter(str.isdigit, s))
        return int(digits) if digits else -1

    if "emp_length" in df.columns:
        df["emp_length"] = df["emp_length"].apply(parse_emp)

    # Term: '36 months' → 36
    if "term" in df.columns:
        df["term"] = (
            df["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
        )

    # Loan-to-income ratio (caps annual_inc at 1 to avoid division by zero)
    if "loan_amnt" in df.columns and "annual_inc" in df.columns:
        df["lti"] = df["loan_amnt"] / df["annual_inc"].clip(lower=1)

    # Revolving utilisation: strip '%' and coerce to float
    if "revol_util" in df.columns:
        df["revol_util"] = pd.to_numeric(
            df["revol_util"].astype(str).str.replace("%", "", regex=False),
            errors="coerce",
        )

    return df


# ---------------------------------------------------------------------------
# 2. Drop columns with too many missing values
# ---------------------------------------------------------------------------
def drop_high_missing(df: pd.DataFrame, threshold: float = 0.40) -> pd.DataFrame:
    miss = df.isnull().mean()
    drop_cols = miss[miss > threshold].index.tolist()
    # Never drop the target or date columns accidentally
    protected = {"default", "issue_d", "issue_ym"}
    drop_cols = [c for c in drop_cols if c not in protected]
    if drop_cols:
        print(f"Dropping {len(drop_cols)} columns with >{threshold:.0%} missing:")
        print(f"  {drop_cols}")
    return df.drop(columns=drop_cols)


# ---------------------------------------------------------------------------
# 3. Imputation
# ---------------------------------------------------------------------------
def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Median imputation for numerics, mode imputation for categoricals."""
    df = df.copy()
    for col in df.select_dtypes(include="number").columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])
    return df


# ---------------------------------------------------------------------------
# 4. Categorical encoding
# ---------------------------------------------------------------------------
def encode_categoricals(
    df: pd.DataFrame,
    rare_threshold: float = 0.01,
) -> pd.DataFrame:
    """
    Collapse rare categories (frequency < rare_threshold) into '_OTHER_',
    then one-hot encode all object columns.
    drop_first=True to avoid multicollinearity.
    """
    df = df.copy()
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    # Remove date/period columns if they somehow ended up as object
    cat_cols = [c for c in cat_cols if c not in ("issue_d", "issue_ym")]

    for col in cat_cols:
        freq = df[col].value_counts(normalize=True)
        rare = freq[freq < rare_threshold].index
        if len(rare):
            df[col] = df[col].replace(dict.fromkeys(rare, "_OTHER_"))

    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    return df


# ---------------------------------------------------------------------------
# 5. Build feature matrix
# ---------------------------------------------------------------------------
def build_feature_matrix(df: pd.DataFrame):
    """
    Split DataFrame into feature matrix X and target y.
    Drops non-feature columns (dates, target).
    Returns X (all numeric) and y (Series).
    """
    drop = ["issue_d", "issue_ym", "default"]
    drop = [c for c in drop if c in df.columns]

    X = df.drop(columns=drop)
    y = df["default"]

    # Coerce everything to numeric — any remaining non-numeric → 0
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Convert Period columns if any survived
    for col in X.columns:
        if hasattr(X[col], "dt"):
            X[col] = X[col].astype(str)
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

    print(f"Feature matrix: {X.shape[0]:,} rows × {X.shape[1]} features")
    print(f"Target balance: {y.value_counts().to_dict()}")
    return X, y


# ---------------------------------------------------------------------------
# 6. Train / validation / test split
# ---------------------------------------------------------------------------
def split_data(
    X,
    y,
    test_size: float = 0.20,
    val_size: float = 0.10,
    random_state: int = 42,
):
    """
    Stratified split into train / validation / test sets.
    Default: 70% train, 10% val, 20% test.
    """
    # First cut off test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    # Split remainder into train + val
    val_frac = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_frac,
        random_state=random_state,
        stratify=y_temp,
    )

    print(f"Split sizes  — Train: {X_train.shape[0]:,}  "
          f"Val: {X_val.shape[0]:,}  Test: {X_test.shape[0]:,}")
    print(f"Default rates — Train: {y_train.mean():.2%}  "
          f"Val: {y_val.mean():.2%}  Test: {y_test.mean():.2%}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------------------------------
# 7. SMOTE oversampling (training set ONLY)
# ---------------------------------------------------------------------------
def apply_smote(X_train, y_train, random_state: int = 42):
    """
    Apply SMOTE to training set to address class imbalance.
    NEVER apply to validation or test sets — that would constitute data leakage.
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        raise ImportError("Install imbalanced-learn: pip install imbalanced-learn")

    print(f"Before SMOTE: {dict(pd.Series(y_train).value_counts())}")
    smote = SMOTE(random_state=random_state, k_neighbors=5)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE:  {dict(pd.Series(y_res).value_counts())}")
    return X_res, y_res


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Smoke test on a tiny synthetic DataFrame
    rng = np.random.default_rng(0)
    n = 1000
    dummy = pd.DataFrame({
        "loan_amnt":       rng.integers(1000, 40000, n).astype(float),
        "annual_inc":      rng.integers(20000, 200000, n).astype(float),
        "fico_range_low":  rng.integers(600, 750, n).astype(float),
        "fico_range_high": rng.integers(750, 850, n).astype(float),
        "dti":             rng.uniform(0, 40, n),
        "term":            rng.choice(["36 months", "60 months"], n),
        "emp_length":      rng.choice(["1 year", "5 years", "10+ years", "< 1 year"], n),
        "home_ownership":  rng.choice(["RENT", "OWN", "MORTGAGE"], n),
        "purpose":         rng.choice(["debt_consolidation", "credit_card", "other"], n),
        "default":         rng.integers(0, 2, n),
    })
    dummy = engineer_features(dummy)
    dummy = impute(dummy)
    dummy = encode_categoricals(dummy)
    X, y  = build_feature_matrix(dummy)
    X_tr, X_v, X_te, y_tr, y_v, y_te = split_data(X, y)
    X_sm, y_sm = apply_smote(X_tr, y_tr)
    print("Smoke test passed.")
