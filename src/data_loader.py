# src/data_loader.py
# ─────────────────────────────────────────────────────────────────────────────
# Loads the LendingClub accepted loans dataset and FRED macroeconomic data,
# then merges them by loan issue month into a single modelling DataFrame.
#
# INSTRUCTIONS:
#   1. Download the LendingClub dataset from Kaggle:
#      https://www.kaggle.com/datasets/wordsforthewise/lending-club
#      Save the accepted loans CSV to:  data/raw/lending_club_loans.csv
#
#   2. Get a free FRED API key at:  https://fred.stlouisfed.org/docs/api/api_key.html
#      Pass it to load_fred(api_key='YOUR_KEY')
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
from pathlib import Path

RAW_PATH = Path("data/raw/lending_club_loans.csv")

# ---------------------------------------------------------------------------
# Feature columns available AT ORIGINATION ONLY
# We strictly exclude grade, sub_grade, int_rate, funded_amnt, funded_amnt_inv
# because LendingClub generates these AFTER the credit decision — including
# them would constitute look-ahead bias (Sanz-Guerrero & Arroyo, 2024).
# ---------------------------------------------------------------------------
ORIGINATION_COLS = [
    "loan_amnt",
    "term",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "initial_list_status",
    "application_type",
    "mort_acc",
    "pub_rec_bankruptcies",
    "loan_status",
]

# Binary target mapping
DEFAULT_STATUSES = {
    "Charged Off",
    "Default",
    "Late (31-120 days)",
    "Does not meet the credit policy. Status:Charged Off",
}
PAID_STATUSES = {
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
}

# ---------------------------------------------------------------------------
# FRED macroeconomic series
# Original 5 + 5 expanded variables (Idea 3)
# ---------------------------------------------------------------------------
FRED_SERIES = {
    # ── Original 5 ────────────────────────────────────────────────────────
    "unemployment_rate":  "UNRATE",           # Monthly, %
    "fed_funds_rate":     "FEDFUNDS",         # Monthly, %
    "gdp_growth":         "A191RL1Q225SBEA",  # Quarterly real GDP growth %
    "consumer_sentiment": "UMCSENT",          # Monthly index (U of Michigan)
    "vix":                "VIXCLS",           # Daily VIX -> resampled to monthly mean
    # ── New 5 (Idea 3) ────────────────────────────────────────────────────
    "house_price_index":  "CSUSHPISA",        # Case-Shiller national HPI
    "credit_card_delinq": "DRCCLACBS",        # Credit card delinquency rate %
    "consumer_credit":    "TOTALSL",          # Total consumer credit ($B)
    "yield_spread":       "T10Y2Y",           # 10yr minus 2yr Treasury spread
    "savings_rate":       "PSAVERT",          # Personal savings rate %
}

# Quarterly series that need forward-filling to monthly
QUARTERLY_SERIES = {"gdp_growth", "credit_card_delinq", "consumer_credit"}


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """
    Load and minimally clean the LendingClub dataset.
    Returns a DataFrame with resolved loans only (drops 'Current', 'In Grace Period', etc.)
    and a binary 'default' target column.
    """
    print("Loading LendingClub data...")
    df = pd.read_csv(path, low_memory=False, usecols=ORIGINATION_COLS)
    print(f"  Raw shape: {df.shape}")

    # Keep only fully resolved loans
    mask = df["loan_status"].isin(DEFAULT_STATUSES | PAID_STATUSES)
    df = df[mask].copy()
    print(f"  Resolved loans: {df.shape[0]:,}")

    # Construct binary target
    df["default"] = df["loan_status"].isin(DEFAULT_STATUSES).astype(int)
    df = df.drop(columns=["loan_status"])

    # Parse issue date to year-month period (used for macro merge key)
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df["issue_ym"] = df["issue_d"].dt.to_period("M")

    print(f"  Default rate:   {df['default'].mean():.2%}")
    print(f"  Date range:     {df['issue_d'].min().date()} → {df['issue_d'].max().date()}")
    return df


def load_fred(
    api_key: str,
    start: str = "2007-01-01",
    end: str = "2018-12-31",
) -> pd.DataFrame:
    """
    Download all 10 macroeconomic time series from FRED and return a monthly
    DataFrame indexed by Period('M').
    """
    try:
        from fredapi import Fred
    except ImportError:
        raise ImportError("Install fredapi: pip install fredapi")

    fred = Fred(api_key=api_key)
    frames = {}

    for col, series_id in FRED_SERIES.items():
        print(f"  Fetching FRED series {series_id} ({col})...")
        try:
            s = fred.get_series(series_id, start, end)
            s.index = pd.to_datetime(s.index)
            s = s.resample("ME").mean()
            frames[col] = s
        except Exception as e:
            print(f"  WARNING: Could not fetch {series_id}: {e}. Filling with NaN.")
            frames[col] = pd.Series(dtype=float)

    macro = pd.DataFrame(frames)

    # Forward-fill quarterly / low-frequency series to monthly
    for col in QUARTERLY_SERIES:
        if col in macro.columns:
            macro[col] = macro[col].ffill()

    # Forward-fill any remaining NaNs from sparse series
    macro = macro.ffill().bfill()

    # Convert to Period index for clean merging
    macro.index = macro.index.to_period("M")

    print(f"  Macro DataFrame shape: {macro.shape}")
    print(f"  Macro date range: {macro.index.min()} -> {macro.index.max()}")
    print(f"  Columns: {list(macro.columns)}")
    return macro


def fetch_realtime_macro(api_key: str) -> dict:
    """
    Idea 1: Fetch the LATEST available value for each macro series from FRED.
    Returns a dict of {col_name: latest_value} reflecting current conditions.
    Used by the Streamlit app to populate the 'Live / Today' scenario.
    """
    try:
        from fredapi import Fred
    except ImportError:
        raise ImportError("Install fredapi: pip install fredapi")

    fred = Fred(api_key=api_key)
    live = {}

    for col, series_id in FRED_SERIES.items():
        try:
            s = fred.get_series_latest_release(series_id)
            # Drop NaNs and take the most recent non-null value
            val = float(s.dropna().iloc[-1])
            live[col] = round(val, 3)
            print(f"  Live {col}: {val}")
        except Exception as e:
            print(f"  WARNING: Could not fetch live {series_id}: {e}")
            live[col] = None

    # Derive regime heuristic from live data:
    # stress if unemployment > 6.5 OR vix > 25
    unemp = live.get("unemployment_rate") or 5.5
    vix   = live.get("vix") or 18.0
    live["regime"]   = 1 if (unemp > 6.5 or vix > 25) else 0
    live["p_stress"] = round(min(1.0, max(0.0, (unemp - 4) / 8 + (vix - 15) / 60)), 2)

    return live


def fetch_historical_macro(api_key: str) -> pd.DataFrame:
    """
    Idea 2: Fetch the full historical monthly macro DataFrame from 2007 to today.
    Used by the Streamlit date-slider to replay historical conditions.
    Returns a DataFrame indexed by Period('M') with all 10 macro columns.
    """
    from datetime import date
    today = date.today().strftime("%Y-%m-%d")
    return load_fred(api_key=api_key, start="2007-01-01", end=today)


def merge_macro(loans: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join FRED macro data onto the loan DataFrame by issue year-month.
    """
    df = loans.merge(macro, left_on="issue_ym", right_index=True, how="left")
    missing = df[list(macro.columns)].isnull().mean()
    print("Macro missing rates after merge:")
    print(missing.to_string())
    return df


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_raw()
    print(df.dtypes)
    print(df.head(3))
