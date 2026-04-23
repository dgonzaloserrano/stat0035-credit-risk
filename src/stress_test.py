# src/stress_test.py
# ─────────────────────────────────────────────────────────────────────────────
# Macroeconomic stress testing framework.
#
# Three scenarios calibrated to the LendingClub 2007-2018 historical range:
#   - Boom      : conditions similar to 2015-2017 expansion
#   - Baseline  : long-run average conditions
#   - Recession : conditions approximating the 2008-2009 crisis
#
# For each scenario:
#   1. Replace macro feature values in the test set (borrower features fixed)
#   2. Re-predict PD with the trained model
#   3. Compute portfolio Expected Loss:  EL = PD × LGD × EAD
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


# ─────────────────────────────────────────────────────────────────────────────
# Scenario definitions
# ─────────────────────────────────────────────────────────────────────────────

SCENARIOS = {
    "Boom": {
        "unemployment_rate":  3.5,
        "fed_funds_rate":     1.5,
        "gdp_growth":         3.2,
        "consumer_sentiment": 98.0,
        "vix":                12.0,
        "house_price_index":  185.0,
        "credit_card_delinq": 2.1,
        "consumer_credit":    3200.0,
        "yield_spread":       1.8,
        "savings_rate":       7.5,
        "regime":              0,
        "p_stress":            0.05,
    },
    "Baseline": {
        "unemployment_rate":  5.5,
        "fed_funds_rate":     3.5,
        "gdp_growth":         1.8,
        "consumer_sentiment": 82.0,
        "vix":                18.0,
        "house_price_index":  165.0,
        "credit_card_delinq": 3.5,
        "consumer_credit":    2800.0,
        "yield_spread":       0.8,
        "savings_rate":       5.5,
        "regime":              0,
        "p_stress":            0.20,
    },
    "Recession": {
        "unemployment_rate":  9.5,
        "fed_funds_rate":     0.25,
        "gdp_growth":        -2.5,
        "consumer_sentiment": 55.0,
        "vix":                55.0,
        "house_price_index":  130.0,
        "credit_card_delinq": 6.5,
        "consumer_credit":    2400.0,
        "yield_spread":      -0.5,
        "savings_rate":       4.0,
        "regime":              1,
        "p_stress":            0.90,
    },
}

MACRO_COLS = [
    "unemployment_rate",
    "fed_funds_rate",
    "gdp_growth",
    "consumer_sentiment",
    "vix",
    "house_price_index",
    "credit_card_delinq",
    "consumer_credit",
    "yield_spread",
    "savings_rate",
    "regime",
    "p_stress",
]


# ─────────────────────────────────────────────────────────────────────────────
# Core stress test function
# ─────────────────────────────────────────────────────────────────────────────

def run_stress_test(
    model,
    X_test:        pd.DataFrame,
    loan_amounts:  pd.Series,
    lgd:           float = 0.60,
) -> pd.DataFrame:
    """
    Run all three macro scenarios against the fitted model.

    Parameters
    ----------
    model        : Fitted credit risk model with predict_proba().
    X_test       : Test feature matrix (must contain macro columns as features).
    loan_amounts : Series of loan face values aligned to X_test index (EAD proxy).
    lgd          : Loss Given Default assumption (regulatory standard: 0.45–0.75).
                   Default = 0.60 (conservative consumer lending assumption).

    Returns
    -------
    DataFrame with one row per scenario and columns:
        Scenario, Mean PD (%), Portfolio EL ($M), Mean EL per Loan ($), PD Change vs Baseline
    """
    results = []
    baseline_pd = None

    for scenario, values in SCENARIOS.items():
        # Clone test set and overwrite macro columns only
        X_scenario = X_test.copy()
        for col, val in values.items():
            if col in X_scenario.columns:
                X_scenario[col] = val

        # Predicted PD vector
        pd_vec  = model.predict_proba(X_scenario)[:, 1]
        mean_pd = float(pd_vec.mean())

        # Align loan amounts
        lam = loan_amounts.reindex(X_test.index).fillna(loan_amounts.median())

        # Expected Loss = PD × LGD × EAD  (EAD ≈ loan amount)
        el_vec   = pd_vec * lgd * lam.values
        total_el = float(el_vec.sum())
        mean_el  = float(el_vec.mean())

        if scenario == "Baseline":
            baseline_pd = mean_pd

        results.append({
            "Scenario":               scenario,
            "Mean PD (%)":            round(mean_pd * 100, 2),
            "Portfolio EL ($M)":      round(total_el / 1e6, 2),
            "Mean EL per Loan ($)":   round(mean_el, 0),
        })

        print(f"  {scenario:12s} → Mean PD: {mean_pd:.2%}  |  "
              f"Total EL: ${total_el/1e6:.1f}M  |  Mean EL/loan: ${mean_el:,.0f}")

    df = pd.DataFrame(results)

    # PD change relative to baseline
    if baseline_pd:
        bp = df.loc[df["Scenario"] == "Baseline", "Mean PD (%)"].values[0]
        df["PD Change vs Baseline (pp)"] = (df["Mean PD (%)"] - bp).round(2)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Sensitivity analysis  (vary one macro variable at a time)
# ─────────────────────────────────────────────────────────────────────────────

def macro_sensitivity(
    model,
    X_test:   pd.DataFrame,
    variable: str,
    values:   list,
) -> pd.DataFrame:
    """
    Vary a single macro variable across a range while holding all others
    at Baseline levels.  Returns a DataFrame of mean PD at each value.

    Example:
        sensitivity = macro_sensitivity(
            model, X_te,
            variable='unemployment_rate',
            values=[3, 4, 5, 6, 7, 8, 9, 10]
        )
    """
    results = []
    baseline = SCENARIOS["Baseline"].copy()

    for val in values:
        X_s = X_test.copy()
        # Set all macro cols to baseline first
        for col, bval in baseline.items():
            if col in X_s.columns:
                X_s[col] = bval
        # Then override the target variable
        if variable in X_s.columns:
            X_s[variable] = val

        mean_pd = model.predict_proba(X_s)[:, 1].mean()
        results.append({variable: val, "Mean PD (%)": round(mean_pd * 100, 3)})

    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────────────────────
# Visualisations
# ─────────────────────────────────────────────────────────────────────────────

def plot_stress_results(
    stress_df: pd.DataFrame,
    save_path: str = "results/stress_test.png",
) -> None:
    """Side-by-side bar charts of Mean PD and Portfolio EL by scenario."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    colors    = ["#2ecc71", "#3498db", "#e74c3c"]
    scenarios = stress_df["Scenario"].tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.bar(scenarios, stress_df["Mean PD (%)"], color=colors, alpha=0.85, width=0.5)
    for i, v in enumerate(stress_df["Mean PD (%)"]):
        ax1.text(i, v + 0.1, f"{v:.2f}%", ha="center", fontsize=10)
    ax1.set_title("Mean Probability of Default", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Mean PD (%)", fontsize=10)
    ax1.set_ylim(0, stress_df["Mean PD (%)"].max() * 1.3)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(scenarios, stress_df["Portfolio EL ($M)"], color=colors, alpha=0.85, width=0.5)
    for i, v in enumerate(stress_df["Portfolio EL ($M)"]):
        ax2.text(i, v + 0.1, f"${v:.1f}M", ha="center", fontsize=10)
    ax2.set_title("Portfolio Expected Loss", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Expected Loss ($M)", fontsize=10)
    ax2.set_ylim(0, stress_df["Portfolio EL ($M)"].max() * 1.3)
    ax2.grid(axis="y", alpha=0.3)

    plt.suptitle("Macroeconomic Stress Test Results (LGD = 60%)",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Stress test chart saved → {save_path}")


def plot_sensitivity_curve(
    sensitivity_df: pd.DataFrame,
    variable:       str,
    save_path:      str = "results/sensitivity.png",
) -> None:
    """Line plot of mean PD as a single macro variable is varied."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sensitivity_df[variable], sensitivity_df["Mean PD (%)"],
            color="#e74c3c", linewidth=2, marker="o", markersize=5)
    ax.set_xlabel(variable.replace("_", " ").title(), fontsize=10)
    ax.set_ylabel("Mean PD (%)", fontsize=10)
    ax.set_title(f"PD Sensitivity to {variable.replace('_',' ').title()}",
                 fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Sensitivity curve saved → {save_path}")
