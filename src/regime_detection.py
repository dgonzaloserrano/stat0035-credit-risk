# src/regime_detection.py
# ─────────────────────────────────────────────────────────────────────────────
# Markov-switching regime detection model.
# Fits a two-regime Markov autoregressive model on a composite macro signal
# (standardised unemployment rate + standardised VIX) following Hamilton (1989)
# and Umeaduma (2025).
#
# Output:
#   - regime  : 0 = expansion,  1 = stress
#   - p_stress: smoothed probability of being in the stress regime (continuous)
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


def fit_regime_model(
    macro: pd.DataFrame,
    n_regimes: int = 2,
    ar_order:  int = 1,
) -> pd.DataFrame:
    """
    Fit a Markov-switching autoregressive model on a composite macro signal.

    Parameters
    ----------
    macro      : Monthly macro DataFrame with 'unemployment_rate' and 'vix' columns.
    n_regimes  : Number of latent regimes (default 2: expansion / stress).
    ar_order   : Autoregressive order within each regime (default 1).

    Returns
    -------
    DataFrame indexed by monthly Period with columns ['p_stress', 'regime'].
    """
    try:
        from statsmodels.tsa.regime_switching.markov_autoregression import (
            MarkovAutoregression,
        )
    except ImportError:
        raise ImportError("Install statsmodels: pip install statsmodels")

    # ── Build composite signal ────────────────────────────────────────────
    # Standardise each series then average — equally weighting unemployment
    # and market fear (VIX) as the two primary stress indicators.
    signal_cols = [c for c in ["unemployment_rate", "vix"] if c in macro.columns]
    if not signal_cols:
        raise ValueError("macro must contain at least 'unemployment_rate' or 'vix'.")

    composite = (
        macro[signal_cols]
        .apply(lambda col: (col - col.mean()) / col.std())
        .mean(axis=1)
        .dropna()
    )
    print(f"Composite signal: {len(composite)} monthly observations "
          f"({composite.index.min()} → {composite.index.max()})")

    # ── Fit model ─────────────────────────────────────────────────────────
    print("Fitting Markov-switching AR model (this may take ~30–60 seconds)...")
    model = MarkovAutoregression(
        composite,
        k_regimes=n_regimes,
        order=ar_order,
        switching_ar=True,        # allow AR coefficient to differ by regime
        switching_variance=True,  # allow variance to differ by regime
    )
    result = model.fit(disp=False, maxiter=2000)
    print(result.summary())

    # ── Identify stress regime ────────────────────────────────────────────
    # The stress regime is the one whose smoothed probability correlates most
    # positively with the composite signal (high unemployment / high VIX).
    corrs = [
        result.smoothed_marginal_probabilities[i].corr(composite)
        for i in range(n_regimes)
    ]
    stress_idx = int(np.argmax(corrs))
    print(f"Stress regime index: {stress_idx}  "
          f"(correlation with composite = {corrs[stress_idx]:.3f})")

    p_stress     = result.smoothed_marginal_probabilities[stress_idx]
    regime_label = (p_stress > 0.5).astype(int)

    # ── Align index to Period('M') ────────────────────────────────────────
    # Align index to the smoothed probabilities (AR(1) loses one observation)
    idx = composite.index[-len(p_stress):]
    if not isinstance(idx, pd.PeriodIndex):
        idx = pd.DatetimeIndex(idx).to_period("M")

    out = pd.DataFrame(
        {"p_stress": p_stress.values, "regime": regime_label.values},
        index=idx,
    )

    n_stress = int(out["regime"].sum())
    print(f"Stress months identified: {n_stress} / {len(out)} "
          f"({n_stress/len(out):.1%})")
    return out


def plot_regimes(
    macro: pd.DataFrame,
    regime_df: pd.DataFrame,
    save_path: str = "results/regime_detection.png",
) -> None:
    """
    Plot the composite macro signal alongside the smoothed stress probability
    and shade identified stress periods.
    """
    signal_cols = [c for c in ["unemployment_rate", "vix"] if c in macro.columns]
    composite = (
        macro[signal_cols]
        .apply(lambda col: (col - col.mean()) / col.std())
        .mean(axis=1)
        .dropna()
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    # ── Top panel: composite signal with stress shading ───────────────────
    x_vals = composite.index.astype(str)
    ax1.plot(x_vals, composite.values, color="#2c7bb6", linewidth=1.2, label="Macro composite")
    # Shade stress periods
    in_stress = False
    for i, (idx, row) in enumerate(regime_df.iterrows()):
        if row["regime"] == 1 and not in_stress:
            start = i
            in_stress = True
        elif row["regime"] == 0 and in_stress:
            ax1.axvspan(start, i, alpha=0.15, color="crimson")
            in_stress = False
    if in_stress:
        ax1.axvspan(start, len(regime_df), alpha=0.15, color="crimson")
    ax1.set_ylabel("Standardised composite signal", fontsize=10)
    ax1.set_title("Macroeconomic Composite Signal and Detected Stress Regimes",
                  fontsize=12, fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.tick_params(axis="x", labelbottom=False)

    # ── Bottom panel: smoothed stress probability ─────────────────────────
    reg_x = regime_df.index.astype(str)
    ax2.fill_between(reg_x, regime_df["p_stress"].values,
                     alpha=0.5, color="crimson", label="P(stress regime)")
    ax2.axhline(0.5, linestyle="--", color="black", linewidth=0.8, alpha=0.6)
    ax2.set_ylabel("P(stress regime)", fontsize=10)
    ax2.set_ylim(0, 1)
    ax2.legend(loc="upper right")

    # Sparse x-tick labels
    n = len(reg_x)
    step = max(1, n // 12)
    ax2.set_xticks(range(0, n, step))
    ax2.set_xticklabels([reg_x[i] for i in range(0, n, step)],
                        rotation=45, ha="right", fontsize=8)

    plt.tight_layout()
    import os; os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Regime plot saved → {save_path}")


def add_regime_to_loans(
    loans: pd.DataFrame,
    regime_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Left-join regime labels and stress probabilities onto the loan DataFrame
    by issue year-month.
    Missing values (loans outside the macro date range) default to Regime 0.
    """
    df = loans.merge(
        regime_df[["regime", "p_stress"]],
        left_on="issue_ym",
        right_index=True,
        how="left",
    )
    df["regime"]   = df["regime"].fillna(0).astype(int)
    df["p_stress"] = df["p_stress"].fillna(0.0)

    print("Regime distribution in loan dataset:")
    print(df["regime"].value_counts().rename({0: "Expansion (0)", 1: "Stress (1)"}).to_string())
    return df


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Smoke test with synthetic macro data
    rng  = np.random.default_rng(42)
    idx  = pd.period_range("2007-01", "2018-12", freq="M")
    # Simulate a spike in 2008-2009 (stress period)
    unemp = 5.0 + rng.normal(0, 0.5, len(idx))
    unemp[12:30] += 4.0   # 2008-01 to 2009-06 crisis
    vix = 18 + rng.normal(0, 3, len(idx))
    vix[12:30] += 35.0
    macro = pd.DataFrame({"unemployment_rate": unemp, "vix": vix}, index=idx)
    regime_df = fit_regime_model(macro)
    print(regime_df.head(10))
    print("Regime detection smoke test passed.")
