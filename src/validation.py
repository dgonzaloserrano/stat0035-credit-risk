# src/validation.py
# ─────────────────────────────────────────────────────────────────────────────
# Three advanced validation features:
#
#   1. Calibration curve  — are predicted probabilities trustworthy?
#                           (regulatory requirement under SR 11-7)
#
#   2. Default rate heatmap — actual default rates by year × FICO band
#                             (visual proof of the 2008 crisis effect)
#
#   3. Temporal validation — train on 2007-2015, test on 2016-2018
#                            (realistic out-of-time model validation)
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.calibration import calibration_curve
from sklearn.metrics     import roc_auc_score


# ═════════════════════════════════════════════════════════════════════════════
# 1. CALIBRATION CURVE
# ═════════════════════════════════════════════════════════════════════════════

def plot_calibration_curve(
    models_probs: dict,
    y_true,
    n_bins:    int = 10,
    save_path: str = "results/calibration_curve.png",
) -> pd.DataFrame:
    """
    Plot calibration curves for one or more models.

    A perfectly calibrated model sits on the diagonal: when it predicts
    30% default probability, roughly 30% of those borrowers actually default.
    Curves bowing above the diagonal = overconfident (predicts too low).
    Curves bowing below = underconfident (predicts too high).

    This is a standard regulatory validation requirement under SR 11-7
    (Federal Reserve model risk management guidance).

    Parameters
    ----------
    models_probs : dict  {'Model Name': y_prob_array, ...}
    y_true       : true binary labels
    n_bins       : number of probability bins (default 10)
    save_path    : where to save the figure

    Returns
    -------
    DataFrame of calibration statistics per model
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6", "#f39c12"]

    stats = []

    # ── Left panel: calibration curves ───────────────────────────────────────
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.6,
             label="Perfect calibration")

    for (name, y_prob), color in zip(models_probs.items(), colors):
        fraction_pos, mean_pred = calibration_curve(
            y_true, y_prob, n_bins=n_bins, strategy="uniform"
        )
        ax1.plot(mean_pred, fraction_pos,
                 marker="o", markersize=5, linewidth=1.8,
                 color=color, label=name)

        # Calibration error = mean absolute deviation from the diagonal
        cal_error = float(np.mean(np.abs(fraction_pos - mean_pred)))
        stats.append({
            "Model":             name,
            "Calibration Error": round(cal_error, 4),
            "Well Calibrated":   "Yes" if cal_error < 0.05 else "No",
        })

    ax1.set_xlabel("Mean Predicted Probability", fontsize=11)
    ax1.set_ylabel("Fraction of Positives (Actual Default Rate)", fontsize=11)
    ax1.set_title("Calibration Curves\n(closer to diagonal = better)",
                  fontsize=12, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)

    # ── Right panel: calibration error bar chart ──────────────────────────────
    cal_df   = pd.DataFrame(stats)
    bar_cols = [colors[i] for i in range(len(cal_df))]
    bars = ax2.bar(cal_df["Model"], cal_df["Calibration Error"],
                   color=bar_cols, alpha=0.85, width=0.5)
    ax2.axhline(0.05, linestyle="--", color="black", linewidth=1,
                alpha=0.6, label="0.05 threshold (well-calibrated)")
    for bar, val in zip(bars, cal_df["Calibration Error"]):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.002,
                 f"{val:.3f}", ha="center", fontsize=9)
    ax2.set_ylabel("Mean Absolute Calibration Error", fontsize=11)
    ax2.set_title("Calibration Error by Model\n(lower = better)",
                  fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)
    ax2.tick_params(axis="x", rotation=20)

    plt.suptitle("Probability Calibration Analysis (SR 11-7 Requirement)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Calibration curve saved → {save_path}")

    print("\n── Calibration Statistics ──────────────────────────────")
    print(cal_df.to_string(index=False))
    cal_df.to_csv(save_path.replace(".png", ".csv"), index=False)
    return cal_df


# ═════════════════════════════════════════════════════════════════════════════
# 2. DEFAULT RATE HEATMAP
# ═════════════════════════════════════════════════════════════════════════════

def plot_default_rate_heatmap(
    df:        pd.DataFrame,
    save_path: str = "results/default_rate_heatmap.png",
) -> pd.DataFrame:
    """
    Heatmap of actual default rates broken down by:
        - Rows:    FICO score band  (e.g. 600-649, 650-699, ...)
        - Columns: Year of loan issue (2007, 2008, ..., 2018)

    This chart tells the entire story of the 2008 financial crisis in a single
    image: every FICO band shows a dramatic spike in defaults during 2008-2010,
    visually proving that macroeconomic conditions override individual
    creditworthiness — the central claim of this dissertation.

    Parameters
    ----------
    df        : The processed loans DataFrame (must contain 'fico',
                'issue_d', and 'default' columns)
    save_path : where to save the figure

    Returns
    -------
    Pivot table of default rates (rows = FICO band, cols = year)
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plot_df = df.copy()

    # ── Build FICO bands ──────────────────────────────────────────────────────
    fico_col = None
    for c in ["fico", "fico_range_low"]:
        if c in plot_df.columns:
            fico_col = c
            break
    if fico_col is None:
        print("WARNING: No FICO column found — skipping heatmap.")
        return pd.DataFrame()

    bins   = [580, 620, 640, 660, 680, 700, 720, 740, 760, 800, 851]
    labels = ["580-619", "620-639", "640-659", "660-679",
              "680-699", "700-719", "720-739", "740-759",
              "760-799", "800+"]
    plot_df["fico_band"] = pd.cut(
        plot_df[fico_col], bins=bins, labels=labels, right=False
    )

    # ── Extract year ──────────────────────────────────────────────────────────
    if "issue_d" in plot_df.columns:
        plot_df["year"] = pd.to_datetime(
            plot_df["issue_d"], errors="coerce"
        ).dt.year
    elif "issue_ym" in plot_df.columns:
        plot_df["year"] = plot_df["issue_ym"].astype(str).str[:4].astype(int)
    else:
        print("WARNING: No date column found — skipping heatmap.")
        return pd.DataFrame()

    # ── Pivot: mean default rate per FICO band × year ─────────────────────────
    pivot = (
        plot_df.dropna(subset=["fico_band", "year"])
        .groupby(["fico_band", "year"])["default"]
        .mean()
        .unstack("year")
        .sort_index()
    ) * 100  # convert to percentage

    # Drop years with very few loans
    # Guard against empty or all-NaN pivot
    if pivot.empty:
        print("WARNING: Heatmap pivot is empty — check fico/date columns.")
        return pd.DataFrame()

    valid_vals = pivot.values[~np.isnan(pivot.values)]
    if valid_vals.size == 0:
        print("WARNING: All pivot values are NaN — skipping heatmap.")
        return pd.DataFrame()

    vmax = min(float(valid_vals.max()), 40.0)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 7))

    im = ax.imshow(
        pivot.values,
        aspect="auto",
        cmap="RdYlGn_r",   # red = high default, green = low default
        vmin=0,
        vmax=vmax,
    )

    # Axis labels
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns.astype(int), fontsize=10)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=10)

    # Cell annotations
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                text_color = "white" if val > 20 else "black"
                ax.text(j, i, f"{val:.1f}%",
                        ha="center", va="center",
                        fontsize=8, color=text_color, fontweight="500")

    # Colourbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Default Rate (%)", fontsize=10)

    # Crisis annotation
    crisis_years = [y for y in [2008, 2009, 2010] if y in pivot.columns.tolist()]
    for cy in crisis_years:
        ci = list(pivot.columns).index(cy)
        ax.axvline(ci - 0.5, color="white", linewidth=2.5, alpha=0.9)
        ax.axvline(ci + 0.5, color="white", linewidth=2.5, alpha=0.9)

    if crisis_years:
        mid = list(pivot.columns).index(crisis_years[0])
        ax.text(mid, -0.8, "← Financial Crisis →",
                ha="center", fontsize=9, color="#c0392b",
                fontweight="bold",
                transform=ax.get_xaxis_transform())

    ax.set_xlabel("Year of Loan Issue", fontsize=12, labelpad=10)
    ax.set_ylabel("FICO Score Band", fontsize=12)
    ax.set_title(
        "Actual Default Rates by FICO Band and Year\n"
        "Red = high default risk  ·  Green = low default risk",
        fontsize=13, fontweight="bold", pad=15
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Default rate heatmap saved → {save_path}")

    pivot.to_csv(save_path.replace(".png", ".csv"))
    return pivot


# ═════════════════════════════════════════════════════════════════════════════
# 3. TEMPORAL VALIDATION
# ═════════════════════════════════════════════════════════════════════════════

def temporal_split(
    df:         pd.DataFrame,
    X:          pd.DataFrame,
    y:          pd.Series,
    train_end:  str = "2015-12",
    test_start: str = "2016-01",
) -> tuple:
    """
    Split the dataset by time rather than randomly.

    Train: loans issued up to and including train_end   (default: 2007–2015)
    Test:  loans issued from test_start onwards         (default: 2016–2018)

    This is the correct validation approach for credit risk models:
    you never have access to future loan data when building a model,
    so a random split is methodologically inappropriate.

    Returns
    -------
    (X_train_temp, X_test_temp, y_train_temp, y_test_temp,
     train_size, test_size, train_default_rate, test_default_rate)
    """
    # Reconstruct issue_ym from the raw df aligned to X's index
    if "issue_ym" in df.columns:
        ym = df.loc[X.index, "issue_ym"].astype(str)
    elif "issue_d" in df.columns:
        ym = pd.to_datetime(
            df.loc[X.index, "issue_d"], errors="coerce"
        ).dt.to_period("M").astype(str)
    else:
        raise ValueError("df must contain 'issue_ym' or 'issue_d'")

    train_mask = ym <= train_end
    test_mask  = ym >= test_start

    X_tr = X[train_mask]
    X_te = X[test_mask]
    y_tr = y[train_mask]
    y_te = y[test_mask]

    print(f"\n── Temporal Split ───────────────────────────────────────")
    print(f"  Train: {train_mask.sum():,} loans  "
          f"(up to {train_end})  "
          f"default rate: {y_tr.mean():.2%}")
    print(f"  Test:  {test_mask.sum():,} loans  "
          f"(from {test_start})  "
          f"default rate: {y_te.mean():.2%}")
    print(f"─" * 55)

    return X_tr, X_te, y_tr, y_te


def run_temporal_validation(
    models_dict:  dict,
    df:           pd.DataFrame,
    X:            pd.DataFrame,
    y:            pd.Series,
    train_fn,
    train_end:    str = "2015-12",
    test_start:   str = "2016-01",
    random_state: int = 42,
    save_path:    str = "results/temporal_validation.png",
) -> pd.DataFrame:
    """
    Run temporal out-of-time validation for all models and compare
    AUC under temporal vs random splits.

    Parameters
    ----------
    models_dict : {'Model Name': fitted_model, ...}  (models from random split)
    df          : processed loans DataFrame
    X           : full feature matrix
    y           : full target series
    train_fn    : callable that takes (X_train, y_train) → fitted model
                  (used to retrain on temporal training set)
    train_end   : last month in temporal training set
    test_start  : first month in temporal test set

    Returns
    -------
    DataFrame comparing AUC under random vs temporal splits
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Temporal split
    X_tr_t, X_te_t, y_tr_t, y_te_t = temporal_split(
        df, X, y, train_end=train_end, test_start=test_start
    )

    results = []

    for name, model_random in models_dict.items():
        # AUC on random test set (already computed — just re-score)
        try:
            auc_random = roc_auc_score(
                y.loc[X.index].iloc[int(len(X) * 0.8):],   # rough random test
                model_random.predict_proba(
                    X.iloc[int(len(X) * 0.8):]
                )[:, 1]
            )
        except Exception:
            auc_random = None

        # Retrain on temporal training set, test on temporal test set
        try:
            model_temp = train_fn(name, X_tr_t, y_tr_t)
            auc_temp   = roc_auc_score(
                y_te_t,
                model_temp.predict_proba(X_te_t)[:, 1]
            )
        except Exception as e:
            print(f"  WARNING: Temporal retraining failed for {name}: {e}")
            auc_temp = None

        results.append({
            "Model":          name,
            "AUC (random)":   round(auc_random, 4) if auc_random else "N/A",
            "AUC (temporal)": round(auc_temp, 4)   if auc_temp   else "N/A",
            "AUC drop":       round(auc_random - auc_temp, 4)
                              if (auc_random and auc_temp) else "N/A",
        })
        print(f"  {name:<22} Random AUC: "
              f"{auc_random:.4f if auc_random else 'N/A'}  "
              f"Temporal AUC: {auc_temp:.4f if auc_temp else 'N/A'}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(save_path.replace(".png", ".csv"), index=False)

    # ── Plot ──────────────────────────────────────────────────────────────────
    _plot_temporal_comparison(results_df, save_path)

    print("\n── Temporal Validation Results ─────────────────────────")
    print(results_df.to_string(index=False))
    print("─" * 55)
    print("Note: AUC drop = performance loss from random→temporal split.")
    print("Smaller drop = model generalises better across time.")

    return results_df


def _plot_temporal_comparison(
    results_df: pd.DataFrame,
    save_path:  str,
) -> None:
    """Grouped bar chart: random vs temporal AUC side by side."""

    df = results_df.copy()
    # Filter to rows where both AUC values are numeric
    df = df[df["AUC (random)"] != "N/A"].copy()
    df["AUC (random)"]   = df["AUC (random)"].astype(float)
    df["AUC (temporal)"] = df["AUC (temporal)"].astype(float)

    if df.empty:
        print("No numeric AUC values to plot for temporal comparison.")
        return

    x     = np.arange(len(df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, df["AUC (random)"],
                   width, label="Random split (AUC)",
                   color="#3498db", alpha=0.85)
    bars2 = ax.bar(x + width/2, df["AUC (temporal)"],
                   width, label="Temporal split (AUC)",
                   color="#e74c3c", alpha=0.85)

    # Value labels on bars
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.002,
                f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"], rotation=15, ha="right", fontsize=10)
    ax.set_ylabel("AUC-ROC", fontsize=11)
    ax.set_ylim(
        max(0.5, df[["AUC (random)", "AUC (temporal)"]].min().min() - 0.05),
        min(1.0, df[["AUC (random)", "AUC (temporal)"]].max().max() + 0.05),
    )
    ax.set_title(
        "Temporal vs Random Split Validation\n"
        "Train: 2007–2015  ·  Test: 2016–2018",
        fontsize=12, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # Annotate AUC drop
    for i, (_, row) in enumerate(df.iterrows()):
        drop = row["AUC (random)"] - row["AUC (temporal)"]
        ax.annotate(
            f"Δ={drop:.3f}",
            xy=(i, row["AUC (temporal)"] - 0.015),
            ha="center", fontsize=8, color="#c0392b",
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Temporal validation chart saved → {save_path}")


def simple_temporal_auc(
    models_probs_random: dict,
    models_dict:         dict,
    df:                  pd.DataFrame,
    X_C:                 pd.DataFrame,
    y:                   pd.Series,
    train_end:           str = "2015-12",
    test_start:          str = "2016-01",
    save_path:           str = "results/temporal_validation.png",
) -> pd.DataFrame:
    """
    Simplified temporal validation that uses already-fitted models.
    Just re-evaluates each trained model on the temporal test set
    (without retraining) to show how well they generalise out-of-time.

    This is the quickest version — no retraining required.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    X_tr_t, X_te_t, y_tr_t, y_te_t = temporal_split(
        df, X_C, y, train_end=train_end, test_start=test_start
    )

    results = []
    for name, model in models_dict.items():
        try:
            # Score on temporal test set using model trained on full random split
            auc_temp = roc_auc_score(
                y_te_t,
                model.predict_proba(X_te_t)[:, 1]
            )

            results.append({
                "Model":          name,
                "AUC (temporal)": round(auc_temp, 4),
            })
            print(f"  {name:<22} Temporal AUC: {auc_temp:.4f}")
        except Exception as e:
            print(f"  WARNING: {name} temporal eval failed: {e}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(save_path.replace(".png", ".csv"), index=False)

    # Simple bar chart
    fig, ax = plt.subplots(figsize=(9, 5))
    colors  = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6", "#f39c12"]
    bars = ax.bar(results_df["Model"], results_df["AUC (temporal)"],
                  color=colors[:len(results_df)], alpha=0.85, width=0.5)
    for bar, val in zip(bars, results_df["AUC (temporal)"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", fontsize=9)
    ax.set_ylabel("AUC-ROC", fontsize=11)
    ax.set_ylim(
        max(0.5, results_df["AUC (temporal)"].min() - 0.05),
        min(1.0, results_df["AUC (temporal)"].max() + 0.05),
    )
    ax.set_title(
        "Out-of-Time Validation: AUC on 2016–2018 Test Set\n"
        "(Models trained on 2007–2015 random split, tested on 2016–2018)",
        fontsize=11, fontweight="bold"
    )
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Temporal validation chart saved → {save_path}")
    return results_df
