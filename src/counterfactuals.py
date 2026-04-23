# src/counterfactuals.py
# ─────────────────────────────────────────────────────────────────────────────
# Counterfactual recourse analysis.
#
# Approach: greedy feature-wise search over actionable features.
# For each feature, tries a range of realistic changes and measures
# the actual PD reduction using the full 71-feature LightGBM model.
# No wrapper, no padding — the full feature vector is always preserved.
#
# Reference:
#   Mothilal, R.K., Sharma, A., and Tan, C. (2020). Explaining machine
#   learning classifiers through diverse counterfactual explanations.
#   Proceedings of the 2020 ACM FAccT Conference, pp. 607-617.
# ─────────────────────────────────────────────────────────────────────────────

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ── Actionable features with realistic search steps ───────────────────────────
#
# Each entry defines:
#   direction : "increase" | "decrease" — the only realistic direction
#   steps     : absolute changes to try (applied in the given direction)
#   reason    : human-readable justification for the actionability constraint
#
# Features NOT listed here are treated as immutable (macro variables,
# delinquency history, geographic state, etc.).

SEARCH_FEATURES = {
    "fico": {
        "direction": "increase",
        "steps": [10, 20, 30, 40, 50, 60, 80],
        "reason": "FICO score can be improved through responsible credit use over time",
        "max_val": 850,
    },
    "dti": {
        "direction": "decrease",
        "steps": [2, 5, 8, 12, 15, 20],
        "reason": "DTI can be reduced by paying down existing debt before applying",
        "min_val": 0,
    },
    "revol_util": {
        "direction": "decrease",
        "steps": [5, 10, 15, 20, 30, 40],
        "reason": "Revolving utilisation can be reduced by paying down credit card balances",
        "min_val": 0,
    },
    "loan_amnt": {
        "direction": "decrease",
        "steps": [1000, 2000, 3000, 5000, 7500, 10000],
        "reason": "Borrower can request a smaller loan amount at application",
        "min_val": 1000,
    },
    "inq_last_6mths": {
        "direction": "decrease",
        "steps": [1, 2, 3, 4],
        "reason": "Borrower can avoid new credit applications in the six months prior",
        "min_val": 0,
    },
    "annual_inc": {
        "direction": "increase",
        "steps": [5000, 10000, 15000, 20000, 30000],
        "reason": "Higher reported income reduces relative debt burden",
        "max_val": None,
    },
    "emp_length": {
        "direction": "increase",
        "steps": [1, 2, 3, 4],
        "reason": "Longer employment tenure is associated with lower default risk",
        "max_val": 10,
    },
    "open_acc": {
        "direction": "decrease",
        "steps": [1, 2, 3],
        "reason": "Reducing number of open accounts can improve credit profile",
        "min_val": 1,
    },
}

# These are immutable — never suggested as recourse
IMMUTABLE_FEATURES = [
    "delinq_2yrs", "pub_rec", "mort_acc",
    "unemployment_rate", "fed_funds_rate", "gdp_growth",
    "consumer_sentiment", "vix", "house_price_index",
    "credit_card_delinq", "consumer_credit", "yield_spread",
    "savings_rate", "regime", "p_stress",
]


def build_dice_explainer(model, X_train, y_train,
                         continuous_features=None,
                         categorical_features=None):
    """
    Lightweight compatibility stub — returns a simple namespace
    that stores the model and training data for use by
    generate_counterfactuals. Does not use DiCE internally.
    """
    class SimpleExplainer:
        def __init__(self, model, X_train, y_train):
            self.model   = model
            self.X_train = X_train
            self.y_train = y_train

    exp = SimpleExplainer(model, X_train, y_train)
    return exp, None


def generate_counterfactuals(
        explainer,
        query_instance,
        X_train,
        desired_class=0,
        desired_range=None,
        n_cf=3,
        features_to_vary=None,
):
    """
    Generate n_cf diverse counterfactual recourse paths for a single borrower.

    Uses a greedy feature-wise search: for each actionable feature, tries
    a range of realistic value changes and measures the resulting reduction
    in predicted default probability using the full trained model.
    Only changes that actually reduce PD are retained.

    Parameters
    ----------
    explainer       : SimpleExplainer from build_dice_explainer
    query_instance  : single-row DataFrame of the borrower to explain
    X_train         : training data (used for feature range bounds)
    n_cf            : number of diverse recourse paths to return
    (other params ignored for API compatibility)

    Returns
    -------
    cf_df : DataFrame with columns Feature, Original Value, Counterfactual,
            New PD, PD Reduction, Direction, Reason
    None  : (second return value kept for API compatibility)
    """
    model      = explainer.model
    orig_row   = query_instance.copy()
    target_prob = desired_range[1] if desired_range else 0.20

    # Get original probability using full feature vector
    orig_prob = float(model.predict_proba(orig_row)[:, 1][0])

    single_results  = []
    combined_results= []

    # ── Single-feature search ─────────────────────────────────────────────────
    for feat, info in SEARCH_FEATURES.items():
        if feat not in orig_row.columns:
            continue

        orig_val  = float(orig_row[feat].iloc[0])
        direction = info["direction"]
        min_val   = info.get("min_val", None)
        max_val   = info.get("max_val", None)

        best_reduction = 0
        best_cf_val    = None
        best_new_prob  = orig_prob

        for step in info["steps"]:
            if direction == "increase":
                new_val = orig_val + step
                if max_val is not None and new_val > max_val:
                    continue
            else:
                new_val = orig_val - step
                if min_val is not None and new_val < min_val:
                    continue
                if new_val < 0:
                    continue

            # Apply change to full feature vector
            cf_row       = orig_row.copy()
            cf_row[feat] = new_val
            new_prob     = float(model.predict_proba(cf_row)[:, 1][0])
            reduction    = orig_prob - new_prob

            if reduction > best_reduction:
                best_reduction = reduction
                best_cf_val    = round(new_val, 2)
                best_new_prob  = new_prob
                # Stop at the smallest step that crosses the target threshold
                if new_prob <= target_prob:
                    break

        if best_cf_val is not None and best_reduction > 0.002:
            single_results.append({
                "feature":   feat,
                "orig_val":  round(orig_val, 3),
                "cf_val":    best_cf_val,
                "new_prob":  best_new_prob,
                "reduction": best_reduction,
                "direction": direction,
                "reason":    info["reason"],
            })

    # Sort by PD reduction
    single_results.sort(key=lambda x: x["reduction"], reverse=True)

    # ── Two-feature combinations (top singles) ────────────────────────────────
    top = single_results[:5]
    seen_pairs = set()

    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            f1, f2 = top[i], top[j]
            pair_key = tuple(sorted([f1["feature"], f2["feature"]]))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            cf_row            = orig_row.copy()
            cf_row[f1["feature"]] = f1["cf_val"]
            cf_row[f2["feature"]] = f2["cf_val"]
            new_prob          = float(model.predict_proba(cf_row)[:, 1][0])
            reduction         = orig_prob - new_prob

            if reduction > 0:
                combined_results.append({
                    "feature":   f"{f1['feature']} + {f2['feature']}",
                    "orig_val":  f"{f1['orig_val']} / {f2['orig_val']}",
                    "cf_val":    f"{f1['cf_val']} / {f2['cf_val']}",
                    "new_prob":  new_prob,
                    "reduction": reduction,
                    "direction": "combined",
                    "reason":    f"{f1['reason']}; {f2['reason']}",
                })

    combined_results.sort(key=lambda x: x["reduction"], reverse=True)

    # ── Select diverse top n_cf paths ─────────────────────────────────────────
    all_results  = single_results + combined_results
    all_results.sort(key=lambda x: x["reduction"], reverse=True)

    chosen       = []
    used_primary = set()

    for r in all_results:
        primary = r["feature"].split(" + ")[0]
        if primary not in used_primary:
            chosen.append(r)
            used_primary.add(primary)
        if len(chosen) >= n_cf:
            break

    if not chosen:
        return None, None

    # ── Build output DataFrame ────────────────────────────────────────────────
    rows = []
    for c in chosen:
        rows.append({
            "Feature":        c["feature"],
            "Original Value": c["orig_val"],
            "Counterfactual": c["cf_val"],
            "New PD":         f"{c['new_prob']:.1%}",
            "PD Reduction":   f"-{c['reduction']*100:.1f}pp",
            "Direction":      ("↑" if c["direction"] == "increase"
                               else "↓" if c["direction"] == "decrease"
                               else "↕"),
            "Reason":         c["reason"],
        })

    return pd.DataFrame(rows), None


def plot_cf_comparison(query_instance, cf_df, model,
                       borrower_label="Borrower", save_path=None):
    """Bar chart comparing original vs counterfactual feature values."""
    if cf_df is None or len(cf_df) == 0:
        return

    # Only plot single-feature rows with numeric values
    numeric_rows = []
    for _, row in cf_df.iterrows():
        if "+" not in str(row["Feature"]):
            try:
                float(row["Original Value"])
                float(row["Counterfactual"])
                numeric_rows.append(row)
            except (ValueError, TypeError):
                pass

    if not numeric_rows:
        return

    n = len(numeric_rows)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), facecolor="white")
    if n == 1:
        axes = [axes]

    orig_prob = float(model.predict_proba(query_instance)[:, 1][0])

    for ax, row in zip(axes, numeric_rows):
        feat     = row["Feature"]
        orig_val = float(row["Original Value"])
        cf_val   = float(row["Counterfactual"])
        new_pd   = row["New PD"]

        ax.bar(["Original"], [orig_val], color="#E57373", alpha=0.85, width=0.4)
        ax.bar(["Counterfactual"], [cf_val], color="#64B5F6", alpha=0.85, width=0.4)
        ax.set_title(
            f"{feat}\n{orig_prob:.1%} → {new_pd}",
            fontsize=10, fontweight="bold"
        )
        ax.set_ylabel("Feature Value", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Counterfactual Recourse — {borrower_label}",
        fontsize=11, fontweight="bold", y=1.02
    )
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"  Saved → {save_path}")
    plt.close()


def run_counterfactual_analysis(model, X_train, y_train, X_test,
                                shap_probs, desired_prob_threshold=0.20,
                                n_cf=3, results_dir="results"):
    """
    Run counterfactual analysis for high-risk and median-risk borrowers
    from the SHAP test sample. Saves charts and CSVs.
    """
    print("\n" + "="*60)
    print("  STEP 12: Counterfactual Recourse Analysis")
    print("="*60)

    os.makedirs(results_dir, exist_ok=True)
    explainer, _ = build_dice_explainer(model, X_train, y_train)

    shap_sample = X_test.sample(len(shap_probs), random_state=42)
    high_idx    = int(np.argmax(shap_probs))
    median_idx  = int(np.argsort(shap_probs)[len(shap_probs) // 2])

    summaries = []

    for label, idx in [("High-Risk Borrower", high_idx),
                       ("Median-Risk Borrower", median_idx)]:
        row      = shap_sample.iloc[[idx]]
        orig_pd  = float(model.predict_proba(row)[:, 1][0])
        print(f"\n  {label}: PD = {orig_pd:.1%}")

        cf_df, _ = generate_counterfactuals(
            explainer, row, X_train, n_cf=n_cf
        )

        if cf_df is None:
            print(f"    No recourse paths found.")
            continue

        print(cf_df[["Feature", "Original Value",
                     "Counterfactual", "New PD", "PD Reduction"]].to_string(
            index=False))

        cf_df.to_csv(
            f"{results_dir}/cf_{label.lower().replace(' ','-')}.csv",
            index=False
        )
        plot_cf_comparison(
            row, cf_df, model,
            borrower_label=label,
            save_path=f"{results_dir}/cf_{label.lower().replace(' ','-')}.png"
        )
        summaries.append({
            "borrower":    label,
            "original_pd": round(orig_pd * 100, 2),
            "paths":       cf_df.to_dict("records")
        })

    print(f"\n  Results saved to {results_dir}/")
    return summaries
