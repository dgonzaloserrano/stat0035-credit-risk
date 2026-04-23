# src/explainability.py
# ─────────────────────────────────────────────────────────────────────────────
# SHAP-based explainability pipeline.
#
# Produces:
#   1. Global beeswarm summary plot   (feature importance + directionality)
#   2. Waterfall plot                 (single-borrower decision decomposition)
#   3. Dependence plots               (non-linear feature effects)
#   4. Macro attribution decomposition (novel contribution of this dissertation)
#   5. LIME local explanation         (triangulation with SHAP)
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# SHAP
# ─────────────────────────────────────────────────────────────────────────────

def compute_shap_values(model, X_sample: pd.DataFrame, model_type: str = "tree"):
    """
    Compute SHAP values for the provided sample.

    Parameters
    ----------
    model      : Fitted model (XGBoost, LightGBM, RF, or logistic).
    X_sample   : Feature DataFrame to explain (recommend 1,000–5,000 rows).
    model_type : 'tree' for gradient-boosted/RF models, 'linear' for logistic.

    Returns
    -------
    (shap_values, explainer)  — shap.Explanation object and the Explainer.
    """
    try:
        import shap
    except ImportError:
        raise ImportError("Install shap: pip install shap")

    print(f"Computing SHAP values for {len(X_sample):,} observations...")

    if model_type == "tree":
        # TreeSHAP: exact Shapley values in polynomial time
        # Works natively with XGBoost, LightGBM, RandomForest
        explainer = shap.TreeExplainer(model)
    elif model_type == "linear":
        explainer = shap.LinearExplainer(
            model.named_steps["clf"],
            shap.maskers.Independent(X_sample, max_samples=500),
        )
    else:
        # Kernel SHAP — model-agnostic but slow; use small X_sample
        background = shap.sample(X_sample, 100)
        explainer  = shap.KernelExplainer(
            lambda x: model.predict_proba(x)[:, 1], background
        )

    shap_values = explainer(X_sample)
    print("SHAP computation complete.")
    return shap_values, explainer


def plot_shap_summary(
    shap_values,
    X_sample:    pd.DataFrame,
    save_path:   str = "results/shap_summary.png",
    max_display: int = 20,
) -> None:
    """
    Beeswarm summary plot: each dot is one observation.
    Colour = feature value (red = high, blue = low).
    x-axis = SHAP value (impact on log-odds of default).
    """
    import shap
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, max_display=max_display, show=False)
    plt.title("SHAP Feature Importance — Global Summary", fontsize=12,
              fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"SHAP summary plot saved → {save_path}")


def plot_shap_waterfall(
    shap_values,
    idx:       int = 0,
    save_path: str = "results/shap_waterfall.png",
) -> None:
    """
    Waterfall plot for a single borrower (index idx in shap_values).
    Shows additive contribution of each feature to the final prediction.
    Used for individual loan officer explanations and the Streamlit tool.
    """
    import shap
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 7))
    shap.waterfall_plot(shap_values[idx], show=False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"SHAP waterfall plot saved → {save_path}")


def plot_shap_dependence(
    shap_values,
    X_sample:            pd.DataFrame,
    feature:             str,
    interaction_feature: str = "auto",
    save_path:           str = "results/shap_dependence.png",
) -> None:
    """
    Dependence plot for a single feature.
    Shows non-linear relationship between feature value and SHAP value.
    Coloured by an interaction feature (default: auto-detected).
    """
    import shap
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(8, 5))
    shap.dependence_plot(
        feature,
        shap_values.values,
        X_sample,
        interaction_index=interaction_feature,
        show=False,
    )
    plt.title(f"SHAP Dependence: {feature}", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"SHAP dependence plot saved → {save_path}")


def macro_feature_attribution(
    shap_values,
    X_sample:   pd.DataFrame,
    macro_cols: list,
) -> pd.DataFrame:
    """
    Novel macro attribution decomposition (key contribution of this dissertation).

    Decomposes total mean absolute SHAP value into three components:
      - Macro variables   (FRED time series features)
      - Regime signals    (Markov-switching regime label + p_stress)
      - Borrower features (all remaining origination-time features)

    Returns a DataFrame with columns ['Component', 'Mean |SHAP|', 'Share (%)'].
    """
    import shap

    mean_abs = pd.Series(
        np.abs(shap_values.values).mean(axis=0),
        index=X_sample.columns,
    )

    regime_cols   = [c for c in ["regime", "p_stress"] if c in X_sample.columns]
    raw_macro_cols= [c for c in macro_cols
                     if c in X_sample.columns and c not in regime_cols]
    borrower_cols = [c for c in X_sample.columns
                     if c not in raw_macro_cols and c not in regime_cols]

    total = mean_abs.sum()

    decomp = pd.DataFrame({
        "Component": ["Macro variables", "Regime signals", "Borrower features"],
        "Mean |SHAP|": [
            mean_abs[raw_macro_cols].sum() if raw_macro_cols else 0.0,
            mean_abs[regime_cols].sum()    if regime_cols    else 0.0,
            mean_abs[borrower_cols].sum()  if borrower_cols  else 0.0,
        ],
    })
    decomp["Share (%)"] = (decomp["Mean |SHAP|"] / total * 100).round(1)

    print("\n── Macro Attribution Decomposition ──────────────────────")
    print(decomp.to_string(index=False))
    print("─" * 55)
    return decomp


def plot_macro_attribution_bar(
    decomp:    pd.DataFrame,
    save_path: str = "results/shap_macro_attribution.png",
) -> None:
    """Horizontal bar chart of the macro attribution decomposition."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    colors = ["#3498db", "#e74c3c", "#2ecc71"]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(decomp["Component"], decomp["Share (%)"],
                   color=colors, alpha=0.85)
    for bar, val in zip(bars, decomp["Share (%)"]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=10)
    ax.set_xlabel("Share of Mean |SHAP| (%)", fontsize=10)
    ax.set_title("SHAP Attribution: Macro vs Regime vs Borrower Features",
                 fontsize=11, fontweight="bold")
    ax.set_xlim(0, decomp["Share (%)"].max() * 1.2)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Attribution bar chart saved → {save_path}")


def get_top_shap_features(shap_values, X_sample: pd.DataFrame,
                          n: int = 15) -> pd.DataFrame:
    """Return a sorted DataFrame of the top-n features by mean |SHAP|."""
    mean_abs = pd.Series(
        np.abs(shap_values.values).mean(axis=0),
        index=X_sample.columns,
    ).sort_values(ascending=False)
    return mean_abs.head(n).reset_index().rename(
        columns={"index": "Feature", 0: "Mean |SHAP|"}
    )


# ─────────────────────────────────────────────────────────────────────────────
# LIME  (local triangulation)
# ─────────────────────────────────────────────────────────────────────────────

def lime_explain_instance(
    model,
    X_train:    pd.DataFrame,
    X_instance,
    n_features: int = 10,
    num_samples: int = 1000,
) -> dict:
    """
    Generate a LIME explanation for a single borrower instance.
    X_instance may be a pd.Series or a single-row pd.DataFrame.
    Returns a dict of {feature: weight} for the top n_features.
    Used for triangulation with SHAP in the Streamlit tool.
    """
    try:
        import lime.lime_tabular
    except ImportError:
        raise ImportError("Install lime: pip install lime")

    # Normalise to a 1-D numpy array regardless of input type
    if isinstance(X_instance, pd.DataFrame):
        instance_values = X_instance.iloc[0].values
    else:
        instance_values = X_instance.values

    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data  = X_train.values,
        feature_names  = X_train.columns.tolist(),
        class_names    = ["Paid", "Default"],
        mode           = "classification",
        random_state   = 42,
    )
    exp = explainer.explain_instance(
        data_row    = instance_values,
        predict_fn  = model.predict_proba,
        num_features= n_features,
        num_samples = num_samples,
    )
    return dict(exp.as_list())
