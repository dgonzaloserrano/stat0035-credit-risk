# main.py
# ─────────────────────────────────────────────────────────────────────────────
# Master orchestration script.
# Run from the project root:  python main.py
#
# ─────────────────────────────────────────────────────────────────────────────

import os
import warnings
import pandas as pd
import numpy as np
from src.counterfactuals import run_counterfactual_analysis

warnings.filterwarnings("ignore")

# ── Configuration ─────────────────────────────────────────────────────────────
FRED_API_KEY = "YOUR_FRED_API_KEY_HERE"  # get a free key at fred.stlouisfed.org 
RANDOM_STATE   = 42
N_OPTUNA_TRIALS= 50       # reduce to 20 for a quick test run
SHAP_SAMPLE_N  = 2000     # rows to use for SHAP (smaller = faster)
LGD            = 0.60     # Loss Given Default assumption

MACRO_COLS = [
    "unemployment_rate", "fed_funds_rate", "gdp_growth",
    "consumer_sentiment", "vix",
    "house_price_index", "credit_card_delinq", "consumer_credit",
    "yield_spread", "savings_rate",
]

os.makedirs("results", exist_ok=True)
os.makedirs("models",  exist_ok=True)

# ── Imports ───────────────────────────────────────────────────────────────────
from src.data_loader      import load_raw, load_fred, merge_macro
from src.preprocessing    import (
    engineer_features, drop_high_missing, impute,
    encode_categoricals, build_feature_matrix,
    split_data, apply_smote,
)
from src.regime_detection import fit_regime_model, plot_regimes, add_regime_to_loans
from src.models           import (
    get_logistic, get_random_forest, get_xgboost, get_lightgbm, get_mlp,
    train_model, save_model, load_model,
    optimise_xgboost, optimise_lightgbm,
)
from src.evaluation       import (
    evaluate_model, compare_models,
    plot_roc_curves, plot_precision_recall, plot_condition_comparison,
    run_statistical_tests, plot_auc_confidence_intervals,
)
from src.explainability   import (
    compute_shap_values, plot_shap_summary, plot_shap_waterfall,
    plot_shap_dependence, macro_feature_attribution,
    plot_macro_attribution_bar, get_top_shap_features,
)
from src.stress_test      import (
    run_stress_test, macro_sensitivity,
    plot_stress_results, plot_sensitivity_curve,
)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load data
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 1: Loading LendingClub and FRED data")
print("="*60)

loans = load_raw()
macro = load_fred(api_key=FRED_API_KEY)
df    = merge_macro(loans, macro)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — Regime detection
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 2: Markov-switching regime detection")
print("="*60)

regime_df = fit_regime_model(macro)
plot_regimes(macro, regime_df, save_path="results/regime_detection.png")
regime_df.to_csv("data/regime/regime_labels.csv")
df = add_regime_to_loans(df, regime_df)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — Pre-processing
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 3: Pre-processing")
print("="*60)

df = engineer_features(df)
df = drop_high_missing(df, threshold=0.40)
df = impute(df)
df = encode_categoricals(df, rare_threshold=0.01)

# ── Define feature sets for the three experimental conditions ─────────────
all_feature_cols  = [c for c in df.columns
                     if c not in ("default", "issue_d", "issue_ym")]
regime_cols       = ["regime", "p_stress"]
macro_regime_cols = MACRO_COLS + regime_cols
borrower_only     = [c for c in all_feature_cols if c not in macro_regime_cols]

X_full, y = build_feature_matrix(df)

# Condition A: borrower features only
X_A = X_full[[c for c in borrower_only if c in X_full.columns]]
# Condition B: borrower + raw macro
X_B = X_full[[c for c in borrower_only + MACRO_COLS if c in X_full.columns]]
# Condition C: all features (borrower + macro + regime) — used as primary
X_C = X_full

print(f"\nFeature counts — A: {X_A.shape[1]}, B: {X_B.shape[1]}, C: {X_C.shape[1]}")

# ── Split on Condition C (superset) ──────────────────────────────────────
X_tr_C, X_v_C, X_te_C, y_tr, y_v, y_te = split_data(
    X_C, y, random_state=RANDOM_STATE
)

# Derive same row splits for A and B
train_idx = X_tr_C.index
val_idx   = X_v_C.index
test_idx  = X_te_C.index

X_tr_A, X_v_A, X_te_A = X_A.loc[train_idx], X_A.loc[val_idx], X_A.loc[test_idx]
X_tr_B, X_v_B, X_te_B = X_B.loc[train_idx], X_B.loc[val_idx], X_B.loc[test_idx]

# ── SMOTE on training sets ────────────────────────────────────────────────
print("\nApplying SMOTE to training sets...")
X_tr_A_sm, y_tr_sm = apply_smote(X_tr_A, y_tr, random_state=RANDOM_STATE)
X_tr_B_sm, _       = apply_smote(X_tr_B, y_tr, random_state=RANDOM_STATE)
X_tr_C_sm, _       = apply_smote(X_tr_C, y_tr, random_state=RANDOM_STATE)

# Save processed data
df.to_parquet("data/processed/loans_processed.parquet", index=False)
print("Processed dataset saved → data/processed/loans_processed.parquet")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 4 — Hyperparameter optimisation (Condition C, best feature set)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 4: Bayesian hyperparameter optimisation (Condition C)")
print("="*60)

print("\nOptimising XGBoost...")
best_xgb = optimise_xgboost(
    X_tr_C_sm, y_tr_sm, X_v_C, y_v,
    n_trials=N_OPTUNA_TRIALS, random_state=RANDOM_STATE,
)

print("\nOptimising LightGBM...")
best_lgb = optimise_lightgbm(
    X_tr_C_sm, y_tr_sm, X_v_C, y_v,
    n_trials=N_OPTUNA_TRIALS, random_state=RANDOM_STATE,
)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 5 — Train all models across all three conditions
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 5: Training models")
print("="*60)

import xgboost  as xgb
import lightgbm as lgb

def make_xgb(params):
    p = {**params, "eval_metric": "auc",
         "verbosity": 0, "random_state": RANDOM_STATE}
    return xgb.XGBClassifier(**p)

def make_lgb(params):
    p = {**params, "verbose": -1, "random_state": RANDOM_STATE}
    return lgb.LGBMClassifier(**p)

# ── Condition A ───────────────────────────────────────────────────────────
print("\n--- Condition A (borrower features only) ---")
lgb_A = train_model(make_lgb(best_lgb), X_tr_A_sm, y_tr_sm, X_v_A, y_v)
xgb_A = train_model(make_xgb(best_xgb), X_tr_A_sm, y_tr_sm, X_v_A, y_v)
lr_A  = train_model(get_logistic(), X_tr_A_sm, y_tr_sm)
save_model(lgb_A, "models/lgb_A.pkl")
save_model(xgb_A, "models/xgb_A.pkl")

# ── Condition B ───────────────────────────────────────────────────────────
print("\n--- Condition B (+ macro variables) ---")
lgb_B = train_model(make_lgb(best_lgb), X_tr_B_sm, y_tr_sm, X_v_B, y_v)
xgb_B = train_model(make_xgb(best_xgb), X_tr_B_sm, y_tr_sm, X_v_B, y_v)
lr_B  = train_model(get_logistic(), X_tr_B_sm, y_tr_sm)
save_model(lgb_B, "models/lgb_B.pkl")

# ── Condition C ───────────────────────────────────────────────────────────
print("\n--- Condition C (+ regime, full model) ---")
lgb_C = train_model(make_lgb(best_lgb), X_tr_C_sm, y_tr_sm, X_v_C, y_v)
xgb_C = train_model(make_xgb(best_xgb), X_tr_C_sm, y_tr_sm, X_v_C, y_v)
lr_C  = train_model(get_logistic(), X_tr_C_sm, y_tr_sm)
rf_C  = train_model(get_random_forest(), X_tr_C_sm, y_tr_sm)
mlp_C = train_model(get_mlp(), X_tr_C_sm, y_tr_sm)
save_model(lgb_C, "models/lgb_C.pkl")
save_model(xgb_C, "models/xgb_C.pkl")
save_model(rf_C,  "models/rf_C.pkl")
save_model(lr_C,  "models/lr_C.pkl")
save_model(mlp_C, "models/mlp_C.pkl")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 6 — Evaluation
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 6: Evaluation")
print("="*60)

# Full model comparison on Condition C
all_results, all_probs = [], {}
for name, model, X_te in [
    ("Logistic Regression", lr_C,  X_te_C),
    ("Random Forest",       rf_C,  X_te_C),
    ("XGBoost",             xgb_C, X_te_C),
    ("LightGBM",            lgb_C, X_te_C),
    ("MLP",                 mlp_C, X_te_C),
]:
    m = evaluate_model(name, model, X_te, y_te)
    all_results.append(m)
    all_probs[name] = model.predict_proba(X_te)[:, 1]

comparison_df = compare_models(all_results)
comparison_df.to_csv("results/model_comparison_C.csv")
plot_roc_curves(all_probs, y_te, save_path="results/roc_curves_C.png")
plot_precision_recall(all_probs, y_te, save_path="results/pr_curves_C.png")

# Condition comparison (LightGBM AUC across A, B, C)
from sklearn.metrics import roc_auc_score
cond_comp = {
    "A (Borrower only)":  {"LightGBM": roc_auc_score(y_te, lgb_A.predict_proba(X_te_A)[:,1]),
                           "XGBoost":  roc_auc_score(y_te, xgb_A.predict_proba(X_te_A)[:,1]),
                           "Logistic": roc_auc_score(y_te, lr_A.predict_proba(X_te_A)[:,1])},
    "B (+ Macro)":        {"LightGBM": roc_auc_score(y_te, lgb_B.predict_proba(X_te_B)[:,1]),
                           "XGBoost":  roc_auc_score(y_te, xgb_B.predict_proba(X_te_B)[:,1]),
                           "Logistic": roc_auc_score(y_te, lr_B.predict_proba(X_te_B)[:,1])},
    "C (+ Regime)":       {"LightGBM": roc_auc_score(y_te, lgb_C.predict_proba(X_te_C)[:,1]),
                           "XGBoost":  roc_auc_score(y_te, xgb_C.predict_proba(X_te_C)[:,1]),
                           "Logistic": roc_auc_score(y_te, lr_C.predict_proba(X_te_C)[:,1])},
}
pd.DataFrame(cond_comp).T.to_csv("results/condition_comparison.csv")
plot_condition_comparison(cond_comp, save_path="results/condition_comparison.png")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 6b — Statistical significance testing (DeLong test + CIs)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 6b: Statistical significance testing")
print("="*60)

# Predicted probabilities for the three-condition comparison (LightGBM only)
condition_probs = {
    "Cond_A_LGB": lgb_A.predict_proba(X_te_A)[:, 1],
    "Cond_B_LGB": lgb_B.predict_proba(X_te_B)[:, 1],
    "Cond_C_LGB": lgb_C.predict_proba(X_te_C)[:, 1],
}

# Predicted probabilities for all Condition C models
model_probs_C = {
    "LightGBM":            lgb_C.predict_proba(X_te_C)[:, 1],
    "XGBoost":             xgb_C.predict_proba(X_te_C)[:, 1],
    "Random Forest":       rf_C.predict_proba(X_te_C)[:, 1],
    "MLP":                 mlp_C.predict_proba(X_te_C)[:, 1],
    "Logistic Regression": lr_C.predict_proba(X_te_C)[:, 1],
}

ci_df, delong_df = run_statistical_tests(
    condition_probs=condition_probs,
    model_probs=model_probs_C,
    y_true=y_te,
    save_path="results/statistical_tests.csv",
)

plot_auc_confidence_intervals(
    ci_df,
    save_path="results/auc_confidence_intervals.png",
)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 7 — SHAP explainability (primary model = LightGBM Condition C)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 7: SHAP explainability")
print("="*60)

shap_idx  = X_te_C.sample(SHAP_SAMPLE_N, random_state=RANDOM_STATE).index
X_shap    = X_te_C.loc[shap_idx]

shap_vals, explainer = compute_shap_values(lgb_C, X_shap, model_type="tree")

plot_shap_summary(shap_vals, X_shap, save_path="results/shap_summary.png")

# Waterfall for 3 representative loans (high risk, medium risk, low risk)
probs = lgb_C.predict_proba(X_shap)[:, 1]
high_risk_idx   = int(np.argmax(probs))
low_risk_idx    = int(np.argmin(probs))
median_risk_idx = int(np.argsort(probs)[len(probs)//2])

for label, idx in [("high_risk", high_risk_idx),
                   ("median_risk", median_risk_idx),
                   ("low_risk", low_risk_idx)]:
    plot_shap_waterfall(shap_vals, idx=idx,
                        save_path=f"results/shap_waterfall_{label}.png")

# Dependence plots for key macro features
for feat in ["unemployment_rate", "fico", "dti"]:
    if feat in X_shap.columns:
        plot_shap_dependence(
            shap_vals, X_shap,
            feature=feat,
            interaction_feature="regime" if "regime" in X_shap.columns else "auto",
            save_path=f"results/shap_dependence_{feat}.png",
        )

# Macro attribution decomposition (novel contribution)
all_macro = MACRO_COLS + ["regime", "p_stress"]
decomp    = macro_feature_attribution(shap_vals, X_shap, macro_cols=all_macro)
decomp.to_csv("results/shap_macro_attribution.csv", index=False)
plot_macro_attribution_bar(decomp, save_path="results/shap_macro_attribution.png")

# Top features table
top_features = get_top_shap_features(shap_vals, X_shap, n=20)
top_features.to_csv("results/top_shap_features.csv", index=False)
print("\nTop 10 features by mean |SHAP|:")
print(top_features.head(10).to_string(index=False))


# ═════════════════════════════════════════════════════════════════════════════
# STEP 8 — Stress testing
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 8: Macroeconomic stress testing")
print("="*60)

loan_amounts = (
    df.loc[X_te_C.index, "loan_amnt"]
    if "loan_amnt" in df.columns
    else pd.Series(15000, index=X_te_C.index)
)

print("\nRunning scenario stress test...")
stress_df = run_stress_test(lgb_C, X_te_C, loan_amounts, lgd=LGD)
stress_df.to_csv("results/stress_test_results.csv", index=False)
plot_stress_results(stress_df, save_path="results/stress_test.png")

print("\nRunning unemployment sensitivity analysis...")
unemp_sens = macro_sensitivity(lgb_C, X_te_C,
                                variable="unemployment_rate",
                                values=[3, 4, 5, 6, 7, 8, 9, 10, 11])
unemp_sens.to_csv("results/sensitivity_unemployment.csv", index=False)
plot_sensitivity_curve(unemp_sens, variable="unemployment_rate",
                       save_path="results/sensitivity_unemployment.png")


from src.validation       import (
    plot_calibration_curve,
    plot_default_rate_heatmap,
    simple_temporal_auc,
)

# ═════════════════════════════════════════════════════════════════════════════
# STEP 9 — Calibration curves
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 9: Probability calibration analysis")
print("="*60)

calib_probs = {
    "Logistic Regression": lr_C.predict_proba(X_te_C)[:, 1],
    "Random Forest":       rf_C.predict_proba(X_te_C)[:, 1],
    "XGBoost":             xgb_C.predict_proba(X_te_C)[:, 1],
    "LightGBM":            lgb_C.predict_proba(X_te_C)[:, 1],
    "MLP":                 mlp_C.predict_proba(X_te_C)[:, 1],
}

cal_df = plot_calibration_curve(
    calib_probs, y_te,
    n_bins=10,
    save_path="results/calibration_curve.png",
)
cal_df.to_csv("results/calibration_stats.csv", index=False)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 10 — Default rate heatmap
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 10: Default rate heatmap (FICO band x Year)")
print("="*60)

heatmap_pivot = plot_default_rate_heatmap(
    df,
    save_path="results/default_rate_heatmap.png",
)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 11 — Temporal out-of-time validation
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 11: Temporal out-of-time validation (2016-2018)")
print("="*60)

temporal_models = {
    "Logistic Regression": lr_C,
    "Random Forest":       rf_C,
    "XGBoost":             xgb_C,
    "LightGBM":            lgb_C,
    "MLP":                 mlp_C,
}

temporal_df = simple_temporal_auc(
    models_probs_random = calib_probs,
    models_dict         = temporal_models,
    df                  = df,
    X_C                 = X_C,
    y                   = y,
    train_end           = "2015-12",
    test_start          = "2016-01",
    save_path           = "results/temporal_validation.png",
)
temporal_df.to_csv("results/temporal_validation.csv", index=False)

# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PIPELINE COMPLETE")
print("  All results saved to results/")
print("  All models saved to models/")
print("="*60)



