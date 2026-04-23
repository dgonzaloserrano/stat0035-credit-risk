# app/streamlit_app.py
# ─────────────────────────────────────────────────────────────────────────────
# Regime-Aware Credit Risk Analyser
# Three tabs:
#   Tab 1 — Score Borrower (prediction + SHAP)
#   Tab 2 — Macro Context (full 10-variable dashboard)
#   Tab 3 — Recourse Analysis (DiCE counterfactuals)
# ─────────────────────────────────────────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import warnings
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.counterfactuals import build_dice_explainer, generate_counterfactuals 

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Credit Risk Analyser",
    page_icon="📊",
    layout="wide"
)

# ── FRED key ──────────────────────────────────────────────────────────────────
def get_fred_key() -> str:
    try:
        return st.secrets["FRED_API_KEY"]
    except Exception:
        return os.environ.get("FRED_API_KEY", "")

ALL_MACRO_COLS = [
    "unemployment_rate", "fed_funds_rate", "gdp_growth",
    "consumer_sentiment", "vix",
    "house_price_index", "credit_card_delinq", "consumer_credit",
    "yield_spread", "savings_rate",
]

MACRO_LABELS = {
    "unemployment_rate":  "Unemployment Rate (%)",
    "fed_funds_rate":     "Fed Funds Rate (%)",
    "gdp_growth":         "GDP Growth (%)",
    "consumer_sentiment": "Consumer Sentiment",
    "vix":                "VIX (Fear Index)",
    "house_price_index":  "House Price Index",
    "credit_card_delinq": "Card Delinquency (%)",
    "consumer_credit":    "Consumer Credit ($B)",
    "yield_spread":       "Yield Spread (10-2yr)",
    "savings_rate":       "Savings Rate (%)",
}

# ── Static scenarios ──────────────────────────────────────────────────────────
STATIC_SCENARIOS = {
    "☀️  Boom": dict(
        unemployment_rate=3.5, fed_funds_rate=1.5, gdp_growth=3.2,
        consumer_sentiment=98.0, vix=12.0, house_price_index=185.0,
        credit_card_delinq=2.1, consumer_credit=3200.0, yield_spread=1.8,
        savings_rate=7.5, regime=0, p_stress=0.05,
    ),
    "📊  Baseline": dict(
        unemployment_rate=5.5, fed_funds_rate=3.5, gdp_growth=1.8,
        consumer_sentiment=82.0, vix=18.0, house_price_index=165.0,
        credit_card_delinq=3.5, consumer_credit=2800.0, yield_spread=0.8,
        savings_rate=5.5, regime=0, p_stress=0.20,
    ),
    "🌩️  Recession": dict(
        unemployment_rate=9.5, fed_funds_rate=0.25, gdp_growth=-2.5,
        consumer_sentiment=55.0, vix=55.0, house_price_index=130.0,
        credit_card_delinq=6.5, consumer_credit=2400.0, yield_spread=-0.5,
        savings_rate=4.0, regime=1, p_stress=0.90,
    ),
}

# ── Load model and reference data ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model...")
def load_assets():
    model = joblib.load("models/lgb_C.pkl")
    df    = pd.read_parquet("data/processed/loans_processed.parquet")

    # Build feature matrix (same as training)
    drop_cols = {"default", "issue_d", "issue_ym"}
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Labels — needed for DiCE explainer
    y = df["default"].astype(int) if "default" in df.columns else pd.Series(
        np.zeros(len(df)), index=df.index
    )

    # Sample for DiCE (no need for the full dataset)
    sample_n   = min(5000, len(X))
    X_cf_samp  = X.sample(sample_n, random_state=42)
    y_cf_samp  = y.loc[X_cf_samp.index]

    return model, list(X.columns), X, X_cf_samp, y_cf_samp

model, feature_cols, X_reference, X_train_cf, y_train_cf = load_assets()

# ── Historical macro ──────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner="Fetching historical macro data...")
def load_historical_macro(api_key: str) -> pd.DataFrame:
    if not api_key:
        return pd.DataFrame()
    try:
        import sys; sys.path.insert(0, ".")
        from src.data_loader import fetch_historical_macro
        df = fetch_historical_macro(api_key)
        df.index = df.index.astype(str)
        return df
    except Exception as e:
        st.warning(f"Historical macro error: {e}")
        return pd.DataFrame()

# ── Live macro ────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner="Fetching live macro data...")
def load_live_macro(api_key: str) -> dict:
    if not api_key:
        return {}
    try:
        import sys; sys.path.insert(0, ".")
        from src.data_loader import fetch_realtime_macro
        return fetch_realtime_macro(api_key)
    except Exception as e:
        st.warning(f"Live macro error: {e}")
        return {}

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Economic scenario selection
# ══════════════════════════════════════════════════════════════════════════════
st.sidebar.title("🌍 Economic Scenario")
fred_key = get_fred_key()

scenario_mode = st.sidebar.radio(
    "Scenario source:",
    ["📋  Preset scenarios", "📡  Live / Today (FRED)", "🕐  Historical date replay"],
    index=0,
)

scenario_vals  = {}
scenario_label = "Baseline"
hist_df        = pd.DataFrame()

# Preset -----------------------------------------------------------------------
if scenario_mode == "📋  Preset scenarios":
    sname = st.sidebar.radio(
        "Select scenario:", list(STATIC_SCENARIOS.keys()), index=1
    )
    scenario_vals  = STATIC_SCENARIOS[sname].copy()
    scenario_label = sname.split("  ")[1]

# Live / Today -----------------------------------------------------------------
elif scenario_mode == "📡  Live / Today (FRED)":
    if not fred_key:
        st.sidebar.error("Add FRED_API_KEY to .streamlit/secrets.toml")
        scenario_vals  = STATIC_SCENARIOS["📊  Baseline"].copy()
        scenario_label = "Baseline (no key)"
    else:
        live = load_live_macro(fred_key)
        if live:
            scenario_vals = live.copy()
            for col, val in STATIC_SCENARIOS["📊  Baseline"].items():
                if col not in scenario_vals or scenario_vals[col] is None:
                    scenario_vals[col] = val
            scenario_label = "Live / Today"
            st.sidebar.success("✅ Live FRED data loaded")
        else:
            scenario_vals  = STATIC_SCENARIOS["📊  Baseline"].copy()
            scenario_label = "Baseline (FRED unavailable)"

# Historical replay ------------------------------------------------------------
elif scenario_mode == "🕐  Historical date replay":
    if not fred_key:
        st.sidebar.error("FRED API key required.")
        scenario_vals  = STATIC_SCENARIOS["📊  Baseline"].copy()
        scenario_label = "Baseline (no key)"
    else:
        hist_df = load_historical_macro(fred_key)
        if hist_df.empty:
            scenario_vals  = STATIC_SCENARIOS["📊  Baseline"].copy()
            scenario_label = "Baseline (data error)"
        else:
            all_months  = sorted(hist_df.index.tolist())
            diss_months = [m for m in all_months if "2007" <= m <= "2018-12"]
            if not diss_months:
                diss_months = all_months

            selected = st.sidebar.select_slider(
                "📅 Select month (2007–2018):",
                options=diss_months,
                value="2008-09",
            )
            scenario_label = f"Historical: {selected}"
            row = hist_df.loc[selected].to_dict()
            scenario_vals = row.copy()

            unemp = float(scenario_vals.get("unemployment_rate") or 5.5)
            vix   = float(scenario_vals.get("vix") or 18.0)
            scenario_vals["regime"]   = 1 if (unemp > 6.5 or vix > 25) else 0
            scenario_vals["p_stress"] = round(
                min(1.0, max(0.0, (unemp - 4) / 8 + (vix - 15) / 60)), 2
            )
            for col, val in STATIC_SCENARIOS["📊  Baseline"].items():
                if col not in scenario_vals or scenario_vals.get(col) is None or (
                    isinstance(scenario_vals.get(col), float)
                    and np.isnan(scenario_vals[col])
                ):
                    scenario_vals[col] = val

            if "unemployment_rate" in hist_df.columns:
                st.sidebar.markdown("**Unemployment rate 2007–2018**")
                fig_s, ax_s = plt.subplots(figsize=(3.2, 1.6))
                months = hist_df.index.tolist()
                vals   = hist_df["unemployment_rate"].values
                ax_s.plot(range(len(months)), vals, color="#3498db", linewidth=1.2)
                if selected in months:
                    si = months.index(selected)
                    ax_s.axvline(si, color="#e74c3c", linewidth=1.5, linestyle="--")
                    ax_s.scatter([si], [vals[si]], color="#e74c3c", zorder=5, s=25)
                step = max(1, len(months) // 6)
                ax_s.set_xticks(range(0, len(months), step))
                ax_s.set_xticklabels(
                    [months[i][:7] for i in range(0, len(months), step)],
                    rotation=45, fontsize=6,
                )
                ax_s.tick_params(axis="y", labelsize=7)
                ax_s.grid(True, alpha=0.3)
                plt.tight_layout()
                st.sidebar.pyplot(fig_s)
                plt.close()

# Sidebar summary --------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Active: {scenario_label}**")
regime_str = "🔴 Stress" if scenario_vals.get("regime", 0) == 1 else "🟢 Expansion"
st.sidebar.markdown(f"Regime: **{regime_str}**")
for col in ALL_MACRO_COLS[:6]:
    val = scenario_vals.get(col)
    if val is not None:
        st.sidebar.text(
            f"{MACRO_LABELS.get(col,'')[:20]:<20}: {round(float(val), 2)}"
        )

# ══════════════════════════════════════════════════════════════════════════════
# MAIN PANEL — header
# ══════════════════════════════════════════════════════════════════════════════
st.title("📊 Regime-Aware Credit Risk Analyser")
st.caption("STAT0035 Dissertation — UCL Department of Statistical Science")

st.info(
    f"**Active scenario: {scenario_label}** — "
    f"Unemployment: {scenario_vals.get('unemployment_rate','—')}% | "
    f"VIX: {scenario_vals.get('vix','—')} | "
    f"GDP: {scenario_vals.get('gdp_growth','—')}% | "
    f"HPI: {scenario_vals.get('house_price_index','—')} | "
    f"Yield spread: {scenario_vals.get('yield_spread','—')} | "
    f"Regime: {'Stress 🔴' if scenario_vals.get('regime',0)==1 else 'Expansion 🟢'}"
)

# ── Borrower input form (above tabs so all tabs share it) ─────────────────────
st.subheader("Borrower Application Details")
col1, col2, col3 = st.columns(3)

with col1:
    loan_amnt   = st.number_input("Loan Amount ($)",         1000,   40000,  10000, step=500)
    annual_inc  = st.number_input("Annual Income ($)",       10000, 500000,  60000, step=1000)
    dti         = st.slider("Debt-to-Income Ratio (%)",      0.0,    50.0,   15.0,  step=0.5)
    fico        = st.slider("FICO Score",                    300,    850,    700,   step=5)

with col2:
    term        = st.selectbox("Loan Term (months)",         [36, 60])
    emp_length  = st.slider("Employment Length (years)",     0,      10,     3)
    revol_util  = st.slider("Revolving Utilisation (%)",     0.0,    100.0,  30.0,  step=1.0)
    open_acc    = st.number_input("Open Accounts",           1,      40,     8)

with col3:
    delinq_2yrs = st.number_input("Delinquencies (2 yrs)",  0, 10, 0)
    inq_last_6  = st.number_input("Credit Enquiries (6mo)", 0, 10, 1)
    pub_rec     = st.number_input("Public Records",          0,  5, 0)
    mort_acc    = st.number_input("Mortgage Accounts",       0, 10, 0)


def build_input_row() -> pd.DataFrame:
    """Construct the full feature vector from user inputs + active scenario."""
    row = X_reference.median().to_frame().T.copy()
    for col, val in [
        ("loan_amnt",      loan_amnt),
        ("annual_inc",     annual_inc),
        ("dti",            dti),
        ("fico",           fico),
        ("term",           float(term)),
        ("emp_length",     float(emp_length)),
        ("revol_util",     revol_util),
        ("open_acc",       float(open_acc)),
        ("delinq_2yrs",    float(delinq_2yrs)),
        ("inq_last_6mths", float(inq_last_6)),
        ("pub_rec",        float(pub_rec)),
        ("mort_acc",       float(mort_acc)),
        ("lti",            loan_amnt / max(annual_inc, 1)),
    ]:
        if col in row.columns:
            row[col] = val
    for col, val in scenario_vals.items():
        if col in row.columns and val is not None:
            try:
                row[col] = float(val)
            except (TypeError, ValueError):
                pass
    return row


# ── Score button ──────────────────────────────────────────────────────────────
score_clicked = st.button("🔍  Score this borrower", type="primary")

if score_clicked:
    input_df = build_input_row()
    pd_score = float(model.predict_proba(input_df)[0, 1])

    # Save to session state so the Recourse tab can access it
    st.session_state["last_input_df"]  = input_df
    st.session_state["last_pred_prob"] = pd_score
    st.session_state["scored"]         = True

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs([
    "📈  Prediction & SHAP",
    "🌍  Macro Context",
    "🔄  Recourse Analysis",
])

# ── TAB 1: Prediction + SHAP ──────────────────────────────────────────────────
with tab1:
    if not st.session_state.get("scored"):
        st.info("Click **Score this borrower** above to see the prediction and explanation.")
    else:
        input_df = st.session_state["last_input_df"]
        pd_score = st.session_state["last_pred_prob"]

        if pd_score < 0.15:
            band, emoji = "Low Risk",    "🟢"
        elif pd_score < 0.35:
            band, emoji = "Medium Risk", "🟡"
        else:
            band, emoji = "High Risk",   "🔴"

        st.subheader("Prediction Results")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Probability of Default", f"{pd_score:.1%}")
        k2.metric("Risk Band", f"{emoji} {band}")
        k3.metric("Scenario", scenario_label)
        k4.metric("Regime",
                  "🔴 Stress" if scenario_vals.get("regime", 0) == 1
                  else "🟢 Expansion")

        st.subheader("Decision Explanation (SHAP Waterfall)")
        st.caption(
            "Red bars increase predicted default probability; "
            "blue bars decrease it. SHAP values are on the log-odds scale."
        )
        with st.spinner("Computing SHAP values..."):
            try:
                explainer = shap.TreeExplainer(model)
                sv        = explainer(input_df)
                fig, ax   = plt.subplots(figsize=(10, 7))
                shap.waterfall_plot(sv[0], show=False, max_display=15)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            except Exception as e:
                st.warning(f"SHAP computation failed: {e}")

        st.subheader("Borrower Input Summary")
        st.dataframe(pd.DataFrame({
            "Feature": [
                "Loan Amount", "Annual Income", "DTI", "FICO",
                "Term", "Emp. Length", "Revolving Util.",
                "Regime", "Stress Prob.",
            ],
            "Value": [
                f"${loan_amnt:,}", f"${annual_inc:,}", f"{dti:.1f}%", str(fico),
                f"{term} months", f"{emp_length} yrs", f"{revol_util:.0f}%",
                "Stress 🔴" if scenario_vals.get("regime", 0) == 1
                else "Expansion 🟢",
                f"{scenario_vals.get('p_stress', 0):.0%}",
            ],
        }), use_container_width=True, hide_index=True)

# ── TAB 2: Macro Context ──────────────────────────────────────────────────────
with tab2:
    st.subheader("Macroeconomic Context — All 10 Variables")
    st.caption(
        "Comparison of the active scenario against the long-run Baseline "
        "(2007–2018 averages)."
    )
    macro_rows = []
    for col in ALL_MACRO_COLS:
        val  = scenario_vals.get(col)
        base = STATIC_SCENARIOS["📊  Baseline"].get(col)
        if val is not None:
            diff  = round(float(val) - float(base), 2) if base else "—"
            arrow = ("↑" if isinstance(diff, float) and diff > 0
                     else ("↓" if isinstance(diff, float) and diff < 0 else "—"))
            macro_rows.append({
                "Indicator":     MACRO_LABELS.get(col, col),
                "This scenario": round(float(val), 2),
                "Baseline":      round(float(base), 2) if base else "—",
                "vs Baseline":   f"{arrow} {abs(diff)}" if isinstance(diff, float) else "—",
            })
    st.dataframe(
        pd.DataFrame(macro_rows),
        use_container_width=True,
        hide_index=True
    )

    if scenario_mode == "🕐  Historical date replay" and not hist_df.empty:
        st.subheader("Historical Macro Series (2007–2018)")
        col_to_plot = st.selectbox(
            "Select indicator to plot:",
            [MACRO_LABELS.get(c, c) for c in ALL_MACRO_COLS]
        )
        raw_col = [c for c in ALL_MACRO_COLS
                   if MACRO_LABELS.get(c, c) == col_to_plot]
        if raw_col and raw_col[0] in hist_df.columns:
            fig2, ax2 = plt.subplots(figsize=(10, 3))
            ax2.plot(hist_df.index, hist_df[raw_col[0]],
                     color="#2E86AB", linewidth=1.5)
            ax2.set_title(col_to_plot, fontsize=11)
            ax2.set_xlabel("Month"); ax2.grid(True, alpha=0.3)
            step = max(1, len(hist_df) // 12)
            ax2.set_xticks(range(0, len(hist_df), step))
            ax2.set_xticklabels(
                [hist_df.index[i] for i in range(0, len(hist_df), step)],
                rotation=45, fontsize=8
            )
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close()

# ── TAB 3: Recourse Analysis (DiCE counterfactuals) ───────────────────────────
with tab3:
    st.subheader("🔄 Counterfactual Recourse Analysis")
    st.markdown(
        """
        **What would need to change for this borrower to reach a lower-risk outcome?**

        This tool generates *actionable recourse scenarios* using
        [DiCE](https://github.com/interpretml/DiCE) (Diverse Counterfactual
        Explanations, Mothilal et al., 2020). Given the borrower profile above,
        it identifies the minimum set of feature changes that would reduce the
        predicted default probability below a chosen target.

        **How to read this:** SHAP (Tab 1) explains *why* the model gave this
        prediction. Counterfactuals explain *what could change* the prediction.
        Together they provide diagnostic and actionable explainability.

        > These are model-based suggestions, not financial advice.
        > They reflect what the model responds to, not guaranteed real-world outcomes.
        """
    )

    if not st.session_state.get("scored"):
        st.info(
            "Score a borrower first using the **Score this borrower** button above, "
            "then return to this tab."
        )
    else:
        input_df = st.session_state["last_input_df"]
        pd_score = st.session_state["last_pred_prob"]

        col_a, col_b = st.columns([1, 2])
        with col_a:
            st.metric("Current Predicted PD", f"{pd_score:.1%}")
            threshold = st.slider(
                "Target: reduce PD below...",
                min_value=5, max_value=35, value=20, step=5,
                help="DiCE searches for feature changes that bring PD below this level."
            ) / 100.0
            n_cf = st.radio(
                "Number of recourse paths",
                options=[1, 2, 3], index=1, horizontal=True
            )

        with col_b:
            st.markdown(
                "**Actionability constraints applied:**\n"
                "- FICO can only *increase* (cannot worsen credit history)\n"
                "- DTI can only *decrease* (reduce existing debt)\n"
                "- Employment length can only *increase*\n"
                "- Delinquency records and public records are *fixed* (immutable)\n"
                "- Macroeconomic variables are *fixed* (not borrower-controllable)"
            )

        if pd_score <= threshold:
            st.success(
                f"This borrower's predicted PD ({pd_score:.1%}) is already at or "
                f"below the target ({threshold:.0%}). No recourse needed."
            )
        else:
            st.warning(
                f"Current PD: **{pd_score:.1%}** — above the target of "
                f"**{threshold:.0%}**. Generate recourse scenarios below."
            )

            if st.button("Generate Recourse Scenarios", type="primary"):
                with st.spinner(
                    "Running DiCE counterfactual search "
                    "(may take 20–40 seconds for large feature spaces)..."
                ):
                    try:
                        

                        # Cache the DiCE explainer in session state
                        if "dice_explainer" not in st.session_state:
                            with st.spinner("Building DiCE explainer..."):
                                dice_exp, _ = build_dice_explainer(
                                    model, X_train_cf, y_train_cf
                                )
                                st.session_state["dice_explainer"] = dice_exp
                        else:
                            dice_exp = st.session_state["dice_explainer"]

                        # Generate counterfactuals
                        cf_df, _ = generate_counterfactuals(
                            dice_exp,
                            input_df,
                            X_train_cf,
                            n_cf=n_cf,
                            desired_range=[0, threshold],
                        )

                        if cf_df is None or len(cf_df) == 0:
                            st.warning(
                                "DiCE could not find valid counterfactuals within "
                                "the actionability constraints for this profile. "
                                "Try raising the target threshold or adjusting "
                                "the borrower inputs."
                            )
                        else:
                            st.success(
                                f"Found **{len(cf_df)}** recourse path(s). "
                                "Each path shows the minimum changes needed to "
                                "reach the target PD."
                            )

                            for i, (_, row) in enumerate(cf_df.iterrows()):
                                tbl = cf_df.iloc[[i]]
                                cf_query = input_df.copy()
                                feat = row["Feature"]
                                val  = row["Counterfactual"]
                                if " + " in str(feat):
                                    feats = [f.strip() for f in feat.split(" + ")]
                                    vals  = [v.strip() for v in str(val).split(" / ")]
                                    for f, v in zip(feats, vals):
                                        if f in cf_query.columns:
                                            try:
                                                cf_query[f] = float(v)
                                            except (TypeError, ValueError):
                                                pass
                                elif feat in cf_query.columns:
                                    try:
                                        cf_query[feat] = float(val)
                                    except (TypeError, ValueError):
                                        cf_query[feat] = val
                                try:
                                    cf_prob     = model.predict_proba(cf_query)[:, 1][0]
                                    cf_prob_str = f"{cf_prob:.1%}"
                                    delta_str   = f"{cf_prob - pd_score:+.1%}"
                                except Exception:
                                    cf_prob_str = "N/A"
                                    delta_str   = ""

                                new_pd_str = row["New PD"] if "New PD" in cf_df.columns else cf_prob_str
                                pd_red_str = row["PD Reduction"] if "PD Reduction" in cf_df.columns else delta_str
                                with st.expander(
                                    f"Recourse Path {i+1}  ·  "
                                    f"PD after changes: {new_pd_str}  "
                                    f"({pd_red_str})",
                                    expanded=(i == 0)
                                ):
                                    st.dataframe(
                                        tbl[["Feature","Original Value","Counterfactual","New PD","PD Reduction","Direction","Reason"]],
                                        use_container_width=True,
                                        hide_index=True,
                                    )
                                    st.caption(
                                        "↑ = increase  ·  ↓ = decrease  ·  "
                                        "All changes respect actionability constraints.  "
                                        "These are model-based scenarios, not financial advice."
                                    )

                    except Exception as e:
                        st.error(f"Error: {type(e).__name__}: {e}")
                        st.info(
                            "Common causes: DiCE timeout on large feature spaces "
                            "(try raising the target threshold), or a feature "
                            "type mismatch. Check the terminal for the full error."
                        )

        # About section
        with st.expander("About this method", expanded=False):
            st.markdown(
                """
                **DiCE — Diverse Counterfactual Explanations**

                DiCE (Mothilal et al., 2020) generates *diverse* recourse paths —
                different combinations of feature changes that each achieve the
                target outcome — so a borrower can choose the path most feasible
                for their situation.

                **Why actionability constraints matter:**
                Without constraints, DiCE can find mathematically valid but
                practically meaningless recourse (e.g. "reduce FICO score from
                720 to 680"). The constraints here ensure all suggestions are
                directionally realistic at the time of a loan application.

                **Limitations:**
                - Some changes (e.g. improving FICO by 30 points) take months
                  to achieve in practice
                - Counterfactuals are generated independently and may not account
                  for correlations between features
                - Results reflect model behaviour, not real-world credit decisions

                **Reference:** Mothilal, R.K., Sharma, A., and Tan, C. (2020).
                Explaining machine learning classifiers through diverse counterfactual
                explanations. *Proceedings of the 2020 ACM FAccT Conference*,
                pp. 607–617.
                """
            )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Model: LightGBM Condition C (Borrower + 10 Macro + Regime)  |  "
    "Explainability: TreeSHAP (Lundberg & Lee, 2017) + DiCE (Mothilal et al., 2020)  |  "
    "Macro data: FRED (Federal Reserve Bank of St. Louis)  |  "
    "STAT0035 Dissertation, UCL 2025–2026"
)
