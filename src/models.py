# src/models.py
# ─────────────────────────────────────────────────────────────────────────────
# Model architectures + Bayesian hyperparameter optimisation (Optuna).
#
# Five models:
#   1. Logistic Regression   — interpretable regulatory baseline
#   2. Random Forest         — bagging ensemble comparator
#   3. XGBoost               — primary gradient-boosted tree model
#   4. LightGBM              — faster gradient-boosted tree model
#   5. MLP                   — shallow neural network reference
#
# Optuna (TPE sampler) is used to tune XGBoost and LightGBM.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import joblib
from pathlib import Path

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.neural_network  import MLPClassifier
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.metrics         import roc_auc_score

import xgboost  as xgb
import lightgbm as lgb

import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Model factory functions  (sensible defaults — tune via Optuna before final run)
# ─────────────────────────────────────────────────────────────────────────────

def get_logistic(C: float = 0.1, random_state: int = 42) -> Pipeline:
    """
    L2-regularised logistic regression wrapped in a StandardScaler pipeline.
    Remains the industry-standard interpretable baseline and is required for
    regulatory comparison under Basel III / SR 11-7.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=C,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=random_state,
        )),
    ])


def get_random_forest(random_state: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=50,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    )


def get_xgboost(scale_pos_weight: float = 4.0, random_state: int = 42):
    """
    scale_pos_weight = (# negative samples) / (# positive samples).
    Set automatically in main.py based on training data.
    """
    return xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        gamma=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=random_state,
        n_jobs=-1,
        verbosity=0,
    )


def get_lightgbm(random_state: int = 42):
    return lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        is_unbalance=True,     # LightGBM's built-in imbalance handling
        n_jobs=-1,
        random_state=random_state,
        verbose=-1,
    )


def get_mlp(random_state: int = 42) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            learning_rate_init=0.001,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=random_state,
        )),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Generic train function
# ─────────────────────────────────────────────────────────────────────────────

def train_model(model, X_train, y_train, X_val=None, y_val=None):
    """
    Train a model.  XGBoost and LightGBM accept an eval_set for early stopping
    when X_val / y_val are provided.
    """
    name = type(model).__name__

    if name == "XGBClassifier" and X_val is not None:
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=100,
        )
    elif name == "LGBMClassifier" and X_val is not None:
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=100),
            ],
        )
    else:
        model.fit(X_train, y_train)

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Bayesian hyperparameter optimisation  (Optuna TPE)
# ─────────────────────────────────────────────────────────────────────────────

def optimise_xgboost(
    X_train, y_train,
    X_val,   y_val,
    n_trials:     int = 50,
    random_state: int = 42,
) -> dict:
    """
    Run n_trials of Bayesian optimisation for XGBoost.
    Returns the best hyperparameter dict.
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        raise ImportError("Install optuna: pip install optuna")

    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 50),
            "gamma":            trial.suggest_float("gamma", 0.0, 5.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 10.0),
            "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 5.0),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.0, 5.0),
            "eval_metric":       "auc",
            "verbosity":         0,
            "random_state":      random_state,
            "n_jobs":           -1,
        }
        m = xgb.XGBClassifier(**params)
        m.fit(X_train, y_train, verbose=False)
        return roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nBest XGBoost AUC  : {study.best_value:.4f}")
    print(f"Best XGBoost params: {study.best_params}")
    return study.best_params


def optimise_lightgbm(
    X_train, y_train,
    X_val,   y_val,
    n_trials:     int = 50,
    random_state: int = 42,
) -> dict:
    """
    Run n_trials of Bayesian optimisation for LightGBM.
    Returns the best hyperparameter dict.
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        raise ImportError("Install optuna: pip install optuna")

    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves":       trial.suggest_int("num_leaves", 20, 150),
            "max_depth":        trial.suggest_int("max_depth", 3, 12),
            "min_child_samples":trial.suggest_int("min_child_samples", 20, 200),
            "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 5.0),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.0, 5.0),
            "is_unbalance":     True,
            "n_jobs":          -1,
            "random_state":     random_state,
            "verbose":         -1,
        }
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(30, verbose=False),
                lgb.log_evaluation(-1),
            ],
        )
        return roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nBest LightGBM AUC  : {study.best_value:.4f}")
    print(f"Best LightGBM params: {study.best_params}")
    return study.best_params


# ─────────────────────────────────────────────────────────────────────────────
# Persistence helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_model(model, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved → {path}")


def load_model(path: str):
    return joblib.load(path)
