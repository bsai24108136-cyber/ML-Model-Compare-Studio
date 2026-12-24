"""Splitting, training, scoring, cross-validation and model insights."""

from __future__ import annotations

import math
import time
import traceback
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error, precision_score, r2_score,
    recall_score, roc_auc_score, root_mean_squared_error,
)
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, KFold, StratifiedKFold, TimeSeriesSplit,
    cross_val_score, learning_curve, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from . import RANDOM_STATE
from .data import DataError, parse_dates
from .models import SPECS_BY_KEY, unwrap
from .preprocess import build_preprocessor, infer_feature_roles, pretty_feature_name

CV_MAX_ROWS = 20_000
LC_MAX_ROWS = 5_000
MAX_CLASSES = 100


@dataclass
class Config:
    target: str
    task: str                      # "classification" | "regression"
    date_col: str | None
    group_col: str | None
    drop_cols: list[str]
    speed: str                     # "quick" | "full"
    quick_rows: int
    models: list[str]


@dataclass
class Prepared:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    groups_train: np.ndarray | None
    features: list[str]
    roles: dict
    label_encoder: LabelEncoder | None
    class_names: list[str]
    split_method: str
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def class_balance_warning(counts: pd.Series) -> str | None:
    if len(counts) < 2:
        return None
    share = counts / counts.sum()
    ratio = counts.max() / max(counts.min(), 1)
    if share.min() < 0.10 or ratio > 10:
        rare = share.idxmin()
        return (
            f"The classes are very unbalanced: the smallest class ('{rare}') is only "
            f"{share.min():.1%} of the rows (largest-to-smallest ratio {ratio:.0f}:1). "
            "Accuracy can look high just by always guessing the biggest class, so models "
            "are ranked by macro F1, which treats every class equally."
        )
    return None


def prepare_data(df: pd.DataFrame, cfg: Config) -> Prepared:
    notes: list[str] = []
    warns: list[str] = []
    data = df.copy()

    # --- target -------------------------------------------------------------
    n0 = len(data)
    data = data[data[cfg.target].notna()]
    if len(data) < n0:
        notes.append(f"Removed {n0 - len(data):,} row(s) where the target '{cfg.target}' was empty.")

    if cfg.task == "regression":
        y_num = pd.to_numeric(data[cfg.target], errors="coerce")
        bad = y_num.isna().mean()
        if bad > 0.1:
            raise DataError(
                f"The target '{cfg.target}' is not numeric ({bad:.0%} of values are not numbers), "
                "so regression is not possible. Choose classification instead."
            )
        if bad > 0:
            notes.append(f"Removed {int(y_num.isna().sum()):,} row(s) whose target value was not a number.")
        data = data[y_num.notna()]
        data[cfg.target] = y_num[y_num.notna()].astype(float)
    else:
        y = data[cfg.target]
        if pd.api.types.is_numeric_dtype(y) and np.all(np.mod(y.to_numpy(dtype=float), 1) == 0):
            y = y.astype("int64")
        data[cfg.target] = y.astype(str)
        n_classes = data[cfg.target].nunique()
        if n_classes > MAX_CLASSES:
            raise DataError(
                f"The target '{cfg.target}' has {n_classes:,} different values, which is too many "
                "classes. If it is a number, choose regression instead."
            )
        counts = data[cfg.target].value_counts()
        rare = counts[counts < 3]
        if len(rare):
            data = data[~data[cfg.target].isin(rare.index)]
            notes.append(
                f"Removed {len(rare)} class(es) with fewer than 3 rows ({int(rare.sum())} row(s)), "
                "because a model cannot learn or be tested on them."
            )
        if data[cfg.target].nunique() < 2:
            raise DataError("The target has fewer than 2 classes with enough rows, so there is nothing to predict.")

    if len(data) < 20:
        raise DataError("Fewer than 20 usable rows are left after cleaning the target.")

    # --- quick mode sample -------------------------------------------------
    if cfg.speed == "quick" and len(data) > cfg.quick_rows:
        strat = None
        if cfg.task == "classification" and data[cfg.target].value_counts().min() >= 2:
            strat = data[cfg.target]
        data, _ = train_test_split(data, train_size=cfg.quick_rows, stratify=strat, random_state=RANDOM_STATE)
        notes.append(f"Quick mode: using a random sample of {cfg.quick_rows:,} rows.")

    # --- features ----------------------------------------------------------
    features = [c for c in data.columns
                if c != cfg.target and c not in cfg.drop_cols and c != cfg.group_col]
    if cfg.group_col and cfg.group_col not in cfg.drop_cols:
        notes.append(f"The group column '{cfg.group_col}' is used only for splitting, not as an input.")
    if not features:
        raise DataError("No input columns are left. Remove fewer columns.")

    # --- split ---------------------------------------------------------------
    groups = None
    if cfg.group_col:
        groups = data[cfg.group_col].astype(str).to_numpy()

    if cfg.date_col:
        dates = parse_dates(data[cfg.date_col])
        if dates.notna().mean() < 0.8:
            raise DataError(f"The column '{cfg.date_col}' could not be read as dates for most rows.")
        if dates.isna().any():
            notes.append(f"Removed {int(dates.isna().sum()):,} row(s) with no valid date.")
        keep = dates.notna().to_numpy()
        data, dates = data[keep], dates[keep]
        if groups is not None:
            groups = groups[keep]
        order = np.argsort(dates.to_numpy(), kind="mergesort")
        data = data.iloc[order]
        if groups is not None:
            groups = groups[order]
        n_test = math.ceil(0.2 * len(data))
        train_idx = np.arange(len(data) - n_test)
        test_idx = np.arange(len(data) - n_test, len(data))
        split_method = f"by time: the oldest 80% of rows (by '{cfg.date_col}') for training, the newest 20% for testing"
        if groups is not None:
            overlap = np.isin(groups[test_idx], np.unique(groups[train_idx]))
            if (~overlap).sum() >= 0.3 * len(test_idx):
                test_idx = test_idx[~overlap]
                split_method += f"; test rows whose '{cfg.group_col}' also appears in training were removed"
            else:
                warns.append(
                    f"Most groups in '{cfg.group_col}' appear both before and after the time cut, "
                    "so the test set shares groups with training. Results may look a little better than reality."
                )
    elif groups is not None:
        if len(np.unique(groups)) < 2:
            raise DataError(f"The group column '{cfg.group_col}' has only one group, so it cannot be used to split.")
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
        train_idx, test_idx = next(gss.split(data, groups=groups))
        split_method = (f"by group: each '{cfg.group_col}' is entirely in training or entirely in testing "
                        f"({len(test_idx) / len(data):.0%} of rows in testing)")
    else:
        strat = None
        if cfg.task == "classification" and data[cfg.target].value_counts().min() >= 2:
            strat = data[cfg.target]
        train_idx, test_idx = train_test_split(
            np.arange(len(data)), test_size=0.2, stratify=strat, random_state=RANDOM_STATE)
        split_method = "random: 80% of rows for training, 20% for testing" + (
            " (keeping class proportions the same)" if strat is not None else "")

    train, test = data.iloc[train_idx], data.iloc[test_idx]
    groups_train = groups[train_idx] if groups is not None else None

    # --- encode target --------------------------------------------------------
    le = None
    class_names: list[str] = []
    if cfg.task == "classification":
        le = LabelEncoder().fit(train[cfg.target])
        unseen = ~test[cfg.target].isin(le.classes_)
        if unseen.any():
            test = test[~unseen.to_numpy()]
            notes.append(f"Removed {int(unseen.sum())} test row(s) whose class never appears in the training data.")
        if len(le.classes_) < 2:
            raise DataError("The training data contains only one class after splitting, so models cannot learn.")
        y_train = le.transform(train[cfg.target])
        y_test = le.transform(test[cfg.target])
        class_names = [str(c) for c in le.classes_]
        w = class_balance_warning(train[cfg.target].value_counts())
        if w:
            warns.append(w)
    else:
        y_train = train[cfg.target].to_numpy(dtype=float)
        y_test = test[cfg.target].to_numpy(dtype=float)

    if len(test) < 5 or len(train) < 10:
        raise DataError("Not enough rows for a training and a test set after splitting.")

    X_train = train[features].reset_index(drop=True)
    X_test = test[features].reset_index(drop=True)
    roles = infer_feature_roles(X_train)
    unused = [c for c in features if not any(c in v for v in roles.values())]
    if unused:
        notes.append(f"Ignored {len(unused)} column(s) that are empty in the training data: {', '.join(unused[:10])}.")
    if not any(roles.values()):
        raise DataError("None of the remaining input columns can be used.")

    notes.append(f"Training rows: {len(X_train):,}. Test rows: {len(X_test):,}.")
    return Prepared(X_train, X_test, y_train, y_test, groups_train, features, roles, le,
                    class_names, split_method, notes, warns)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def get_scores(est, X, n_classes: int):
    """Probability-like scores: shape (n,) for binary, (n, k) for multiclass."""
    scores = None
    if hasattr(est, "predict_proba"):
        try:
            scores = est.predict_proba(X)
        except Exception:  # noqa: BLE001
            scores = None
    if scores is None and hasattr(est, "decision_function"):
        try:
            scores = est.decision_function(X)
        except Exception:  # noqa: BLE001
            scores = None
    if scores is None:
        return None
    scores = np.asarray(scores, dtype=float)
    if n_classes == 2:
        return scores[:, 1] if scores.ndim == 2 else scores
    return scores if scores.ndim == 2 and scores.shape[1] == n_classes else None


def roc_auc(y, scores, n_classes: int) -> float:
    if scores is None:
        return float("nan")
    try:
        if n_classes == 2:
            return float(roc_auc_score(y, scores))
        aucs = [roc_auc_score(y == k, scores[:, k]) for k in range(n_classes) if 0 < (y == k).sum() < len(y)]
        return float(np.mean(aucs)) if aucs else float("nan")
    except Exception:  # noqa: BLE001
        return float("nan")


def classification_metrics(y, pred, scores, n_classes) -> dict:
    return {
        "F1 (macro)": f1_score(y, pred, average="macro", zero_division=0),
        "F1 (weighted)": f1_score(y, pred, average="weighted", zero_division=0),
        "Accuracy": accuracy_score(y, pred),
        "Precision (macro)": precision_score(y, pred, average="macro", zero_division=0),
        "Precision (weighted)": precision_score(y, pred, average="weighted", zero_division=0),
        "Recall (macro)": recall_score(y, pred, average="macro", zero_division=0),
        "Recall (weighted)": recall_score(y, pred, average="weighted", zero_division=0),
        "ROC-AUC": roc_auc(y, scores, n_classes),
    }


def regression_metrics(y, pred) -> dict:
    return {
        "RMSE": root_mean_squared_error(y, pred),
        "MAE": mean_absolute_error(y, pred),
        "R²": r2_score(y, pred),
    }


PRIMARY = {"classification": ("F1 (macro)", False), "regression": ("RMSE", True)}  # (metric, lower_is_better)


def baseline_metrics(prep: Prepared, task: str) -> dict:
    if task == "classification":
        majority = np.bincount(prep.y_train).argmax()
        pred = np.full_like(prep.y_test, majority)
        return classification_metrics(prep.y_test, pred, None, len(prep.class_names))
    pred = np.full_like(prep.y_test, prep.y_train.mean(), dtype=float)
    return regression_metrics(prep.y_test, pred)


# --------------------------------------------------------------------------- #
# Cross-validation helpers (respect date / group split)
# --------------------------------------------------------------------------- #
def make_cv(cfg: Config, y, groups, n_splits: int = 5):
    if cfg.date_col:
        return TimeSeriesSplit(n_splits=n_splits), None
    if groups is not None:
        k = min(n_splits, len(np.unique(groups)))
        return (GroupKFold(n_splits=k), groups) if k >= 2 else (None, None)
    if cfg.task == "classification":
        k = min(n_splits, int(np.bincount(y).min()))
        if k >= 2:
            return StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE), None
    return KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE), None


def subsample_idx(n: int, max_rows: int | None, keep_order: bool) -> np.ndarray:
    if max_rows is None or n <= max_rows:
        return np.arange(n)
    idx = np.random.default_rng(RANDOM_STATE).choice(n, max_rows, replace=False)
    return np.sort(idx) if keep_order else idx


# --------------------------------------------------------------------------- #
# Main experiment
# --------------------------------------------------------------------------- #
def _short_error(exc: Exception) -> str:
    msg = str(exc).strip().splitlines()
    first = msg[0] if msg else ""
    return f"{type(exc).__name__}: {first[:300]}"


def run_experiment(df: pd.DataFrame, cfg: Config, progress: Callable[[float, str], None],
                   on_event: Callable[[dict], None] | None = None) -> dict:
    """Train every selected model. ``on_event`` (optional) receives a dict per model:
    {"type": "start"|"done"|"failed", "key", "name", ...}."""
    emit = on_event or (lambda e: None)
    warnings.filterwarnings("ignore")
    prep = prepare_data(df, cfg)
    task = cfg.task
    n_classes = len(prep.class_names)
    metric, lower_better = PRIMARY[task]
    scoring = "f1_macro" if task == "classification" else "neg_root_mean_squared_error"

    progress(0.0, "Preparing data (filling missing values, encoding text and dates)...")
    pre = build_preprocessor(prep.roles, task, n_classes)
    Xtr = pre.fit_transform(prep.X_train, prep.y_train)
    Xte = pre.transform(prep.X_test)
    feature_names = [pretty_feature_name(n) for n in pre.get_feature_names_out()]

    specs = [SPECS_BY_KEY[k] for k in cfg.models]
    n_steps = len(specs) + 7  # + 5 CV models + 2 insight steps
    rows, preds, scores_store, failures = [], {}, {}, []
    best = {"value": None, "key": None, "model": None}

    for i, spec in enumerate(specs):
        name = spec.name(task)
        progress(i / n_steps, f"Training {name} ({i + 1} of {len(specs)})...")
        emit({"type": "start", "key": spec.key, "name": name})
        ok, why = spec.available()
        if not ok:
            failures.append({"Model": name, "Reason": why})
            emit({"type": "failed", "key": spec.key, "name": name, "reason": why})
            continue
        idx = subsample_idx(len(Xtr), spec.max_rows, keep_order=bool(cfg.date_col))
        try:
            est = spec.build(task, n_classes)
            t0 = time.perf_counter()
            est.fit(Xtr[idx], prep.y_train[idx])
            fit_time = time.perf_counter() - t0
            pred = est.predict(Xte)
            if task == "classification":
                pred = np.asarray(pred).astype(int)
                sc = get_scores(est, Xte, n_classes)
                m = classification_metrics(prep.y_test, pred, sc, n_classes)
                scores_store[spec.key] = sc
            else:
                pred = np.asarray(pred, dtype=float).ravel()
                if not np.all(np.isfinite(pred)):
                    raise ValueError("The model produced invalid (infinite or missing) predictions.")
                m = regression_metrics(prep.y_test, pred)
        except Exception as exc:  # noqa: BLE001
            failures.append({"Model": name, "Reason": _short_error(exc), "detail": traceback.format_exc(limit=3)})
            emit({"type": "failed", "key": spec.key, "name": name, "reason": _short_error(exc)})
            continue
        sampled = len(idx) < len(Xtr)
        rows.append({
            "key": spec.key, "Model": name, **m, "Train time (s)": fit_time,
            "Rows used": len(idx),
            "Trained on": f"sample of {len(idx):,} rows" if sampled else f"all {len(idx):,} rows",
        })
        preds[spec.key] = pred
        emit({"type": "done", "key": spec.key, "name": name, "score": float(m[metric]),
              "metric": metric, "time": fit_time, "sampled": sampled})
        v = m[metric]
        better = best["value"] is None or (v < best["value"] if lower_better else v > best["value"])
        if not np.isnan(v) and better:
            best.update(value=v, key=spec.key, model=est)

    if not rows:
        return {"prep": prep, "config": cfg, "table": pd.DataFrame(), "failures": failures,
                "best_key": None, "feature_names": feature_names}

    table = pd.DataFrame(rows).sort_values(metric, ascending=lower_better, na_position="last").reset_index(drop=True)
    table.insert(0, "Rank", np.arange(1, len(table) + 1))
    best_key = table.loc[0, "key"]
    if best["key"] != best_key:  # NaN edge cases: refit nothing, just trust the table order
        best_key = best["key"] or best_key
    best_spec = SPECS_BY_KEY[best_key]

    # --- cross-validation for the top 5 -------------------------------------
    cv_results = {}
    cv_note = ""
    top = table.head(5)
    for j, row in enumerate(top.itertuples()):
        spec = SPECS_BY_KEY[row.key]
        progress((len(specs) + j) / n_steps, f"Cross-validating {row.Model} ({j + 1} of {len(top)})...")
        cap = min(CV_MAX_ROWS, spec.max_rows or CV_MAX_ROWS)
        idx = subsample_idx(len(prep.X_train), cap, keep_order=bool(cfg.date_col))
        y_s = prep.y_train[idx]
        g_s = prep.groups_train[idx] if prep.groups_train is not None else None
        cv, cv_groups = make_cv(cfg, y_s, g_s)
        if cv is None:
            cv_note = "Cross-validation was skipped: not enough groups."
            break
        pipe = Pipeline([("preprocess", clone(pre)), ("model", spec.build(task, n_classes))])
        try:
            s = cross_val_score(pipe, prep.X_train.iloc[idx], y_s, groups=cv_groups, cv=cv,
                                scoring=scoring, error_score=np.nan, n_jobs=-1)
            if task == "regression":
                s = -s
            cv_results[row.Model] = {"scores": s, "rows": len(idx), "method": type(cv).__name__}
        except Exception as exc:  # noqa: BLE001
            cv_results[row.Model] = {"scores": np.array([]), "rows": len(idx), "error": _short_error(exc)}

    # --- insights for the best model ----------------------------------------
    best_model = best["model"]
    full_pipeline = Pipeline([("preprocess", pre), ("model", best_model)])

    progress((len(specs) + 5) / n_steps, f"Measuring feature importance for {best_spec.name(task)}...")
    importance = feature_importance(best_model, feature_names, full_pipeline, prep, scoring)

    progress((len(specs) + 6) / n_steps, f"Building learning curve for {best_spec.name(task)}...")
    lc = None
    try:
        cap = min(LC_MAX_ROWS, best_spec.max_rows or LC_MAX_ROWS)
        idx = subsample_idx(len(prep.X_train), cap, keep_order=bool(cfg.date_col))
        y_s = prep.y_train[idx]
        g_s = prep.groups_train[idx] if prep.groups_train is not None else None
        cv, cv_groups = make_cv(cfg, y_s, g_s, n_splits=3)
        if cv is not None:
            pipe = Pipeline([("preprocess", clone(pre)), ("model", best_spec.build(task, n_classes))])
            sizes, tr, va = learning_curve(
                pipe, prep.X_train.iloc[idx], y_s, groups=cv_groups, cv=cv, scoring=scoring,
                train_sizes=np.linspace(0.25, 1.0, 4), error_score=np.nan, n_jobs=-1,
                shuffle=not cfg.date_col, random_state=RANDOM_STATE)
            if task == "regression":
                tr, va = -tr, -va
            lc = {"sizes": sizes, "train": tr, "valid": va, "rows": len(idx)}
    except Exception as exc:  # noqa: BLE001
        lc = {"error": _short_error(exc)}

    progress(1.0, "Done.")
    return {
        "prep": prep, "config": cfg, "table": table, "failures": failures,
        "best_key": best_key, "best_pipeline": full_pipeline, "preds": preds,
        "scores": scores_store, "cv": cv_results, "cv_note": cv_note,
        "importance": importance, "learning_curve": lc, "feature_names": feature_names,
        "baseline": baseline_metrics(prep, task), "metric": metric, "lower_better": lower_better,
    }


def feature_importance(model, feature_names, full_pipeline, prep: Prepared, scoring) -> dict:
    core = unwrap(model)
    values = None
    if hasattr(core, "feature_importances_"):
        values = np.asarray(core.feature_importances_, dtype=float)
        kind = "built-in importance (how much each feature helped the model's splits)"
    elif hasattr(core, "coef_"):
        coef = np.asarray(core.coef_, dtype=float)
        values = np.abs(coef).mean(axis=0) if coef.ndim == 2 else np.abs(coef)
        kind = "size of the model's coefficients (on scaled features)"
    if values is not None and len(values) == len(feature_names):
        s = pd.Series(values, index=feature_names).sort_values(ascending=False)
        return {"values": s.head(20), "kind": kind}
    try:
        n = len(prep.X_test)
        idx = np.random.default_rng(RANDOM_STATE).choice(n, min(n, 2000), replace=False)
        r = permutation_importance(full_pipeline, prep.X_test.iloc[idx], prep.y_test[idx],
                                   scoring=scoring, n_repeats=5, random_state=RANDOM_STATE)
        s = pd.Series(r.importances_mean, index=prep.X_test.columns).sort_values(ascending=False)
        return {"values": s.head(20),
                "kind": "permutation importance (how much the test score drops when a column is shuffled)"}
    except Exception as exc:  # noqa: BLE001
        return {"error": _short_error(exc)}
