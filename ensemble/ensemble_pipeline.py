"""Shared utilities for Phase 3 ensemble blending, threshold tuning, and submission validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

EPS = 1e-6


def _load_and_validate(path: str | Path, expected_len: int, label: str) -> np.ndarray:
    """Load a 1-D float64 probability array and validate its shape, finiteness, and [0, 1] range."""
    arr = np.asarray(np.load(path), dtype=np.float64).reshape(-1)
    assert arr.shape == (expected_len,), f"Expected {label} shape ({expected_len},), got {arr.shape}"
    assert np.isfinite(arr).all(), f"Non-finite values in {path}"
    assert (arr >= 0.0).all() and (arr <= 1.0).all(), f"{label} out of [0, 1] in {path}"
    return arr


def load_model_predictions(
    oof_path: str | Path,
    test_path: str | Path,
    n_train: int = 699_960,
    n_test: int = 299_984,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate OOF and test probability arrays as float64."""
    return (
        _load_and_validate(oof_path, n_train, "OOF"),
        _load_and_validate(test_path, n_test, "test"),
    )


def evaluate_binary_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    """Compute AUPRC, ROC-AUC, F1@0.50, optimal F1 threshold, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_proba = np.asarray(y_proba, dtype=np.float64)

    auprc = float(average_precision_score(y_true, y_proba))
    roc_auc = float(roc_auc_score(y_true, y_proba))
    f1_at_050 = float(f1_score(y_true, (y_proba >= 0.50).astype(np.int32), zero_division=0))

    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    denom = precision[:-1] + recall[:-1]
    f1_curve = np.where(denom > 0.0, 2.0 * precision[:-1] * recall[:-1] / denom, 0.0)
    best_idx = int(np.argmax(f1_curve))

    best_threshold = float(thresholds[best_idx])
    best_f1 = float(f1_curve[best_idx])
    best_precision = float(precision[best_idx])
    best_recall = float(recall[best_idx])

    y_pred = (y_proba >= best_threshold).astype(np.int32)
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_true, y_pred).ravel()]

    return {
        "auprc": auprc,
        "roc_auc": roc_auc,
        "f1_at_050": f1_at_050,
        "best_f1": best_f1,
        "best_threshold": best_threshold,
        "precision_at_best_f1": best_precision,
        "recall_at_best_f1": best_recall,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _safe_logit(arr: np.ndarray) -> np.ndarray:
    """Compute clipped log-odds to avoid +/-inf at 0 and 1."""
    return logit(np.clip(arr, EPS, 1.0 - EPS))


def _rank_normalize(arr: np.ndarray) -> np.ndarray:
    """Convert predictions to uniform (0, 1) percentile ranks."""
    return (rankdata(arr, method="average") - 0.5) / len(arr)


def _transform_pair(p_lgbm: np.ndarray, p_nn: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Transform a pair of probability arrays into the blending space for `method`."""
    if method == "linear":
        return p_lgbm, p_nn
    if method == "logit":
        return _safe_logit(p_lgbm), _safe_logit(p_nn)
    if method == "rank":
        return _rank_normalize(p_lgbm), _rank_normalize(p_nn)
    raise ValueError(f"Unsupported blending method: {method}")


def _combine_transformed(a: np.ndarray, b: np.ndarray, w_lgbm: float, method: str) -> np.ndarray:
    """Combine pre-transformed arrays with weight `w_lgbm` and map back to [0, 1]."""
    raw = w_lgbm * a + (1.0 - w_lgbm) * b
    return expit(raw) if method == "logit" else np.clip(raw, 0.0, 1.0)


def blend_predictions(
    p_lgbm: np.ndarray,
    p_nn: np.ndarray,
    w_lgbm: float,
    method: str = "linear",
) -> np.ndarray:
    """Blend LightGBM and Neural Network predictions using linear, logit, or rank averaging."""
    a, b = _transform_pair(p_lgbm, p_nn, method)
    return _combine_transformed(a, b, w_lgbm, method)


def _search_best_weight(
    a: np.ndarray,
    b: np.ndarray,
    y_true: np.ndarray,
    weights: np.ndarray,
    method: str,
) -> tuple[float, float, list[dict[str, Any]]]:
    """Grid-search `weights` to maximize AUC-ROC; returns (best_w, best_score, rows)."""
    best_w, best_score = 1.0, -1.0
    rows: list[dict[str, Any]] = []
    for w in weights:
        wf = float(w)
        score = float(roc_auc_score(y_true, _combine_transformed(a, b, wf, method)))
        rows.append({"method": method, "w_lgbm": wf, "oof_roc_auc": score})
        if score > best_score:
            best_score, best_w = score, wf
    return best_w, best_score, rows


def optimize_blend_cv(
    oof_lgbm: np.ndarray,
    oof_nn: np.ndarray,
    test_lgbm: np.ndarray,
    test_nn: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    methods: tuple[str, ...] = ("linear", "logit", "rank"),
    nested_steps: int = 41,
    global_steps: int = 101,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Evaluate linear, logit, and rank blending with nested 5-fold CV and global OOF AUC-ROC grid."""
    y_true = np.asarray(y_true, dtype=np.int32)
    folds = np.asarray(folds, dtype=np.int32)
    unique_folds = np.sort(np.unique(folds))
    base_lgbm_roc_auc = float(roc_auc_score(y_true, oof_lgbm))

    nested_weights = np.linspace(0.0, 1.0, nested_steps)
    global_weights = np.linspace(0.0, 1.0, global_steps)

    summary_rows: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    candidates: dict[str, dict[str, Any]] = {}

    for method in methods:
        a_oof, b_oof = _transform_pair(oof_lgbm, oof_nn, method)

        # Nested 5-fold CV: tune weight on 4 training folds, score on held-out fold
        nested_oof = np.zeros_like(oof_lgbm, dtype=np.float64)
        fold_best_weights: list[float] = []
        for f in unique_folds:
            tr_mask = folds != f
            va_mask = ~tr_mask
            best_f_w, _, _ = _search_best_weight(a_oof[tr_mask], b_oof[tr_mask], y_true[tr_mask], nested_weights, method)
            fold_best_weights.append(best_f_w)
            nested_oof[va_mask] = _combine_transformed(a_oof[va_mask], b_oof[va_mask], best_f_w, method)

        nested_cv_roc_auc = float(roc_auc_score(y_true, nested_oof))

        # Global OOF grid search
        best_w, _, method_grid_rows = _search_best_weight(a_oof, b_oof, y_true, global_weights, method)
        grid_rows.extend(method_grid_rows)

        oof_blend = _combine_transformed(a_oof, b_oof, best_w, method)
        metrics = evaluate_binary_metrics(y_true, oof_blend)

        summary_rows.append(
            {
                "Method": method,
                "Optimal_w_LGBM": best_w,
                "Optimal_w_NN": round(1.0 - best_w, 4),
                "Nested_CV_ROC_AUC": nested_cv_roc_auc,
                "OOF_ROC_AUC": metrics["roc_auc"],
                "Delta_vs_LGBM": metrics["roc_auc"] - base_lgbm_roc_auc,
                "OOF_AUPRC": metrics["auprc"],
                "F1_at_0.50": metrics["f1_at_050"],
                "Best_F1": metrics["best_f1"],
                "Best_Threshold": metrics["best_threshold"],
                "Precision": metrics["precision_at_best_f1"],
                "Recall": metrics["recall_at_best_f1"],
            }
        )
        candidates[method] = {
            "method": method,
            "optimal_w_lgbm": best_w,
            "optimal_w_nn": round(1.0 - best_w, 4),
            "fold_best_weights": fold_best_weights,
            "nested_cv_roc_auc": nested_cv_roc_auc,
            "oof_blend": oof_blend,
            "nested_oof": nested_oof,
            "metrics": metrics,
        }

    summary_df = pd.DataFrame(summary_rows).sort_values("OOF_ROC_AUC", ascending=False).reset_index(drop=True)
    grid_df = pd.DataFrame(grid_rows)

    top_method = str(summary_df.loc[0, "Method"])
    winner = candidates[top_method]

    # Guardrail: fall back to pure LightGBM if no blend improves OOF AUC-ROC
    if winner["metrics"]["roc_auc"] <= base_lgbm_roc_auc:
        best = {
            "method": "lgbm_fallback",
            "optimal_w_lgbm": 1.0,
            "optimal_w_nn": 0.0,
            "fold_best_weights": [1.0] * len(unique_folds),
            "nested_cv_roc_auc": base_lgbm_roc_auc,
            "oof_blend": oof_lgbm.copy(),
            "test_blend": test_lgbm.copy(),
            "metrics": evaluate_binary_metrics(y_true, oof_lgbm),
        }
    else:
        best = {
            **winner,
            "test_blend": blend_predictions(test_lgbm, test_nn, winner["optimal_w_lgbm"], method=top_method),
        }

    return summary_df, grid_df, best


def sweep_f1_thresholds(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    low: float = 0.10,
    high: float = 0.90,
    steps: int = 81,
) -> pd.DataFrame:
    """Evaluate precision, recall, and F1-Score over a uniform threshold grid."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_proba = np.asarray(y_proba, dtype=np.float64)
    thresholds = np.linspace(low, high, steps)
    rows = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(np.int32)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append({"threshold": float(t), "precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn})
    return pd.DataFrame(rows)


def compute_prediction_correlation(p_a: np.ndarray, p_b: np.ndarray) -> dict[str, float]:
    """Return Pearson and Spearman correlations between two prediction arrays."""
    return {
        "pearson_r": float(pearsonr(p_a, p_b).statistic),
        "spearman_rho": float(spearmanr(p_a, p_b).statistic),
    }
