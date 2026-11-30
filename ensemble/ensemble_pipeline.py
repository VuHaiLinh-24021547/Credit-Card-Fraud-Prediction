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


def load_model_predictions(
    oof_path: str | Path,
    test_path: str | Path,
    n_train: int = 699_960,
    n_test: int = 299_984,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate OOF and test probability arrays as float64."""
    oof = np.asarray(np.load(oof_path), dtype=np.float64).reshape(-1)
    test = np.asarray(np.load(test_path), dtype=np.float64).reshape(-1)

    assert oof.shape == (n_train,), f"Expected OOF shape ({n_train},), got {oof.shape}"
    assert test.shape == (n_test,), f"Expected test shape ({n_test},), got {test.shape}"
    assert np.isfinite(oof).all(), f"Non-finite values in {oof_path}"
    assert np.isfinite(test).all(), f"Non-finite values in {test_path}"
    assert (oof >= 0.0).all() and (oof <= 1.0).all(), f"OOF out of [0, 1] in {oof_path}"
    assert (test >= 0.0).all() and (test <= 1.0).all(), f"Test out of [0, 1] in {test_path}"
    return oof, test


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


def _rank_normalize(arr: np.ndarray) -> np.ndarray:
    """Convert predictions to uniform (0, 1) percentile ranks."""
    return (rankdata(arr, method="average") - 0.5) / len(arr)


def blend_predictions(
    p_lgbm: np.ndarray,
    p_nn: np.ndarray,
    w_lgbm: float,
    method: str = "linear",
) -> np.ndarray:
    """Blend LightGBM and Neural Network predictions using linear, logit, or rank averaging."""
    w_nn = 1.0 - w_lgbm
    if method == "linear":
        return np.clip(w_lgbm * p_lgbm + w_nn * p_nn, 0.0, 1.0)
    if method == "logit":
        z_lgbm = logit(np.clip(p_lgbm, EPS, 1.0 - EPS))
        z_nn = logit(np.clip(p_nn, EPS, 1.0 - EPS))
        return expit(w_lgbm * z_lgbm + w_nn * z_nn)
    if method == "rank":
        r_lgbm = _rank_normalize(p_lgbm)
        r_nn = _rank_normalize(p_nn)
        return np.clip(w_lgbm * r_lgbm + w_nn * r_nn, 0.0, 1.0)
    raise ValueError(f"Unsupported blending method: {method}")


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
    """Evaluate linear, logit, and rank blending with nested 5-fold CV and global OOF grid."""
    y_true = np.asarray(y_true, dtype=np.int32)
    folds = np.asarray(folds, dtype=np.int32)
    unique_folds = np.sort(np.unique(folds))
    base_lgbm_auprc = float(average_precision_score(y_true, oof_lgbm))

    # Precompute transformed arrays once for fast grid search
    oof_z_lgbm = logit(np.clip(oof_lgbm, EPS, 1.0 - EPS))
    oof_z_nn = logit(np.clip(oof_nn, EPS, 1.0 - EPS))
    oof_r_lgbm = _rank_normalize(oof_lgbm)
    oof_r_nn = _rank_normalize(oof_nn)

    nested_weights = np.linspace(0.0, 1.0, nested_steps)
    global_weights = np.linspace(0.0, 1.0, global_steps)

    summary_rows: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    candidates: dict[str, dict[str, Any]] = {}

    for method in methods:
        if method == "linear":
            a_oof, b_oof = oof_lgbm, oof_nn
        elif method == "logit":
            a_oof, b_oof = oof_z_lgbm, oof_z_nn
        elif method == "rank":
            a_oof, b_oof = oof_r_lgbm, oof_r_nn
        else:
            raise ValueError(f"Unsupported blending method: {method}")

        def _combine(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
            raw = w * a + (1.0 - w) * b
            return expit(raw) if method == "logit" else raw

        # Nested 5-fold CV: tune weight on 4 training folds, score on held-out fold
        nested_oof = np.zeros_like(oof_lgbm, dtype=np.float64)
        fold_best_weights: list[float] = []
        for f in unique_folds:
            tr_mask = folds != f
            va_mask = folds == f
            best_f_w = 1.0
            best_f_score = -1.0
            for w in nested_weights:
                score = float(average_precision_score(y_true[tr_mask], _combine(a_oof[tr_mask], b_oof[tr_mask], w)))
                if score > best_f_score:
                    best_f_score = score
                    best_f_w = float(w)
            fold_best_weights.append(best_f_w)
            nested_oof[va_mask] = _combine(a_oof[va_mask], b_oof[va_mask], best_f_w)

        nested_cv_auprc = float(average_precision_score(y_true, nested_oof))

        # Global OOF grid search (101 points)
        best_w = 1.0
        best_oof_auprc = -1.0
        for w in global_weights:
            score = float(average_precision_score(y_true, _combine(a_oof, b_oof, float(w))))
            grid_rows.append({"method": method, "w_lgbm": float(w), "oof_auprc": score})
            if score > best_oof_auprc:
                best_oof_auprc = score
                best_w = float(w)

        oof_blend = blend_predictions(oof_lgbm, oof_nn, best_w, method=method)
        metrics = evaluate_binary_metrics(y_true, oof_blend)

        summary_rows.append(
            {
                "Method": method,
                "Optimal_w_LGBM": best_w,
                "Optimal_w_NN": round(1.0 - best_w, 4),
                "Nested_CV_AUPRC": nested_cv_auprc,
                "OOF_AUPRC": metrics["auprc"],
                "Delta_vs_LGBM": metrics["auprc"] - base_lgbm_auprc,
                "ROC_AUC": metrics["roc_auc"],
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
            "nested_cv_auprc": nested_cv_auprc,
            "oof_blend": oof_blend,
            "nested_oof": nested_oof,
            "metrics": metrics,
        }

    summary_df = pd.DataFrame(summary_rows).sort_values("OOF_AUPRC", ascending=False).reset_index(drop=True)
    grid_df = pd.DataFrame(grid_rows)

    top_method = str(summary_df.loc[0, "Method"])
    winner = candidates[top_method]

    # Guardrail: fall back to pure LightGBM if no blend improves OOF AUPRC
    if winner["metrics"]["auprc"] <= base_lgbm_auprc:
        fallback_metrics = evaluate_binary_metrics(y_true, oof_lgbm)
        best = {
            "method": "lgbm_fallback",
            "optimal_w_lgbm": 1.0,
            "optimal_w_nn": 0.0,
            "fold_best_weights": [1.0] * len(unique_folds),
            "nested_cv_auprc": base_lgbm_auprc,
            "oof_blend": oof_lgbm.copy(),
            "test_blend": test_lgbm.copy(),
            "metrics": fallback_metrics,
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
