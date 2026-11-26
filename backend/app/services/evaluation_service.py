import os
import json
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    average_precision_score,
    precision_recall_curve,
)

from app.services.dataset_manager import DatasetManager, DatasetItem, CLASS_NAMES as DATASET_CLASS_NAMES
from app.models.source_aware import SourceAwareModel, CLASS_NAMES
from app.models.tfidf_baseline import get_tfidf_model
from app.models.sentence_bert import get_sentence_bert_model
from app.models.cross_encoder import get_cross_encoder_model


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> Optional[float]:
    """
    Computes Expected Calibration Error (ECE) using equal-width confidence bins in [0, 1].
    Returns None if inputs are empty.
    """
    if len(confidences) == 0:
        return None
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)
        if np.any(mask):
            bin_acc = float(np.mean(correct[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return round(float(ece), 4)


def verify_leakage_free(
    train_items: List[DatasetItem],
    val_items: List[DatasetItem],
    test_items: List[DatasetItem],
) -> Dict[str, Any]:
    """Verifies zero source_id overlap between train/val and held-out test splits."""
    train_sources = {it.source_id for it in train_items}
    val_sources = {it.source_id for it in val_items}
    test_sources = {it.source_id for it in test_items}
    train_test_overlap = len(train_sources & test_sources)
    val_test_overlap = len(val_sources & test_sources)
    return {
        "train_count": len(train_items),
        "val_count": len(val_items),
        "test_count": len(test_items),
        "train_test_source_overlap": train_test_overlap,
        "val_test_source_overlap": val_test_overlap,
        "is_leakage_free": (train_test_overlap == 0 and val_test_overlap == 0),
    }


def evaluate_source_aware_on_items(
    sa_model: SourceAwareModel,
    test_items: List[DatasetItem],
    leakage_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Runs real held-out evaluation of SourceAwareModel on `test_items`.
    Computes multiclass (macro/weighted) and binary reuse (ROC-AUC, PR-AUC, FPR, same-topic FPR, ECE)
    strictly from actual model predictions.
    """
    if not test_items:
        raise ValueError("Cannot evaluate on an empty test set.")

    y_true: List[int] = []
    y_pred: List[int] = []
    y_probs: List[List[float]] = []
    confidences: List[float] = []
    lang_pairs: List[str] = []
    transformations: List[str] = []

    for it in test_items:
        pred = sa_model.predict(it.text_1, it.text_2, it.language_1, it.language_2)
        y_true.append(int(it.label))
        y_pred.append(int(pred["predicted_label"]))
        probs_vec = [float(pred["class_probabilities"].get(c, 0.0)) for c in CLASS_NAMES]
        y_probs.append(probs_vec)
        confidences.append(float(pred["confidence"]))
        lang_pairs.append(f"{it.language_1}->{it.language_2}")
        transformations.append(it.transformation_type or "unknown")

    y_true_arr = np.array(y_true, dtype=int)
    y_pred_arr = np.array(y_pred, dtype=int)
    y_probs_arr = np.array(y_probs, dtype=float)
    conf_arr = np.array(confidences, dtype=float)

    # 1. Multiclass metrics
    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="macro", zero_division=0
    )
    weighted_prec, weighted_rec, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="weighted", zero_division=0
    )

    per_class_prf = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=list(range(7)), zero_division=0
    )
    per_class_summary: Dict[str, Dict[str, Any]] = {}
    class_distribution: Dict[str, int] = {}
    for i, c_name in enumerate(CLASS_NAMES):
        sup = int(per_class_prf[3][i])
        class_distribution[c_name] = sup
        per_class_summary[c_name] = {
            "precision": round(float(per_class_prf[0][i]), 4),
            "recall": round(float(per_class_prf[1][i]), 4),
            "f1_score": round(float(per_class_prf[2][i]), 4),
            "support": sup,
        }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(7)))

    # Multiclass OvR macro ROC-AUC (only over classes present in y_true)
    present_classes = sorted(set(y_true))
    multiclass_ovr_roc_auc: Optional[float] = None
    if len(present_classes) == 7:
        try:
            multiclass_ovr_roc_auc = round(
                float(roc_auc_score(y_true_arr, y_probs_arr, multi_class="ovr", average="macro")),
                4,
            )
        except Exception:
            multiclass_ovr_roc_auc = None

    # 2. Binary Reuse Evaluation: Classes 0-1 (Independent/Same Topic) vs Classes 2-6 (Reuse)
    y_bin_true = np.array([1 if y >= 2 else 0 for y in y_true_arr], dtype=int)
    y_bin_pred = np.array([1 if y >= 2 else 0 for y in y_pred_arr], dtype=int)
    # Calibrated reuse probability = sum of posterior probabilities for reuse classes (2..6)
    y_bin_scores = np.sum(y_probs_arr[:, 2:], axis=1)

    bin_acc = float(accuracy_score(y_bin_true, y_bin_pred))
    bin_prec, bin_rec, bin_f1, _ = precision_recall_fscore_support(
        y_bin_true, y_bin_pred, average="binary", zero_division=0
    )

    # False-positive rates
    neg_mask = y_bin_true == 0
    overall_fpr = float(np.mean(y_bin_pred[neg_mask] == 1)) if np.any(neg_mask) else 0.0
    same_topic_mask = y_true_arr == 1
    same_topic_fpr = (
        float(np.mean(y_bin_pred[same_topic_mask] == 1)) if np.any(same_topic_mask) else 0.0
    )

    # Binary ROC-AUC, PR-AUC, and curves
    roc_auc_val = 0.0
    pr_auc_val = 0.0
    roc_points: List[Dict[str, Any]] = []
    pr_points: List[Dict[str, Any]] = []

    if len(np.unique(y_bin_true)) == 2:
        roc_auc_val = float(roc_auc_score(y_bin_true, y_bin_scores))
        fpr_arr, tpr_arr, roc_thresh = roc_curve(y_bin_true, y_bin_scores)
        for fx, ty, th in zip(fpr_arr, tpr_arr, roc_thresh):
            roc_points.append({
                "x": round(float(fx), 4),
                "y": round(float(ty), 4),
                "threshold": round(float(th), 4) if np.isfinite(th) else 1.0,
            })

        pr_auc_val = float(average_precision_score(y_bin_true, y_bin_scores))
        prec_arr, rec_arr, pr_thresh = precision_recall_curve(y_bin_true, y_bin_scores)
        for idx, (rx, py) in enumerate(zip(rec_arr, prec_arr)):
            th = float(pr_thresh[idx]) if idx < len(pr_thresh) else 1.0
            pr_points.append({
                "x": round(float(rx), 4),
                "y": round(float(py), 4),
                "threshold": round(th, 4),
            })

    # 3. Calibration Error (ECE) on multiclass predictions
    correct_arr = (y_true_arr == y_pred_arr).astype(float)
    ece_val = compute_ece(conf_arr, correct_arr, n_bins=10)

    # 4. Per-language-pair metrics
    per_language_metrics: Dict[str, Dict[str, float]] = {}
    for lp in sorted(set(lang_pairs)):
        idx_lp = [i for i, v in enumerate(lang_pairs) if v == lp]
        yt_lp = y_true_arr[idx_lp]
        yp_lp = y_pred_arr[idx_lp]
        yb_t_lp = y_bin_true[idx_lp]
        yb_p_lp = y_bin_pred[idx_lp]
        _, _, mf1_lp, _ = precision_recall_fscore_support(yt_lp, yp_lp, average="macro", zero_division=0)
        _, _, bf1_lp, _ = precision_recall_fscore_support(yb_t_lp, yb_p_lp, average="binary", zero_division=0)
        per_language_metrics[lp] = {
            "count": float(len(idx_lp)),
            "accuracy": round(float(accuracy_score(yt_lp, yp_lp)), 4),
            "macro_f1": round(float(mf1_lp), 4),
            "binary_f1": round(float(bf1_lp), 4),
        }

    # 5. Per-transformation metrics
    per_transformation_metrics: Dict[str, Dict[str, float]] = {}
    for tr in sorted(set(transformations)):
        idx_tr = [i for i, v in enumerate(transformations) if v == tr]
        yt_tr = y_true_arr[idx_tr]
        yp_tr = y_pred_arr[idx_tr]
        _, _, mf1_tr, _ = precision_recall_fscore_support(yt_tr, yp_tr, average="macro", zero_division=0)
        per_transformation_metrics[tr] = {
            "count": float(len(idx_tr)),
            "accuracy": round(float(accuracy_score(yt_tr, yp_tr)), 4),
            "macro_f1": round(float(mf1_tr), 4),
        }

    limitations = []
    if len(test_items) < 50:
        limitations.append(
            f"Small held-out test sample size (N={len(test_items)}): per-class support ranges from "
            f"{min(class_distribution.values())} to {max(class_distribution.values())}, limiting statistical power."
        )
    limitations.append(
        "ROC-AUC and PR-AUC in the primary summary are computed on the binary reuse task "
        "(Classes 2-6 vs. Classes 0-1) using P(reuse) = sum_{c=2..6} P(c); multiclass OvR macro ROC-AUC is reported separately."
    )

    return {
        "model_name": "Source-Aware Multi-Class Classification Framework",
        "dataset_name": f"Held-Out Unseen Test Split (N={len(test_items)})",
        "evaluation_split": "Held-Out Unseen Test Split (Zero Source Leakage)",
        "sample_size": len(test_items),
        "class_distribution": class_distribution,
        "averaging_strategy": {
            "multiclass": "macro and weighted across 7 taxonomic classes",
            "binary_reuse": "Classes 2-6 (reuse) vs. Classes 0-1 (independent / same-topic)",
            "roc_pr_score": "calibrated posterior P(reuse) = sum(P(c) for c in 2..6)",
        },
        "leakage_verification": leakage_info or {},
        "multi_class_metrics": {
            "accuracy": round(acc, 4),
            "macro_precision": round(float(macro_prec), 4),
            "macro_recall": round(float(macro_rec), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "ovr_macro_roc_auc": multiclass_ovr_roc_auc,
        },
        "binary_reuse_metrics": {
            "accuracy": round(bin_acc, 4),
            "precision": round(float(bin_prec), 4),
            "recall": round(float(bin_rec), 4),
            "f1_score": round(float(bin_f1), 4),
            "roc_auc": round(roc_auc_val, 4),
            "pr_auc": round(pr_auc_val, 4),
            "false_positive_rate": round(overall_fpr, 4),
            "same_topic_false_positive_rate": round(same_topic_fpr, 4),
        },
        "calibration": {
            "ece_10_bins": ece_val,
        },
        "per_class_metrics": per_class_summary,
        "confusion_matrix": cm.tolist(),
        "roc_curve": roc_points,
        "pr_curve": pr_points,
        "per_language_metrics": per_language_metrics,
        "per_transformation_metrics": per_transformation_metrics,
        "limitations": limitations,
    }


def evaluate_baseline_model_on_items(
    model_key: str,
    test_items: List[DatasetItem],
    leakage_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluates binary baseline models ('tfidf', 'sentence_bert', 'cross_encoder')
    on the held-out test split (Classes 2-6 vs. Classes 0-1).
    """
    if not test_items:
        raise ValueError("Cannot evaluate on an empty test set.")

    if model_key == "tfidf":
        model = get_tfidf_model()
        display_name = "TF-IDF Lexical Baseline"
    elif model_key in ("sentence_bert", "sbert"):
        model = get_sentence_bert_model()
        display_name = "Multilingual Sentence-BERT"
    elif model_key in ("cross_encoder", "crossencoder"):
        model = get_cross_encoder_model()
        display_name = "Joint Cross-Encoder"
    else:
        raise ValueError(f"Unsupported model key: {model_key}")

    y_bin_true: List[int] = []
    y_bin_pred: List[int] = []
    y_scores: List[float] = []
    y_true_raw: List[int] = []
    confidences: List[float] = []

    for it in test_items:
        pred = model.predict_pair(it.text_1, it.text_2)
        y_true_raw.append(int(it.label))
        y_bin_true.append(1 if it.label >= 2 else 0)
        y_bin_pred.append(1 if pred["is_flagged"] else 0)
        y_scores.append(float(pred["similarity_score"]))
        confidences.append(float(pred["confidence"]))

    yt = np.array(y_bin_true, dtype=int)
    yp = np.array(y_bin_pred, dtype=int)
    ys = np.array(y_scores, dtype=float)
    yt_raw = np.array(y_true_raw, dtype=int)

    acc = float(accuracy_score(yt, yp))
    prec, rec, f1, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
    neg_mask = yt == 0
    overall_fpr = float(np.mean(yp[neg_mask] == 1)) if np.any(neg_mask) else 0.0
    same_topic_mask = yt_raw == 1
    same_topic_fpr = float(np.mean(yp[same_topic_mask] == 1)) if np.any(same_topic_mask) else 0.0

    roc_auc_val = float(roc_auc_score(yt, ys)) if len(np.unique(yt)) == 2 else 0.0
    pr_auc_val = float(average_precision_score(yt, ys)) if len(np.unique(yt)) == 2 else 0.0

    roc_points = []
    pr_points = []
    if len(np.unique(yt)) == 2:
        fpr_arr, tpr_arr, roc_th = roc_curve(yt, ys)
        for fx, ty, th in zip(fpr_arr, tpr_arr, roc_th):
            roc_points.append({
                "x": round(float(fx), 4),
                "y": round(float(ty), 4),
                "threshold": round(float(th), 4) if np.isfinite(th) else 1.0,
            })
        prec_arr, rec_arr, pr_th = precision_recall_curve(yt, ys)
        for idx, (rx, py) in enumerate(zip(rec_arr, prec_arr)):
            th = float(pr_th[idx]) if idx < len(pr_th) else 1.0
            pr_points.append({"x": round(float(rx), 4), "y": round(float(py), 4), "threshold": round(th, 4)})

    cm_bin = confusion_matrix(yt, yp, labels=[0, 1])
    ece_val = compute_ece(np.array(confidences, dtype=float), (yt == yp).astype(float), n_bins=10)

    return {
        "model_name": display_name,
        "dataset_name": f"Held-Out Unseen Test Split (N={len(test_items)})",
        "sample_size": len(test_items),
        "leakage_verification": leakage_info or {},
        "binary_reuse_metrics": {
            "accuracy": round(acc, 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(roc_auc_val, 4),
            "pr_auc": round(pr_auc_val, 4),
            "false_positive_rate": round(overall_fpr, 4),
            "same_topic_false_positive_rate": round(same_topic_fpr, 4),
        },
        "calibration": {"ece_10_bins": ece_val},
        "confusion_matrix_binary": cm_bin.tolist(),
        "roc_curve": roc_points,
        "pr_curve": pr_points,
        "limitations": [
            f"Binary reuse evaluation only (Classes 2-6 vs 0-1) on N={len(test_items)} held-out test samples."
        ],
    }
