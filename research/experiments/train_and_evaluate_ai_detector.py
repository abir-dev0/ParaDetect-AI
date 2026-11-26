import os
import sys
import json
import time
import numpy as np
import joblib
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import PredefinedSplit
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    brier_score_loss, roc_curve, precision_recall_curve
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.models.ai_detector.features import extract_stylometric_features, FEATURE_NAMES
from app.models.sentence_bert import get_sentence_bert_model

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items

def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(labels)
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (probs >= bin_lower) & (probs < bin_upper) if i < n_bins - 1 else (probs >= bin_lower) & (probs <= bin_upper)
        bin_count = np.sum(in_bin)
        if bin_count > 0:
            bin_acc = np.mean(labels[in_bin])
            bin_conf = np.mean(probs[in_bin])
            ece += (bin_count / total) * abs(bin_acc - bin_conf)
    return float(ece)

def bootstrap_confidence_interval(y_true: np.ndarray, y_pred: np.ndarray, metric_fn, n_bootstraps: int = 500, ci: float = 0.95) -> Tuple[float, float]:
    rng = np.random.RandomState(42)
    scores = []
    n = len(y_true)
    for _ in range(n_bootstraps):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(metric_fn(y_true[idx], y_pred[idx]))
    if not scores:
        return (0.0, 0.0)
    lower = float(np.percentile(scores, (1.0 - ci) / 2.0 * 100))
    upper = float(np.percentile(scores, (1.0 + ci) / 2.0 * 100))
    return (round(lower, 4), round(upper, 4))

def evaluate_predictions(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.50, latency_ms: float = 0.0) -> Dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    acc = float(accuracy_score(labels, preds))
    prec = float(precision_score(labels, preds, zero_division=0))
    rec = float(recall_score(labels, preds, zero_division=0))
    f1 = float(f1_score(labels, preds, zero_division=0))
    brier = float(brier_score_loss(labels, probs))
    ece = compute_ece(probs, labels)

    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    fpr = float(fp / max(1, fp + tn))

    try:
        roc_auc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else None
    except Exception:
        roc_auc = None

    try:
        pr_auc = float(average_precision_score(labels, probs)) if len(np.unique(labels)) > 1 else None
    except Exception:
        pr_auc = None

    acc_ci = bootstrap_confidence_interval(labels, preds, accuracy_score)
    f1_ci = bootstrap_confidence_interval(labels, preds, f1_score)

    return {
        "accuracy": round(acc, 4),
        "accuracy_ci_95": acc_ci,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "f1_ci_95": f1_ci,
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "false_positive_rate": round(fpr, 4),
        "ece_10_bins": round(ece, 4),
        "brier_score": round(brier, 4),
        "decision_threshold": round(threshold, 3),
        "latency_ms_per_sample": round(latency_ms, 2),
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        }
    }

def find_best_threshold(probs_val: np.ndarray, y_val: np.ndarray) -> float:
    best_t = 0.50
    best_f1 = 0.0
    for t in np.linspace(0.20, 0.80, 61):
        f = f1_score(y_val, (probs_val >= t).astype(int), zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_t = float(t)
    return best_t

def main():
    data_dir = os.path.join(PROJECT_ROOT, "datasets", "ai_detection")
    results_dir = os.path.join(PROJECT_ROOT, "research", "results")
    figures_dir = os.path.join(PROJECT_ROOT, "research", "figures")
    model_save_dir = os.path.join(BACKEND_DIR, "app", "cache", "ai_detector")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(model_save_dir, exist_ok=True)

    print("[*] Loading dataset splits (N=643 total)...")
    train_items = load_jsonl(os.path.join(data_dir, "train.jsonl"))
    val_items = load_jsonl(os.path.join(data_dir, "val.jsonl"))
    test_items = load_jsonl(os.path.join(data_dir, "test.jsonl"))
    print(f"    Train: {len(train_items)}, Val: {len(val_items)}, Test: {len(test_items)}")

    # 1. Feature Extraction
    print("[*] Extracting stylometric features (Model B)...")
    t0 = time.time()
    X_train_styl = np.array([extract_stylometric_features(it["text"]) for it in train_items])
    X_val_styl = np.array([extract_stylometric_features(it["text"]) for it in val_items])
    X_test_styl = np.array([extract_stylometric_features(it["text"]) for it in test_items])
    styl_latency = ((time.time() - t0) / (len(train_items) + len(val_items) + len(test_items))) * 1000.0

    y_train = np.array([it["label"] for it in train_items], dtype=int)
    y_val = np.array([it["label"] for it in val_items], dtype=int)
    y_test = np.array([it["label"] for it in test_items], dtype=int)

    # 2. Embedding Extraction
    print("[*] Extracting dense multilingual sentence embeddings (Model C)...")
    sbert = get_sentence_bert_model()
    t0 = time.time()
    X_train_emb = sbert.encode([it["text"] for it in train_items])
    X_val_emb = sbert.encode([it["text"] for it in val_items])
    X_test_emb = sbert.encode([it["text"] for it in test_items])
    emb_latency = ((time.time() - t0) / (len(train_items) + len(val_items) + len(test_items))) * 1000.0

    # Setup PredefinedSplit for exact Train/Val separation: Train is -1, Val is 0
    test_fold = np.concatenate([np.full(len(X_train_styl), -1), np.zeros(len(X_val_styl), dtype=int)])
    ps = PredefinedSplit(test_fold)
    X_comb_styl = np.vstack([X_train_styl, X_val_styl])
    X_comb_emb = np.vstack([X_train_emb, X_val_emb])
    y_comb = np.concatenate([y_train, y_val])

    # 3. Model B: Training on Train & Post-Hoc Calibration on Val
    print("[*] Training and Calibrating Random Forest (PredefinedSplit on Validation)...")
    base_rf = RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_split=4, random_state=42, class_weight="balanced")

    # Compare Sigmoid vs Isotonic on Val set
    cal_rf_sig = CalibratedClassifierCV(estimator=base_rf, method="sigmoid", cv=ps)
    cal_rf_sig.fit(X_comb_styl, y_comb)
    val_probs_sig = cal_rf_sig.predict_proba(X_val_styl)[:, 1]
    brier_sig = brier_score_loss(y_val, val_probs_sig)

    cal_rf_iso = CalibratedClassifierCV(estimator=base_rf, method="isotonic", cv=ps)
    cal_rf_iso.fit(X_comb_styl, y_comb)
    val_probs_iso = cal_rf_iso.predict_proba(X_val_styl)[:, 1]
    brier_iso = brier_score_loss(y_val, val_probs_iso)

    chosen_cal_rf = cal_rf_iso if brier_iso < brier_sig else cal_rf_sig
    cal_method_b = "isotonic" if brier_iso < brier_sig else "sigmoid"
    print(f"    Validation Brier: Sigmoid={round(brier_sig, 4)}, Isotonic={round(brier_iso, 4)} -> Selected: {cal_method_b}")

    joblib.dump({"classifier": chosen_cal_rf, "feature_names": FEATURE_NAMES, "calibration_method": cal_method_b},
                os.path.join(model_save_dir, "traditional_ml_detector.joblib"))

    # 4. Model C: Training on Train & Post-Hoc Calibration on Val
    print("[*] Training and Calibrating Transformer Logistic Regression Head (PredefinedSplit on Validation)...")
    base_lr = LogisticRegression(C=1.0, max_iter=300, random_state=42, class_weight="balanced")

    cal_lr_sig = CalibratedClassifierCV(estimator=base_lr, method="sigmoid", cv=ps)
    cal_lr_sig.fit(X_comb_emb, y_comb)
    val_probs_c_sig = cal_lr_sig.predict_proba(X_val_emb)[:, 1]
    brier_c_sig = brier_score_loss(y_val, val_probs_c_sig)

    cal_lr_iso = CalibratedClassifierCV(estimator=base_lr, method="isotonic", cv=ps)
    cal_lr_iso.fit(X_comb_emb, y_comb)
    val_probs_c_iso = cal_lr_iso.predict_proba(X_val_emb)[:, 1]
    brier_c_iso = brier_score_loss(y_val, val_probs_c_iso)

    chosen_cal_lr = cal_lr_iso if brier_c_iso < brier_c_sig else cal_lr_sig
    cal_method_c = "isotonic" if brier_c_iso < brier_c_sig else "sigmoid"
    print(f"    Transformer Head Validation Brier: Sigmoid={round(brier_c_sig, 4)}, Isotonic={round(brier_c_iso, 4)} -> Selected: {cal_method_c}")

    joblib.dump({"classifier": chosen_cal_lr, "calibration_method": cal_method_c},
                os.path.join(model_save_dir, "transformer_head_detector.joblib"))

    # 5. Threshold Selection on Validation Set Only
    val_probs_b = chosen_cal_rf.predict_proba(X_val_styl)[:, 1]
    val_probs_c = chosen_cal_lr.predict_proba(X_val_emb)[:, 1]
    val_probs_ens = 0.50 * val_probs_b + 0.50 * val_probs_c

    tau_b = find_best_threshold(val_probs_b, y_val)
    tau_c = find_best_threshold(val_probs_c, y_val)
    tau_ens = find_best_threshold(val_probs_ens, y_val)
    print(f"[+] Optimal Validation Thresholds: Model B tau*={tau_b:.2f}, Model C tau*={tau_c:.2f}, Ensemble tau*={tau_ens:.2f}")

    # 6. Evaluation strictly on Unseen Held-out Test Set (N=158)
    print("\n[*] Evaluating on Held-out Test Set (N=158)...")
    
    # Model A: Heuristic baseline
    probs_a = []
    for it in test_items:
        f = extract_stylometric_features(it["text"])
        b = float(f[0])
        ttr = float(f[6])
        score = 0.50
        if b < 0.25: score += 0.20
        elif b > 0.55: score -= 0.15
        if ttr < 0.45: score += 0.10
        probs_a.append(max(0.05, min(0.95, score)))
    probs_a = np.array(probs_a)

    probs_b = chosen_cal_rf.predict_proba(X_test_styl)[:, 1]
    probs_c = chosen_cal_lr.predict_proba(X_test_emb)[:, 1]
    probs_ens = 0.50 * probs_b + 0.50 * probs_c

    res_a = evaluate_predictions(probs_a, y_test, threshold=0.50, latency_ms=styl_latency)
    res_b = evaluate_predictions(probs_b, y_test, threshold=tau_b, latency_ms=styl_latency)
    res_c = evaluate_predictions(probs_c, y_test, threshold=tau_c, latency_ms=emb_latency)
    res_ens = evaluate_predictions(probs_ens, y_test, threshold=tau_ens, latency_ms=styl_latency + emb_latency)

    print("\n================ BENCHMARK RESULTS (TEST SET N=158) ================")
    print(f"Model A (Heuristic):      Acc={res_a['accuracy']} (95% CI {res_a['accuracy_ci_95']}), F1={res_a['f1_score']}, FPR={res_a['false_positive_rate']}, ECE={res_a['ece_10_bins']}")
    print(f"Model B (Traditional ML): Acc={res_b['accuracy']} (95% CI {res_b['accuracy_ci_95']}), F1={res_b['f1_score']}, FPR={res_b['false_positive_rate']}, ECE={res_b['ece_10_bins']}")
    print(f"Model C (Transformer):    Acc={res_c['accuracy']} (95% CI {res_c['accuracy_ci_95']}), F1={res_c['f1_score']}, FPR={res_c['false_positive_rate']}, ECE={res_c['ece_10_bins']}")
    print(f"Ensemble (B + C):         Acc={res_ens['accuracy']} (95% CI {res_ens['accuracy_ci_95']}), F1={res_ens['f1_score']}, FPR={res_ens['false_positive_rate']}, ECE={res_ens['ece_10_bins']}")

    # 7. Sliced evaluations (Separate French vs English)
    langs = np.array([it["language"] for it in test_items])
    per_language = {}
    for lang in ["en", "fr"]:
        idx = np.where(langs == lang)[0]
        if len(idx) > 0:
            per_language[lang] = {
                "sample_count": len(idx),
                "model_b_traditional_ml": evaluate_predictions(probs_b[idx], y_test[idx], threshold=tau_b),
                "model_c_transformer": evaluate_predictions(probs_c[idx], y_test[idx], threshold=tau_c),
                "model_ensemble": evaluate_predictions(probs_ens[idx], y_test[idx], threshold=tau_ens)
            }
            print(f" -> Language [{lang.upper()}] (N={len(idx)}): Ensemble Acc={per_language[lang]['model_ensemble']['accuracy']}, F1={per_language[lang]['model_ensemble']['f1_score']}")

    # 8. Curves & Visualization
    fpr_b, tpr_b, _ = roc_curve(y_test, probs_b)
    fpr_c, tpr_c, _ = roc_curve(y_test, probs_c)
    fpr_ens, tpr_ens, _ = roc_curve(y_test, probs_ens)

    prec_b, rec_b, _ = precision_recall_curve(y_test, probs_b)
    prec_c, rec_c, _ = precision_recall_curve(y_test, probs_c)
    prec_ens, rec_ens, _ = precision_recall_curve(y_test, probs_ens)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(fpr_b, tpr_b, label=f'Model B ML (AUC = {res_b["roc_auc"]})', color='#3b82f6')
    ax1.plot(fpr_c, tpr_c, label=f'Model C Transformer (AUC = {res_c["roc_auc"]})', color='#8b5cf6')
    ax1.plot(fpr_ens, tpr_ens, label=f'Ensemble (AUC = {res_ens["roc_auc"]})', color='#10b981', linewidth=2)
    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax1.set_title('Courbe ROC (Jeu de Test N=158)')
    ax1.set_xlabel('Taux de Faux Positifs (FPR)')
    ax1.set_ylabel('Taux de Vrais Positifs (TPR)')
    ax1.legend(loc='lower right')

    ax2.plot(rec_b, prec_b, label=f'Model B ML (PR-AUC = {res_b["pr_auc"]})', color='#3b82f6')
    ax2.plot(rec_c, prec_c, label=f'Model C Transformer (PR-AUC = {res_c["pr_auc"]})', color='#8b5cf6')
    ax2.plot(rec_ens, prec_ens, label=f'Ensemble (PR-AUC = {res_ens["pr_auc"]})', color='#10b981', linewidth=2)
    ax2.set_title('Courbe Précision-Rappel (Jeu de Test N=158)')
    ax2.set_xlabel('Rappel (Recall)')
    ax2.set_ylabel('Précision (Precision)')
    ax2.legend(loc='lower left')

    plt.tight_layout()
    fig_path = os.path.join(figures_dir, "ai_detection_roc_pr_curves_n158.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"[+] Saved ROC/PR curves to: {fig_path}")

    # 9. Save JSON Report
    report = {
        "dataset_name": "HC3_WikiFR_Academic_Expanded_Corpus",
        "total_corpus_samples": len(train_items) + len(val_items) + len(test_items),
        "train_samples": len(train_items),
        "val_samples": len(val_items),
        "test_samples": len(test_items),
        "test_class_distribution": {
            "human_label_0": int(np.sum(y_test == 0)),
            "ai_label_1": int(np.sum(y_test == 1))
        },
        "calibration_protocol": {
            "method_model_b": cal_method_b,
            "method_model_c": cal_method_c,
            "fitted_on": "validation_set_prefit",
            "threshold_selection": "tuned_on_validation_f1"
        },
        "model_a_heuristic": res_a,
        "model_b_traditional_ml": res_b,
        "model_c_transformer": res_c,
        "model_ensemble": res_ens,
        "sliced_evaluation_by_language": per_language
    }

    report_path = os.path.join(results_dir, "ai_detection_evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[+] Saved evaluation report to: {report_path}")

if __name__ == "__main__":
    main()
