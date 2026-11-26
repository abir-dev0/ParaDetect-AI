import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)

# Ensure backend app is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "backend")))
from app.services.dataset_manager import DatasetManager, CLASS_NAMES
from app.models.sentence_bert import SentenceBertModel
from app.models.tfidf_baseline import TfidfBaselineModel

def main():
    manager = DatasetManager()
    val_items = manager.load_jsonl(os.path.join(manager.custom_dir, "val.jsonl"))
    test_items = manager.load_jsonl(os.path.join(manager.custom_dir, "test.jsonl"))

    print(f"[*] Loaded val: {len(val_items)}, test: {len(test_items)} pairs.")

    # 1. Initialize Sentence-BERT
    sbert = SentenceBertModel()
    print(f"[+] S-BERT Model loaded: {sbert.is_loaded} (Device: {sbert.device})")

    # 2. Calibrate Threshold strictly on Validation Set
    val_pairs = [(item.text_1, item.text_2, item.label) for item in val_items]
    calib = sbert.calibrate_threshold(val_pairs, threshold_range=(0.40, 0.85), steps=45)
    print("\n[+] Validation Optimal Threshold Calibration:")
    print(json.dumps(calib, indent=2))

    # 3. Evaluate S-BERT on Test Set
    test_sims = []
    test_targets = []
    test_preds = []
    per_class_results = {CLASS_NAMES[i]: {"total": 0, "detected_as_reuse": 0} for i in range(7)}

    for item in test_items:
        sim = sbert.compute_similarity(item.text_1, item.text_2)
        binary_target = 1 if item.label >= 2 else 0
        binary_pred = 1 if sim >= sbert.threshold else 0

        test_sims.append(sim)
        test_targets.append(binary_target)
        test_preds.append(binary_pred)

        c_name = CLASS_NAMES[item.label]
        per_class_results[c_name]["total"] += 1
        if binary_pred == 1:
            per_class_results[c_name]["detected_as_reuse"] += 1

    test_targets = np.array(test_targets)
    test_sims = np.array(test_sims)
    test_preds = np.array(test_preds)

    acc = float(accuracy_score(test_targets, test_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(test_targets, test_preds, average="binary", zero_division=0)
    try:
        auc = float(roc_auc_score(test_targets, test_sims))
    except Exception:
        auc = 0.5

    cm = confusion_matrix(test_targets, test_preds)
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    for c_name, data in per_class_results.items():
        data["detection_rate"] = round(data["detected_as_reuse"] / max(1, data["total"]), 3)

    sbert_eval = {
        "model_name": "Sentence-BERT (paraphrase-multilingual-MiniLM-L12-v2)",
        "is_pretrained_loaded": sbert.is_loaded,
        "embedding_dim": sbert.embedding_dim,
        "optimal_threshold": sbert.threshold,
        "validation_calibrated_f1": calib["f1_score"],
        "test_metrics": {
            "accuracy": round(acc, 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(auc, 4),
            "false_positive_rate": round(fpr, 4),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)
        },
        "per_class_empirical_detection": per_class_results
    }

    print("\n[+] S-BERT Test Split Evaluation:")
    print(json.dumps(sbert_eval, indent=2))

    # 4. Save Evaluation Report
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    figures_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    json_path = os.path.join(results_dir, "sbert_evaluation_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sbert_eval, f, indent=2)
    print(f"[+] Saved evaluation report to: {json_path}")

    # 5. Load TF-IDF report for Head-to-Head Comparison
    tfidf_report_path = os.path.join(results_dir, "tfidf_evaluation_report.json")
    tfidf_metrics = {}
    if os.path.exists(tfidf_report_path):
        with open(tfidf_report_path, "r", encoding="utf-8") as f:
            tfidf_metrics = json.load(f)

    # 6. Plot S-BERT ROC Curve
    fpr_curve, tpr_curve, _ = roc_curve(test_targets, test_sims)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr_curve, tpr_curve, color="#2563eb", lw=2.5, label=f"Sentence-BERT (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], color="#94a3b8", lw=1.5, linestyle="--", label="Random Classifier")
    plt.scatter([fpr], [rec], color="#dc2626", s=80, zorder=5, label=f"Operating Point (τ*={sbert.threshold:.2f})")
    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate", fontsize=11)
    plt.title("ROC Curve: Multilingual Sentence-BERT", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    fig1_path = os.path.join(figures_dir, "sbert_roc_curve.png")
    plt.savefig(fig1_path, dpi=300)
    plt.close()

    # 7. Plot Head-to-Head Comparison: TF-IDF vs Sentence-BERT
    if tfidf_metrics:
        tf_m = tfidf_metrics.get("test_metrics", {})
        sb_m = sbert_eval.get("test_metrics", {})

        metrics_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
        tf_scores = [tf_m.get("accuracy", 0), tf_m.get("precision", 0), tf_m.get("recall", 0), tf_m.get("f1_score", 0), tf_m.get("roc_auc", 0)]
        sb_scores = [sb_m.get("accuracy", 0), sb_m.get("precision", 0), sb_m.get("recall", 0), sb_m.get("f1_score", 0), sb_m.get("roc_auc", 0)]

        x = np.arange(len(metrics_names))
        width = 0.35

        plt.figure(figsize=(9, 5))
        plt.bar(x - width/2, tf_scores, width, label="Model 1: TF-IDF Baseline", color="#94a3b8")
        plt.bar(x + width/2, sb_scores, width, label="Model 2: Sentence-BERT", color="#2563eb")

        plt.ylabel("Score [0.0 - 1.0]", fontsize=11)
        plt.title("Head-to-Head Comparison: TF-IDF vs Sentence-BERT on Test Split", fontsize=12, fontweight="bold")
        plt.xticks(x, metrics_names, fontsize=10)
        plt.ylim([0.0, 1.1])
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, axis="y", linestyle=":", alpha=0.6)
        plt.tight_layout()
        fig2_path = os.path.join(figures_dir, "comparison_tfidf_vs_sbert.png")
        plt.savefig(fig2_path, dpi=300)
        plt.close()
        print(f"[+] Saved comparison plot to: {fig2_path}")

if __name__ == "__main__":
    main()
