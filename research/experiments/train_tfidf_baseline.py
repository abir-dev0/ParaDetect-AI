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
from app.models.tfidf_baseline import TfidfBaselineModel

def main():
    manager = DatasetManager()
    train_items = manager.load_jsonl(os.path.join(manager.custom_dir, "train.jsonl"))
    val_items = manager.load_jsonl(os.path.join(manager.custom_dir, "val.jsonl"))
    test_items = manager.load_jsonl(os.path.join(manager.custom_dir, "test.jsonl"))

    print(f"[*] Loaded train: {len(train_items)}, val: {len(val_items)}, test: {len(test_items)} pairs.")

    # 1. Fit TF-IDF on Training Texts
    all_train_texts = []
    for item in train_items:
        all_train_texts.append(item.text_1)
        all_train_texts.append(item.text_2)

    model = TfidfBaselineModel(ngram_range=(1, 2), sublinear_tf=True)
    model.fit(all_train_texts)
    print(f"[+] Fitted TF-IDF vocabulary size: {len(model.vectorizer.vocabulary_)} n-grams.")

    # 2. Calibrate Threshold on Validation Set strictly
    val_pairs = [(item.text_1, item.text_2, item.label) for item in val_items]
    calib_metrics = model.calibrate_threshold(val_pairs, threshold_range=(0.10, 0.70), steps=60)
    print("\n[+] Validation-Calibrated Optimal Threshold:")
    print(json.dumps(calib_metrics, indent=2))

    # 3. Evaluate on Unseen Test Set
    test_sims = []
    test_targets = []
    test_preds = []
    per_class_results = {CLASS_NAMES[i]: {"total": 0, "detected_as_reuse": 0} for i in range(7)}

    for item in test_items:
        sim = model.compute_similarity(item.text_1, item.text_2)
        binary_target = 1 if item.label >= 2 else 0
        binary_pred = 1 if sim >= model.threshold else 0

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

    # Per-class detection recall
    for c_name, data in per_class_results.items():
        if data["total"] > 0:
            data["detection_rate"] = round(data["detected_as_reuse"] / data["total"], 3)
        else:
            data["detection_rate"] = 0.0

    test_evaluation = {
        "model_name": "TF-IDF N-gram Baseline",
        "vocabulary_size": len(model.vectorizer.vocabulary_),
        "optimal_threshold": model.threshold,
        "calibration_validation_f1": calib_metrics["f1_score"],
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

    print("\n[+] Unseen Test Set Evaluation Report:")
    print(json.dumps(test_evaluation, indent=2))

    # 4. Save Model Artifact to trained_models/
    trained_models_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "trained_models"
    )
    os.makedirs(trained_models_dir, exist_ok=True)
    model_save_path = os.path.join(trained_models_dir, "tfidf_model.joblib")
    model.save(model_save_path)
    print(f"\n[+] Saved trained model artifact to: {model_save_path}")

    # 5. Save Evaluation JSON
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    figures_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    result_json_path = os.path.join(results_dir, "tfidf_evaluation_report.json")
    with open(result_json_path, "w", encoding="utf-8") as f:
        json.dump(test_evaluation, f, indent=2)
    print(f"[+] Saved evaluation report to: {result_json_path}")

    # 6. Generate ROC Curve Plot
    fpr_curve, tpr_curve, _ = roc_curve(test_targets, test_sims)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr_curve, tpr_curve, color="#2563eb", lw=2.5, label=f"TF-IDF Baseline (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], color="#94a3b8", lw=1.5, linestyle="--", label="Random Classifier (AUC = 0.500)")
    plt.scatter([fpr], [rec], color="#dc2626", s=80, zorder=5, label=f"Operating Point (τ*={model.threshold:.2f})")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (FPR)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall)", fontsize=11)
    plt.title("ROC Curve: TF-IDF Lexical Baseline on Test Split", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()

    fig_roc_path = os.path.join(figures_dir, "tfidf_roc_curve.png")
    plt.savefig(fig_roc_path, dpi=300)
    plt.close()
    print(f"[+] Saved ROC curve figure to: {fig_roc_path}")

if __name__ == "__main__":
    main()
