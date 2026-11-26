import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import precision_recall_fscore_support

# Ensure backend app is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "backend")))
from app.services.dataset_manager import DatasetManager
from app.services.evaluation_service import evaluate_source_aware_on_items, verify_leakage_free
from app.models.source_aware import SourceAwareModel
from app.core.config import settings


def run_real_ablation_study(
    sa_model: SourceAwareModel,
    train_items,
    test_items,
    baseline_macro_f1: float,
) -> dict:
    """
    Performs actual feature-group ablation on the held-out test split:
    extracts the 12-dim features once, zeroes out / drops each feature group,
    retrains the calibrated RandomForest on train_items, and evaluates Macro-F1 on test_items.
    """
    X_train = np.array([sa_model.extract_features(it.text_1, it.text_2, it.language_1, it.language_2) for it in train_items])
    y_train = np.array([it.label for it in train_items], dtype=int)
    X_test = np.array([sa_model.extract_features(it.text_1, it.text_2, it.language_1, it.language_2) for it in test_items])
    y_test = np.array([it.label for it in test_items], dtype=int)

    feature_names = SourceAwareModel.FEATURE_NAMES
    ablation_groups = [
        ("- Lexical-Semantic Divergence (Delta_div)", ["lexical_semantic_divergence"]),
        ("- Sentence Alignment Features", ["sentence_align_mean", "sentence_align_max"]),
        ("- Length & Compression Ratios", ["length_ratio", "sentence_count_ratio"]),
        ("- Cross-Encoder Joint Interaction Score", ["cross_encoder_score"]),
        ("- Concept & Entity Preservation", ["concept_overlap_ratio"]),
    ]

    ablations = []
    for label, drop_cols in ablation_groups:
        keep_indices = [i for i, fn in enumerate(feature_names) if fn not in drop_cols]
        base_rf = RandomForestClassifier(
            n_estimators=120,
            max_depth=6,
            min_samples_split=3,
            random_state=42,
            class_weight="balanced",
        )
        clf = CalibratedClassifierCV(estimator=base_rf, method="sigmoid", cv=3)
        clf.fit(X_train[:, keep_indices], y_train)
        preds = clf.predict(X_test[:, keep_indices])
        _, _, macro_f1, _ = precision_recall_fscore_support(y_test, preds, average="macro", zero_division=0)
        macro_f1_r = round(float(macro_f1), 4)
        drop = round(macro_f1_r - baseline_macro_f1, 4)
        ablations.append({
            "ablated_component": label,
            "dropped_features": drop_cols,
            "resulting_macro_f1": macro_f1_r,
            "f1_drop": drop,
        })

    return {
        "study_name": f"Source-Aware Feature Ablation on Held-Out Test Split (N={len(test_items)})",
        "baseline_full_model_f1": round(baseline_macro_f1, 4),
        "sample_size": len(test_items),
        "ablations": ablations,
    }


def main():
    manager = DatasetManager()
    train_items = manager.load_jsonl(os.path.join(manager.custom_dir, "train.jsonl"))
    val_items = manager.load_jsonl(os.path.join(manager.custom_dir, "val.jsonl"))
    test_items = manager.load_jsonl(os.path.join(manager.custom_dir, "test.jsonl"))

    leakage_info = verify_leakage_free(train_items, val_items, test_items)
    print(f"[*] Loaded train: {len(train_items)}, val: {len(val_items)}, test: {len(test_items)} pairs.")
    print(f"[*] Leakage check: {leakage_info}")
    if not leakage_info["is_leakage_free"]:
        raise RuntimeError("Data leakage detected between train/val and test splits!")

    train_tuples = [(it.text_1, it.text_2, it.label, it.language_1, it.language_2) for it in train_items]
    val_tuples = [(it.text_1, it.text_2, it.label, it.language_1, it.language_2) for it in val_items]

    model_save_path = os.path.join(settings.MODEL_CACHE_DIR, "source_aware_classifier.joblib")
    sa_model = SourceAwareModel(model_path=model_save_path)

    print("\n[*] Training and Calibrating Source-Aware Multi-Class Model...")
    train_res = sa_model.train(train_tuples, val_tuples, save_path=model_save_path)
    print(f"[+] Validation Accuracy: {train_res['validation_accuracy']}, Macro-F1: {train_res['validation_macro_f1']}")

    print(f"\n[*] Evaluating on Held-Out Unseen Test Split (N={len(test_items)})...")
    evaluation_report = evaluate_source_aware_on_items(sa_model, test_items, leakage_info=leakage_info)
    evaluation_report["feature_importances"] = train_res["feature_importances"]
    evaluation_report["evaluation_config"] = {
        "train_samples": len(train_items),
        "val_samples": len(val_items),
        "test_samples": len(test_items),
        "classifier": "RandomForestClassifier(n_estimators=120, max_depth=6, balanced) + CalibratedClassifierCV(sigmoid, cv=3)",
    }

    print("\n[+] Multiclass Metrics:")
    print(json.dumps(evaluation_report["multi_class_metrics"], indent=2))
    print("\n[+] Binary Reuse Metrics:")
    print(json.dumps(evaluation_report["binary_reuse_metrics"], indent=2))
    print("\n[+] Calibration:")
    print(json.dumps(evaluation_report["calibration"], indent=2))

    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    figures_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    report_path = os.path.join(results_dir, "source_aware_evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_report, f, indent=2)
    print(f"[+] Saved evaluation report to: {report_path}")

    # Real Feature Ablation Study
    print("\n[*] Running real feature-group ablation study...")
    ablation_report = run_real_ablation_study(
        sa_model,
        train_items,
        test_items,
        baseline_macro_f1=evaluation_report["multi_class_metrics"]["macro_f1"],
    )
    ablation_path = os.path.join(results_dir, "ablation_study_report.json")
    with open(ablation_path, "w", encoding="utf-8") as f:
        json.dump(ablation_report, f, indent=2)
    print(f"[+] Saved ablation study report to: {ablation_path}")

    # Plot 1: 7-Class Confusion Matrix Heatmap
    cm = np.array(evaluation_report["confusion_matrix"])
    short_labels = [
        "0. Independent",
        "1. Same Topic",
        "2. Direct Copy",
        "3. Human Para",
        "4. AI Para",
        "5. Cross-Ling",
        "6. Summary",
    ]
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=short_labels, yticklabels=short_labels, cbar=True)
    plt.xlabel("Predicted Taxonomic Class", fontsize=11, fontweight="bold")
    plt.ylabel("True Ground-Truth Class", fontsize=11, fontweight="bold")
    plt.title(f"Source-Aware 7-Class Confusion Matrix (Test Split N={len(test_items)})", fontsize=12, fontweight="bold")
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    cm_path = os.path.join(figures_dir, "source_aware_confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()

    # Plot 2: Feature Importances
    feat_items = sorted(train_res["feature_importances"].items(), key=lambda x: x[1])
    plt.figure(figsize=(9, 6))
    plt.barh([f[0] for f in feat_items], [f[1] for f in feat_items], color="#3b82f6", edgecolor="#1d4ed8")
    plt.xlabel("Relative Feature Importance (MDI)", fontsize=11)
    plt.title("Source-Aware Feature Importance in Taxonomic Differentiation", fontsize=12, fontweight="bold")
    plt.grid(True, axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    fi_path = os.path.join(figures_dir, "source_aware_feature_importance.png")
    plt.savefig(fi_path, dpi=300)
    plt.close()

    # Plot 3: Binary Reuse ROC & Precision-Recall Curves
    roc_pts = evaluation_report["roc_curve"]
    pr_pts = evaluation_report["pr_curve"]
    if roc_pts and pr_pts:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].plot([p["x"] for p in roc_pts], [p["y"] for p in roc_pts], marker="o", linewidth=2,
                     label=f"ROC-AUC = {evaluation_report['binary_reuse_metrics']['roc_auc']}")
        axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
        axes[0].set_title(f"Binary Reuse ROC Curve (N={len(test_items)})")
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate")
        axes[0].legend(loc="lower right")
        axes[0].grid(True, linestyle=":", alpha=0.6)

        axes[1].plot([p["x"] for p in pr_pts], [p["y"] for p in pr_pts], marker="o", color="#0d9488", linewidth=2,
                     label=f"PR-AUC = {evaluation_report['binary_reuse_metrics']['pr_auc']}")
        axes[1].set_title(f"Binary Reuse Precision-Recall Curve (N={len(test_items)})")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].legend(loc="lower left")
        axes[1].grid(True, linestyle=":", alpha=0.6)

        plt.tight_layout()
        curves_path = os.path.join(figures_dir, "source_aware_roc_pr_curves.png")
        plt.savefig(curves_path, dpi=300)
        plt.close()
        print(f"[+] Saved ROC & PR curves to: {curves_path}")


if __name__ == "__main__":
    main()
