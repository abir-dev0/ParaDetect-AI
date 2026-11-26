import os
import json
from fastapi import APIRouter, HTTPException
from app.schemas.evaluation import (
    ModelEvaluationReport,
    MetricSummary,
    ConfusionMatrixData,
    CurvePoint,
)
from app.services.dataset_manager import DatasetManager
from app.services.evaluation_service import (
    evaluate_source_aware_on_items,
    evaluate_baseline_model_on_items,
    verify_leakage_free,
)
from app.models.source_aware import get_source_aware_model

router = APIRouter()

RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "research", "results"))


def _load_splits():
    manager = DatasetManager()
    train_items = manager.load_jsonl(os.path.join(manager.custom_dir, "train.jsonl"))
    val_items = manager.load_jsonl(os.path.join(manager.custom_dir, "val.jsonl"))
    test_items = manager.load_jsonl(os.path.join(manager.custom_dir, "test.jsonl"))
    if not test_items:
        raise HTTPException(status_code=404, detail="Held-out test dataset (test.jsonl) not found.")
    leakage = verify_leakage_free(train_items, val_items, test_items)
    return train_items, val_items, test_items, leakage


def _format_source_aware_report(sa_data: dict) -> ModelEvaluationReport:
    m = sa_data["multi_class_metrics"]
    bin_m = sa_data["binary_reuse_metrics"]
    cal = sa_data.get("calibration", {})
    ece = cal.get("ece_10_bins")

    return ModelEvaluationReport(
        model_name=sa_data.get("model_name", "Source-Aware Multi-Class Classification Framework"),
        dataset_name=sa_data.get("dataset_name", f"Held-Out Test Split (N={sa_data['sample_size']})"),
        test_samples_count=sa_data["sample_size"],
        metrics=MetricSummary(
            accuracy=m["accuracy"],
            precision=m["macro_precision"],
            recall=m["macro_recall"],
            f1_score=m["weighted_f1"],
            macro_f1=m["macro_f1"],
            roc_auc=bin_m["roc_auc"],
            pr_auc=bin_m["pr_auc"],
            false_positive_rate=bin_m["false_positive_rate"],
            ece_calibration_error=ece if ece is not None else 0.0,
        ),
        confusion_matrix=ConfusionMatrixData(
            labels=[
                "Independent",
                "Same Topic",
                "Direct Plag.",
                "Human Para.",
                "AI Para.",
                "Cross-Lingual",
                "Summarized",
            ],
            matrix=sa_data["confusion_matrix"],
        ),
        roc_curve=[CurvePoint(**pt) for pt in sa_data.get("roc_curve", [])],
        pr_curve=[CurvePoint(**pt) for pt in sa_data.get("pr_curve", [])],
        per_language_metrics=sa_data.get("per_language_metrics", {}),
        per_transformation_metrics=sa_data.get("per_transformation_metrics", {}),
    )


@router.get("/evaluation", response_model=ModelEvaluationReport)
def get_evaluation_metrics(model: str = "source_aware", dataset: str = "held_out_test"):
    """
    Returns dynamically computed evaluation metrics from the held-out test split (zero source leakage).
    No hardcoded metrics or synthetic curve points are returned.
    """
    model_key = (model or "source_aware").lower()

    if model_key in ("source_aware", "ensemble"):
        sa_file = os.path.join(RESULTS_DIR, "source_aware_evaluation_report.json")
        if os.path.exists(sa_file):
            with open(sa_file, "r", encoding="utf-8") as f:
                sa_data = json.load(f)
            # Only serve cached report if it contains real computed curves & binary ROC/PR
            if "roc_curve" in sa_data and "pr_curve" in sa_data and "roc_auc" in sa_data.get("binary_reuse_metrics", {}):
                return _format_source_aware_report(sa_data)

        _, _, test_items, leakage = _load_splits()
        sa_model = get_source_aware_model()
        sa_data = evaluate_source_aware_on_items(sa_model, test_items, leakage_info=leakage)
        return _format_source_aware_report(sa_data)

    if model_key in ("tfidf", "sentence_bert", "sbert", "cross_encoder", "crossencoder"):
        _, _, test_items, leakage = _load_splits()
        b_data = evaluate_baseline_model_on_items(model_key, test_items, leakage_info=leakage)
        bm = b_data["binary_reuse_metrics"]
        ece = b_data.get("calibration", {}).get("ece_10_bins")
        return ModelEvaluationReport(
            model_name=b_data["model_name"],
            dataset_name=b_data["dataset_name"],
            test_samples_count=b_data["sample_size"],
            metrics=MetricSummary(
                accuracy=bm["accuracy"],
                precision=bm["precision"],
                recall=bm["recall"],
                f1_score=bm["f1_score"],
                macro_f1=bm["f1_score"],
                roc_auc=bm["roc_auc"],
                pr_auc=bm["pr_auc"],
                false_positive_rate=bm["false_positive_rate"],
                ece_calibration_error=ece if ece is not None else 0.0,
            ),
            confusion_matrix=ConfusionMatrixData(
                labels=["Independent / Same Topic", "Semantic Reuse"],
                matrix=b_data["confusion_matrix_binary"],
            ),
            roc_curve=[CurvePoint(**pt) for pt in b_data.get("roc_curve", [])],
            pr_curve=[CurvePoint(**pt) for pt in b_data.get("pr_curve", [])],
            per_language_metrics={},
            per_transformation_metrics={},
        )

    raise HTTPException(status_code=400, detail=f"Unknown evaluation model '{model}'.")


@router.get("/evaluation/three-model-benchmark")
def get_three_model_benchmark():
    """Returns head-to-head empirical comparison across TF-IDF, S-BERT, and Cross-Encoder."""
    bench_file = os.path.join(RESULTS_DIR, "three_model_benchmark.json")
    if os.path.exists(bench_file):
        with open(bench_file, "r", encoding="utf-8") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Three-model benchmark report not found.")


@router.get("/evaluation/ablation")
def get_ablation_study():
    """
    Returns empirical feature-group ablation metrics computed on the held-out test split.
    """
    ablation_file = os.path.join(RESULTS_DIR, "ablation_study_report.json")
    if os.path.exists(ablation_file):
        with open(ablation_file, "r", encoding="utf-8") as f:
            return json.load(f)
    raise HTTPException(
        status_code=404,
        detail="Ablation study report not generated yet. Run research/experiments/train_and_evaluate_source_aware.py.",
    )
