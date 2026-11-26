import numpy as np

from app.api.endpoints.evaluation import get_evaluation_metrics, get_ablation_study
from app.services.dataset_manager import DatasetItem
from app.services.evaluation_service import (
    compute_ece,
    verify_leakage_free,
    evaluate_source_aware_on_items,
    evaluate_baseline_model_on_items,
)
from app.models.source_aware import get_source_aware_model


def test_leakage_verification():
    tr = [DatasetItem("text one alpha", "text two alpha", 0, "en", "en", "ind", "src_1")]
    va = [DatasetItem("text one beta", "text two beta", 0, "en", "en", "ind", "src_2")]
    te = [DatasetItem("text one gamma", "text two gamma", 2, "en", "en", "dir", "src_3")]
    info = verify_leakage_free(tr, va, te)
    assert info["is_leakage_free"] is True
    assert info["train_test_source_overlap"] == 0

    te_leak = [DatasetItem("text one gamma", "text two gamma", 2, "en", "en", "dir", "src_1")]
    info_leak = verify_leakage_free(tr, va, te_leak)
    assert info_leak["is_leakage_free"] is False
    assert info_leak["train_test_source_overlap"] == 1


def test_ece_computation_is_exact():
    # Perfect calibration: 0.8 confidence with 80% accuracy -> ECE = 0.0
    confs = np.array([0.8, 0.8, 0.8, 0.8, 0.8])
    correct = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    assert compute_ece(confs, correct, n_bins=10) == 0.0

    # Overconfident: 0.9 confidence with 50% accuracy -> ECE = 0.4
    confs2 = np.array([0.9, 0.9])
    correct2 = np.array([1.0, 0.0])
    assert compute_ece(confs2, correct2, n_bins=10) == 0.4


def test_dynamic_evaluation_on_custom_items():
    items = [
        DatasetItem(
            "Quantum computing uses superposition and entanglement.",
            "Quantum computing uses superposition and entanglement.",
            2, "en", "en", "direct", "src_a", "test"
        ),
        DatasetItem(
            "The Renaissance transformed European painting and architecture.",
            "Photosynthesis converts solar light into chemical energy in plants.",
            0, "en", "en", "independent", "src_b", "test"
        ),
        DatasetItem(
            "Solar panels convert sunlight into electricity using silicon cells.",
            "Wind turbines generate electrical power from atmospheric airflow.",
            1, "en", "en", "same_topic", "src_c", "test"
        ),
    ]
    sa = get_source_aware_model()
    res = evaluate_source_aware_on_items(sa, items)
    assert res["sample_size"] == 3
    assert len(res["roc_curve"]) >= 2
    assert len(res["pr_curve"]) >= 2
    assert 0.0 <= res["calibration"]["ece_10_bins"] <= 1.0
    assert "same_topic_false_positive_rate" in res["binary_reuse_metrics"]
    assert len(res["limitations"]) >= 1

    # Baseline dynamic evaluation
    tf_res = evaluate_baseline_model_on_items("tfidf", items)
    assert tf_res["sample_size"] == 3
    assert len(tf_res["roc_curve"]) >= 2


def test_api_evaluation_returns_real_computed_report():
    report = get_evaluation_metrics(model="source_aware")
    assert report.test_samples_count == 20
    # Verify real ECE is returned rather than the old hardcoded 0.024 placeholder
    assert report.metrics.ece_calibration_error != 0.024
    assert len(report.roc_curve) >= 2
    assert len(report.pr_curve) >= 2

    ab_data = get_ablation_study()
    assert ab_data["sample_size"] == 20
    assert len(ab_data["ablations"]) == 5
