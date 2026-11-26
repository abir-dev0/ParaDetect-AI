import pytest
import numpy as np
import os
import json

from app.models.ai_detector.features import extract_stylometric_features, FEATURE_NAMES
from app.models.ai_detector.classifier import get_ai_detector_service
from app.api.endpoints.ai_detection_api import analyze_ai_generated_text, AIDetectionRequest

def test_stylometric_feature_extraction():
    text = "Ceci est une phrase de test en français avec des caractéristiques variées."
    feats = extract_stylometric_features(text)
    assert isinstance(feats, np.ndarray)
    assert len(feats) == len(FEATURE_NAMES)
    assert feats[0] >= 0.0  # burstiness
    assert feats[6] > 0.0   # TTR

def test_dataset_leakage_free_integrity():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(base_dir, "datasets", "ai_detection")
    
    train_path = os.path.join(data_dir, "train.jsonl")
    test_path = os.path.join(data_dir, "test.jsonl")
    
    if os.path.exists(train_path) and os.path.exists(test_path):
        train_groups = set()
        with open(train_path, "r", encoding="utf-8") as f:
            for l in f:
                train_groups.add(json.loads(l)["group_id"])
                
        test_groups = set()
        with open(test_path, "r", encoding="utf-8") as f:
            for l in f:
                test_groups.add(json.loads(l)["group_id"])
                
        assert len(train_groups & test_groups) == 0, "Data leakage detected between train and test sets!"

def test_ai_detector_service_multi_model():
    service = get_ai_detector_service()
    text = (
        "En outre, il convient de noter que l'intégration des technologies émergentes joue un rôle crucial. "
        "Par ailleurs, force est de constater que ces avancées permettent d'optimiser l'ensemble des processus."
    )
    res = service.predict_unified(text)
    assert "verdict" in res
    assert "confidence_score" in res
    assert "models_comparison" in res
    assert "heuristic" in res["models_comparison"]
    assert "traditional_ml" in res["models_comparison"]
    assert "transformer" in res["models_comparison"]

def test_api_endpoint_with_detector_selection():
    text = (
        "In this paper, we study the convergence of gradient descent algorithms for convex optimization problems. "
        "We present several empirical experiments demonstrating the influence of the step size parameter on overall stability."
    )
    req = AIDetectionRequest(text=text, detector="ensemble")
    resp = analyze_ai_generated_text(req)
    assert resp.word_count >= 10
    assert resp.models_comparison is not None
    assert "Avis scientifique" in resp.disclaimer
