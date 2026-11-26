import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "project" in data
    assert "version" in data

def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data

def test_models_endpoint():
    response = client.get("/api/models")
    assert response.status_code == 200
    models = response.json()
    assert len(models) >= 3
    model_ids = [m["id"] for m in models]
    assert "tfidf_baseline" in model_ids
    assert "sentence_bert" in model_ids

@pytest.mark.parametrize("model_name", ["source_aware", "sentence_bert", "cross_encoder", "tfidf"])
def test_compare_endpoint(model_name):
    payload = {
        "text_1": "Transformers are attention-based deep learning architectures used in NLP.",
        "text_2": "Attention mechanisms are central to transformer architectures in NLP.",
        "model_name": model_name
    }
    response = client.post("/api/compare", json=payload)
    assert response.status_code == 200
    res = response.json()
    assert "similarity_score" in res
    assert "lexical_similarity" in res
    assert "predicted_relationship" in res
    assert "evidence" in res
    assert "class_probabilities" in res
    assert res["decision"] in ["Likely independent", "Potential semantic reuse", "Uncertain: human review recommended"]

def test_model_laboratory_compare_endpoint():
    payload = {
        "text_1": "Transformers eliminate recurrence in favor of self-attention mechanisms.",
        "text_2": "Les architectures Transformer suppriment la récurrence au profit de l'auto-attention."
    }
    response = client.post("/api/models/laboratory/compare", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["results"]) == 3

def test_compare_empty_validation():
    payload = {"text_1": "abc", "text_2": ""}
    response = client.post("/api/compare", json=payload)
    assert response.status_code == 422 or response.status_code == 400

def test_dataset_summary_endpoint():
    response = client.get("/api/datasets/summary")
    assert response.status_code == 200
    data = response.json()
    assert "total_pairs" in data
    assert data["total_pairs"] >= 100
    assert data["leakage_verification"]["is_leakage_free"] is True

def test_dataset_public_endpoint():
    response = client.get("/api/datasets/public")
    assert response.status_code == 200
    data = response.json()
    assert len(data) >= 3
