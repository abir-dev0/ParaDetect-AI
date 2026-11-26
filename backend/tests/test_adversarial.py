import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.adversarial_engine import AdversarialParaphraseEngine

client = TestClient(app)

def test_adversarial_synonym_replacement():
    engine = AdversarialParaphraseEngine(seed=42)
    text = "We utilize machine learning to demonstrate fundamental mechanisms and replace older methods."
    perturbed = engine.apply_synonym_replacement(text, rate=1.0)
    assert perturbed != text
    # Should replace at least one of utilize/demonstrate/fundamental/replace
    assert any(w in perturbed.lower() for w in ["employ", "harness", "exhibit", "foundational", "substitute"])

def test_adversarial_sentence_restructuring():
    engine = AdversarialParaphraseEngine(seed=42)
    text = "Deep learning achieves superior results because convolutional layers extract spatial representations."
    perturbed = engine.apply_sentence_restructuring(text)
    assert "Because convolutional layers" in perturbed or "because" in perturbed

def test_adversarial_active_passive():
    engine = AdversarialParaphraseEngine(seed=42)
    text = "The algorithm optimizes filter kernels across training datasets."
    perturbed = engine.apply_active_passive_transformation(text)
    assert "conducted by the algorithm" in perturbed.lower()

def test_adversarial_back_translation():
    engine = AdversarialParaphraseEngine(seed=42)
    text = "The system achieved computational supremacy which enables rapid execution."
    perturbed = engine.apply_back_translation_simulation(text)
    assert "allowing thus for" in perturbed or "computational advantage" in perturbed

def test_adversarial_ai_rewrite():
    engine = AdversarialParaphraseEngine(seed=42)
    text = (
        "Supervised learning requires labeled datasets for training. "
        "The model adjusts connection weights using gradient descent."
    )
    perturbed = engine.apply_ai_prompt_rewrite(text)
    assert any(m in perturbed for m in ["Furthermore,", "Consequently,", "Notably,", "Importantly,"])

def test_adversarial_summarization():
    engine = AdversarialParaphraseEngine(seed=42)
    text = (
        "Sentence one establishes neural architecture foundations. "
        "Sentence two elaborates on activation functions. "
        "Sentence three provides secondary experimental remarks. "
        "Sentence four discusses computational constraints."
    )
    summarized = engine.apply_text_summarization(text, compression_ratio=0.50)
    assert len(summarized.split(".")) < len(text.split("."))

def test_adversarial_api_test_endpoint():
    payload = {
        "original_text": "Quantum computing exploits superposition and entanglement to perform calculations exponentially faster.",
        "transformations": ["synonym_replacement", "active_to_passive"]
    }
    response = client.post("/api/adversarial/test", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["baseline_similarity"] == 1.0
    assert len(data["results"]) == 2
    for res in data["results"]:
        assert 0.0 <= res["sbert_similarity"] <= 1.0
        assert 0.0 <= res["cross_encoder_similarity"] <= 1.0

def test_ai_detection_api_endpoint():
    payload = {
        "text": (
            "Furthermore, artificial neural networks represent a crucial advancement in machine learning. "
            "Consequently, deep architectures underscore paramount developments in modern computational linguistics."
        )
    }
    response = client.post("/api/ai-detection/analyze", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["verdict"] in ["Likely Human-Authored", "Mixed / Inconclusive", "Potential AI Stylistic Patterns"]
    assert "disclaimer" in data
    assert "probabilistic" in data["disclaimer"]
