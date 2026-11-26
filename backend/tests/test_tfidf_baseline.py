import pytest
import os
import tempfile
from app.models.tfidf_baseline import TfidfBaselineModel, preprocess_text

def test_preprocessing_english():
    raw = "Deep Learning, Algorithms & Neural Networks!"
    processed = preprocess_text(raw)
    assert processed == "deep learning algorithms neural networks"

def test_preprocessing_french():
    raw = "L'apprentissage automatique d'un modèle et qu'il fonctionne."
    processed = preprocess_text(raw)
    assert "l'" not in processed
    assert "d'" not in processed
    assert "apprentissage" in processed
    assert "modèle" in processed  # Preserves accent

def test_cosine_similarity_bounds():
    model = TfidfBaselineModel(ngram_range=(1, 2))
    corpus = [
        "Convolutional neural networks extract hierarchical spatial representations from images.",
        "Recurrent neural networks process sequential temporal data step by step.",
        "Quantum computing utilizes qubits and superposition for computational speedup."
    ]
    model.fit(corpus)

    # Identical text should have cosine similarity ~ 1.0
    s_same = model.compute_similarity(corpus[0], corpus[0])
    assert pytest.approx(s_same, abs=1e-3) == 1.0

    # Unrelated texts should have low similarity
    s_diff = model.compute_similarity(corpus[0], corpus[2])
    assert s_diff < 0.20

    # Partial overlap
    s_partial = model.compute_similarity(
        corpus[0],
        "Deep convolutional networks learn representations from visual image pixels."
    )
    assert 0.15 < s_partial < 0.95

def test_predict_pair_output():
    model = TfidfBaselineModel(threshold=0.35)
    model.fit(["Sample sentence one.", "Sample sentence two."])
    pred = model.predict_pair("Sample sentence one.", "Sample sentence one.")
    assert "similarity_score" in pred
    assert "threshold" in pred
    assert "is_flagged" in pred
    assert "confidence" in pred
    assert "decision" in pred
    assert pred["similarity_score"] > 0.9
    assert pred["is_flagged"] is True

def test_calibrate_threshold():
    model = TfidfBaselineModel()
    corpus = [
        "Transformers rely on self-attention mechanisms without recurrence.",
        "Self-attention allows parallel training in transformer architectures.",
        "Completely unrelated text about geological fault lines and earthquakes."
    ]
    model.fit(corpus)

    val_pairs = [
        ("Transformers rely on self-attention.", "Self-attention in transformers.", 3), # Paraphrase (Class 3) -> 1
        ("Transformers rely on self-attention.", "Geological fault lines and tectonic plates.", 0) # Independent -> 0
    ]

    metrics = model.calibrate_threshold(val_pairs, threshold_range=(0.05, 0.60), steps=20)
    assert "optimal_threshold" in metrics
    assert "f1_score" in metrics
    assert 0.05 <= model.threshold <= 0.60

def test_save_and_load_tfidf():
    model = TfidfBaselineModel(threshold=0.42)
    model.fit(["Text number one.", "Text number two."])

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "test_tfidf.joblib")
        model.save(save_path)
        loaded = TfidfBaselineModel.load(save_path)
        assert loaded.threshold == 0.42
        assert loaded.is_fitted is True
        s1 = model.compute_similarity("Text number one.", "Text number one.")
        s2 = loaded.compute_similarity("Text number one.", "Text number one.")
        assert pytest.approx(s1, abs=1e-4) == s2
