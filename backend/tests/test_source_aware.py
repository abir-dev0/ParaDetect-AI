import pytest
import numpy as np
from app.models.source_aware import (
    SourceAwareModel,
    CLASS_NAMES,
    DECISION_LIKELY_INDEPENDENT,
    DECISION_POTENTIAL_REUSE,
    DECISION_UNCERTAIN_REVIEW
)

def test_source_aware_feature_extraction():
    model = SourceAwareModel()
    text_1 = "Quantum computing uses qubits in quantum superposition to process calculations."
    text_2 = "By utilizing superposition and entanglement, quantum computers execute parallel computations."

    features = model.extract_features(text_1, text_2)
    assert isinstance(features, np.ndarray)
    assert len(features) == len(model.FEATURE_NAMES)
    # Check that key features are bounded [0, 1]
    assert 0.0 <= features[0] <= 1.0  # sbert
    assert 0.0 <= features[2] <= 1.0  # jaccard
    assert features[5] >= 0.0         # divergence

def test_source_aware_predict_structure():
    model = SourceAwareModel()
    text_1 = "Convolutional neural networks extract hierarchical spatial representations."
    text_2 = "CNNs automatically extract visual hierarchy features through spatial kernels."

    pred = model.predict(text_1, text_2)
    assert "predicted_label" in pred
    assert 0 <= pred["predicted_label"] < 7
    assert pred["predicted_relationship"] in CLASS_NAMES
    assert pred["decision"] in [DECISION_LIKELY_INDEPENDENT, DECISION_POTENTIAL_REUSE, DECISION_UNCERTAIN_REVIEW]
    assert 0.0 <= pred["confidence"] <= 1.0
    assert 0.0 <= pred["uncertainty"] <= 1.0
    assert len(pred["class_probabilities"]) == 7
    # Probabilities should sum to approximately 1.0
    total_prob = sum(pred["class_probabilities"].values())
    assert 0.99 <= total_prob <= 1.01

def test_source_aware_independent_texts():
    model = SourceAwareModel()
    text_1 = "The Renaissance began in 14th century Italy, marking a cultural rebirth in art and literature."
    text_2 = "Photosynthetic enzymes in plant chloroplasts catalyze the synthesis of glucose molecules."

    pred = model.predict(text_1, text_2)
    assert pred["predicted_label"] == 0
    assert pred["predicted_relationship"] == "Independent writing"
    assert pred["decision"] == DECISION_LIKELY_INDEPENDENT

def test_source_aware_direct_plagiarism():
    model = SourceAwareModel()
    text_1 = "Photosynthesis is the fundamental biological process through which green plants convert light energy into chemical energy."
    text_2 = "Photosynthesis is the fundamental biological process through which green plants convert light energy into chemical energy."

    pred = model.predict(text_1, text_2)
    assert pred["predicted_label"] == 2
    assert pred["predicted_relationship"] == "Direct plagiarism"
    assert pred["decision"] == DECISION_POTENTIAL_REUSE
    assert pred["features"]["lexical_jaccard"] >= 0.95

def test_source_aware_cross_lingual_detection():
    model = SourceAwareModel()
    text_en = "Deep learning models require substantial computational resources and GPUs for training."
    text_fr = "Les modèles d'apprentissage profond nécessitent des ressources de calcul considérables et des GPU."

    pred = model.predict(text_en, text_fr, lang_1="en", lang_2="fr")
    assert pred["is_cross_lingual"] is True
    assert pred["features"]["is_cross_lingual"] == 1.0
    assert pred["features"]["sbert_similarity"] > 0.60


def test_regression_french_paraphrase_with_english_loanword():
    """
    Regression test: Two primarily French sentences expressing the same meaning
    with low lexical overlap and an English loanword ('deep learning') must NOT
    be classified as 'Cross-lingual paraphrase' or 'Independent writing'.
    """
    from app.utils.text_processor import detect_language

    text_a = (
        "Les algorithmes d'apprentissage profond utilisent des réseaux de neurones multicouches "
        "pour extraire automatiquement des caractéristiques complexes à partir de grands volumes de données."
    )
    text_b = (
        "Grâce à des architectures neuronales composées de plusieurs couches, les méthodes de deep learning "
        "parviennent à identifier de manière autonome des motifs élaborés au sein de vastes ensembles de données."
    )

    assert detect_language(text_a) == "fr"
    assert detect_language(text_b) == "fr"

    model = SourceAwareModel()
    pred = model.predict(text_a, text_b)
    assert pred["is_cross_lingual"] is False
    assert pred["predicted_relationship"] != "Cross-lingual paraphrase"
    assert pred["predicted_relationship"] != "Independent writing"
    assert pred["class_probabilities"]["Cross-lingual paraphrase"] == 0.0
    assert pred["features"]["sbert_similarity"] >= 0.70
    assert pred["features"]["lexical_jaccard"] < 0.25
    assert 0.99 <= sum(pred["class_probabilities"].values()) <= 1.01

