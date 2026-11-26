import pytest
from app.models.explainability import ExplainabilityEngine
from app.schemas.comparison import EvidenceBreakdown

def test_explainability_sentence_alignments():
    engine = ExplainabilityEngine()
    text_1 = (
        "Supervised learning trains models on labeled datasets. "
        "Unsupervised learning discovers hidden patterns in unlabeled data."
    )
    text_2 = (
        "In supervised learning, models learn representations from labeled examples. "
        "Conversely, unsupervised methods detect underlying latent structures without labels."
    )

    report = engine.generate_explanation_report(text_1, text_2, {
        "features": {"sbert_similarity": 0.88, "lexical_jaccard": 0.35},
        "predicted_relationship": "Human paraphrase",
        "decision": "Potential semantic reuse",
        "confidence": 0.85
    })

    assert "evidence" in report
    evidence = report["evidence"]
    assert isinstance(evidence, EvidenceBreakdown)
    assert len(evidence.aligned_sentences) == 2
    for align in evidence.aligned_sentences:
        assert align.similarity >= 0.50
        assert align.alignment_type in ["direct", "paraphrase", "structural_change", "unrelated"]

def test_explainability_verbatim_spans():
    engine = ExplainabilityEngine()
    text_1 = "The international monetary fund provides emergency economic financial assistance to developing countries."
    text_2 = "Reports indicate the international monetary fund provides emergency economic support to several nations."

    spans = engine._extract_verbatim_matching_spans(text_1, text_2, min_words=3)
    assert len(spans) > 0
    # Should capture 'the international monetary fund provides emergency economic'
    assert any("international monetary fund" in s["matching_text"] for s in spans)

def test_explainability_shared_concepts():
    engine = ExplainabilityEngine()
    text_1 = "CRISPR-Cas9 enables precise genomic editing and sequence modifications in eukaryotic DNA."
    text_2 = "Using CRISPR-Cas9, molecular biologists perform targeted genomic alterations in mammalian DNA."

    concepts = engine._extract_shared_concepts(text_1, text_2)
    assert len(concepts) > 0
    assert "crispr" in concepts or "genomic" in concepts

def test_explainability_narrative_generation():
    engine = ExplainabilityEngine()
    text_1 = "Solar panels capture photon radiation and generate clean direct electric current."
    text_2 = "Photovoltaic cells absorb sunlight photons to generate electrical electricity."

    report = engine.generate_explanation_report(text_1, text_2, {
        "features": {
            "sbert_similarity": 0.82,
            "lexical_jaccard": 0.28,
            "lexical_semantic_divergence": 0.54,
            "length_ratio": 0.95
        },
        "predicted_relationship": "AI-generated paraphrase",
        "decision": "Potential semantic reuse",
        "confidence": 0.78,
        "is_cross_lingual": False
    })

    assert "explanation" in report
    narrative = report["explanation"]
    assert "Reformulation sémantique (IA)" in narrative
    assert "78" in narrative or "78.0" in narrative  # confidence percentage
    assert "jugement juridique" in narrative


def test_regression_explainability_high_similarity_french_paraphrase():
    """
    Regression test: High semantic similarity + low lexical overlap must never
    produce 'Low semantic similarity' or 'independent authorship', and altered
    expressions must not pair unrelated single tokens like 'extraire' -> 'learning'.
    """
    engine = ExplainabilityEngine()
    text_a = (
        "Les algorithmes d'apprentissage profond utilisent des réseaux de neurones multicouches "
        "pour extraire automatiquement des caractéristiques complexes à partir de grands volumes de données."
    )
    text_b = (
        "Grâce à des architectures neuronales composées de plusieurs couches, les méthodes de deep learning "
        "parviennent à identifier de manière autonome des motifs élaborés au sein de vastes ensembles de données."
    )

    # Test both a standard paraphrase prediction and an arbitrary fallback relationship
    for rel in ("AI-generated paraphrase", "Unknown relationship"):
        report = engine.generate_explanation_report(text_a, text_b, {
            "features": {
                "sbert_similarity": 0.89,
                "lexical_jaccard": 0.125,
                "lexical_semantic_divergence": 0.765,
                "length_ratio": 0.92,
                "concept_overlap_ratio": 0.10,
            },
            "predicted_relationship": rel,
            "decision": "Potential semantic reuse",
            "confidence": 0.72,
            "is_cross_lingual": False,
        })
        narrative = report["explanation"]
        assert "Faible similarité" not in narrative
        assert "rédaction indépendante" not in narrative
        assert "Catégorie :" in narrative
        assert "Analyse :" in narrative

        for pair in report["evidence"].altered_expressions:
            assert len(pair["original"].split()) >= 2
            assert len(pair["replacement"].split()) >= 2

