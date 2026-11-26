import pytest
import numpy as np
from app.models.cross_encoder import CrossEncoderModel
from app.services.retrieval_reranker import TwoStageRetrieverReranker

def test_cross_encoder_initialization():
    model = CrossEncoderModel()
    assert model.device == "cpu"
    assert model.threshold > 0.0

def test_cross_encoder_predict_score():
    model = CrossEncoderModel()
    text_1 = "The transformer architecture replaces recurrent connections with self-attention mechanisms."
    text_2 = "By utilizing self-attention, transformers dispense with recurrent layers and convolutions."
    score = model.predict_score(text_1, text_2)
    assert 0.0 <= score <= 1.0
    assert score > 0.40  # Highly related paraphrase

def test_cross_encoder_predict_pairs_batch():
    model = CrossEncoderModel()
    pairs = [
        ("Deep neural networks learn representations.", "Deep learning architectures learn data representations."),
        ("Deep neural networks learn representations.", "Roman architecture utilized volcanic pozzolana concrete.")
    ]
    scores = model.predict_pairs(pairs)
    assert len(scores) == 2
    assert scores[0] > scores[1]  # Related pair should score higher than unrelated

def test_cross_encoder_rerank_candidates():
    model = CrossEncoderModel()
    query = "Convolutional neural networks capture spatial patterns in visual inputs."
    candidates = [
        "Agricultural fertilizers enhance soil nitrogen levels.",
        "Convolutional neural network (CNN) architectures extract spatial visual features using filters.",
        "Quantum computing employs qubits in superposition."
    ]
    ranked = model.rerank_candidates(query, candidates, top_k=3)
    assert len(ranked) == 3
    # Most semantically related candidate should be ranked #1
    assert ranked[0]["rank"] == 1
    assert "CNN" in ranked[0]["passage_text"]
    assert ranked[0]["cross_encoder_score"] >= ranked[1]["cross_encoder_score"]

def test_two_stage_retriever_reranker():
    pipeline = TwoStageRetrieverReranker()
    query = "How do transformers train in parallel without recurrent connections?"
    corpus = [
        "Transformers eliminate recurrence in favor of multi-head self-attention, accelerating parallel GPU training.",
        "Recurrent neural networks process sentences token by token in sequential order.",
        "Photosynthesis converts light energy into chemical energy in green plants.",
        "Solar photovoltaic panels generate electrical direct current from sunlight."
    ]
    meta = [{"id": f"doc_{i}"} for i in range(len(corpus))]

    results = pipeline.retrieve_and_rerank(
        query_passage=query,
        corpus_passages=corpus,
        corpus_metadata=meta,
        retrieval_top_k=3,
        rerank_top_k=2
    )

    assert len(results) == 2
    assert results[0]["rank"] == 1
    assert "multi-head self-attention" in results[0]["passage_text"]
    assert "sbert_retrieval_score" in results[0]["metadata"]
