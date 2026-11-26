import pytest
import numpy as np
from app.models.sentence_bert import SentenceBertModel

def test_sbert_initialization():
    model = SentenceBertModel()
    assert model.embedding_dim == 384
    assert model.device == "cpu"
    assert model.threshold > 0.0

def test_sbert_encode_shape():
    model = SentenceBertModel()
    texts = [
        "First academic sentence on natural language processing.",
        "Second sentence discussing transformer self-attention mechanisms."
    ]
    embs = model.encode(texts, normalize=True)
    assert embs.shape == (2, 384)
    # Norm of each row should be approximately 1.0 (normalized embeddings)
    norms = np.linalg.norm(embs, axis=1)
    for norm in norms:
        assert pytest.approx(norm, abs=1e-3) == 1.0

def test_sbert_cosine_similarity():
    model = SentenceBertModel()
    text_a = "Deep neural networks are trained via stochastic gradient descent."
    text_b = "Deep neural networks are trained via stochastic gradient descent."
    text_c = "Ancient roman aqueducts carried water across the empire."

    sim_identical = model.compute_similarity(text_a, text_b)
    assert pytest.approx(sim_identical, abs=1e-2) == 1.0

    sim_diff = model.compute_similarity(text_a, text_c)
    assert sim_diff < 0.40

def test_sbert_cross_lingual_semantic_alignment():
    model = SentenceBertModel()
    text_en = "Machine learning algorithms optimize mathematical loss functions."
    text_fr = "Les algorithmes d'apprentissage automatique optimisent les fonctions de perte mathématiques."

    sim = model.compute_similarity(text_en, text_fr)
    # Multilingual Sentence-BERT maps translations to high cosine proximity (>0.60)
    assert sim > 0.50

def test_sbert_passage_matrix():
    model = SentenceBertModel()
    queries = [
        "Passage one about deep learning.",
        "Passage two about computer vision."
    ]
    corpus = [
        "Deep learning and artificial intelligence.",
        "Vision models and convolutional networks.",
        "Agricultural crop yield and irrigation."
    ]
    mat = model.compute_passage_similarities(queries, corpus)
    assert mat.shape == (2, 3)
    assert np.all(mat >= 0.0)
    assert np.all(mat <= 1.0)

def test_sbert_caching():
    model = SentenceBertModel()
    text = "Cachable passage text for repeated queries."
    h = model._hash_text(text)

    # First call encodes and populates cache
    _ = model.encode([text])
    assert h in model.cache

    cached_emb = model.cache[h].copy()
    # Second call should retrieve from cache
    second_embs = model.encode([text])
    assert np.array_equal(second_embs[0], cached_emb)

def test_sbert_predict_pair():
    model = SentenceBertModel(threshold=0.60)
    text1 = "Transformers revolutionized natural language processing with attention mechanisms."
    text2 = "Attention mechanisms in transformers transformed the field of NLP."
    res = model.predict_pair(text1, text2)

    assert "similarity_score" in res
    assert "threshold" in res
    assert "is_flagged" in res
    assert "confidence" in res
    assert "decision" in res
    assert "predicted_relationship" in res
    assert res["decision"] in ["Likely independent", "Potential semantic reuse", "Uncertain: human review recommended"]
