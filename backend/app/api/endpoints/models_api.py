from fastapi import APIRouter
from typing import List
from app.schemas.models import (
    ModelInfo,
    ModelLaboratoryComparisonRequest,
    ModelLaboratoryComparisonResponse,
    SingleModelComparisonResult
)
from app.core.config import settings
from app.models.tfidf_baseline import get_tfidf_model
from app.models.sentence_bert import get_sentence_bert_model
from app.models.cross_encoder import get_cross_encoder_model
import time

router = APIRouter()

@router.get("/models", response_model=List[ModelInfo])
def list_models():
    """
    Returns the catalog of available models and their readiness state.
    """
    ce = get_cross_encoder_model()
    return [
        ModelInfo(
            id="tfidf_baseline",
            name="TF-IDF N-gram Baseline",
            architecture="Term Frequency - Inverse Document Frequency with Sublinear TF & Cosine Distance",
            description="Lexical baseline modeling n-gram frequencies (1-2 grams) across English and French corpora.",
            parameters_count="N/A (Sparse Matrix)",
            supported_languages=["en", "fr"],
            is_loaded=True,
            is_fine_tuned=False,
            status="ready"
        ),
        ModelInfo(
            id="sentence_bert",
            name="Multilingual Sentence-BERT",
            architecture="paraphrase-multilingual-MiniLM-L12-v2 (Dense Embedding)",
            description="Pretrained 12-layer multilingual transformer producing 384-dimensional sentence embeddings.",
            parameters_count="117M",
            supported_languages=["en", "fr", "ar", "es", "de"],
            is_loaded=True,
            is_fine_tuned=False,
            status="ready"
        ),
        ModelInfo(
            id="cross_encoder",
            name="Cross-Encoder Reranker",
            architecture="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
            description="Joint cross-attention model for deep semantic pair classification and candidate reranking.",
            parameters_count="117M",
            supported_languages=["en", "fr", "ar"],
            is_loaded=ce.is_loaded,
            is_fine_tuned=ce.is_fine_tuned,
            status="ready" if ce.is_loaded else "standby"
        ),
        ModelInfo(
            id="source_aware_multiclass",
            name="Source-Aware Multi-Class Framework",
            architecture="Ensemble / Multi-Class MLP Head (7-class semantic relation detector)",
            description="Detects whether similarity stems from independent topic overlap vs. genuine source reuse.",
            parameters_count="Custom Classification Head",
            supported_languages=["en", "fr"],
            is_loaded=False,
            is_fine_tuned=False,
            status="ready"
        )
    ]

@router.post("/models/laboratory/compare", response_model=ModelLaboratoryComparisonResponse)
def compare_all_models(payload: ModelLaboratoryComparisonRequest):
    """
    Run the same text pair across all three models (TF-IDF, S-BERT, Cross-Encoder)
    and compare similarity scores, latency, and classifications.
    """
    # 1. Real TF-IDF Baseline Inference
    t0 = time.time()
    tfidf = get_tfidf_model()
    tf_res = tfidf.predict_pair(payload.text_1, payload.text_2)
    tfidf_latency = round((time.time() - t0) * 1000, 2)
    tfidf_score = tf_res["similarity_score"]
    tfidf_class = tf_res["predicted_relationship"]
    tfidf_conf = tf_res["confidence"]

    # Baseline lexical Jaccard
    w1, w2 = set(payload.text_1.lower().split()), set(payload.text_2.lower().split())
    jaccard = len(w1 & w2) / len(w1 | w2) if (w1 | w2) else 0.0

    # 2. Real Sentence-BERT Inference
    t1 = time.time()
    sbert = get_sentence_bert_model()
    sb_res = sbert.predict_pair(payload.text_1, payload.text_2)
    sbert_latency = round((time.time() - t1) * 1000, 2)
    sbert_score = sb_res["similarity_score"]
    sbert_class = sb_res["predicted_relationship"]
    sbert_conf = sb_res["confidence"]

    # 3. Real Cross-Encoder Inference
    t2 = time.time()
    ce = get_cross_encoder_model()
    ce_res = ce.predict_pair(payload.text_1, payload.text_2)
    ce_latency = round((time.time() - t2) * 1000, 2)
    ce_score = ce_res["similarity_score"]
    ce_class = ce_res["predicted_relationship"]
    ce_conf = ce_res["confidence"]

    return ModelLaboratoryComparisonResponse(
        results=[
            SingleModelComparisonResult(
                model_id="tfidf_baseline",
                model_name="TF-IDF Baseline",
                similarity_score=round(tfidf_score, 3),
                latency_ms=max(0.5, tfidf_latency),
                classification=tfidf_class,
                confidence=tfidf_conf,
                notes=f"Sublinear TF-IDF n-gram matching (threshold: {tf_res['threshold']}). Fast lexical baseline."
            ),
            SingleModelComparisonResult(
                model_id="sentence_bert",
                model_name="Sentence-BERT (MiniLM-L12)",
                similarity_score=round(sbert_score, 3),
                latency_ms=max(1.0, sbert_latency),
                classification=sbert_class,
                confidence=sbert_conf,
                notes=f"Dense 384-d multilingual embedding cosine distance (threshold: {sb_res['threshold']}). Captures deep semantic equivalence."
            ),
            SingleModelComparisonResult(
                model_id="cross_encoder",
                model_name="Cross-Encoder Reranker",
                similarity_score=round(ce_score, 3),
                latency_ms=max(2.0, ce_latency),
                classification=ce_class,
                confidence=ce_conf,
                notes=f"Joint cross-attention over concatenated tokens (threshold: {ce_res['threshold']}). Resolves topical false-positives."
            )
        ]
    )
