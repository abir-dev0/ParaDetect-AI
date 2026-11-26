from typing import List, Dict, Any, Optional
import numpy as np
from app.models.sentence_bert import SentenceBertModel, get_sentence_bert_model
from app.models.cross_encoder import CrossEncoderModel, get_cross_encoder_model

class TwoStageRetrieverReranker:
    """
    Two-Stage Semantic Plagiarism Detection Architecture:
    Stage 1: Fast Candidate Retrieval via Multilingual Sentence-BERT (Bi-Encoder).
             Encodes query passage and compares against all indexed corpus passages
             using vector inner-products to retrieve Top-K candidates in O(N) or sub-linear time.
    Stage 2: Deep Cross-Encoder Reranking.
             Performs full joint cross-attention [CLS] query [SEP] candidate [SEP]
             over the Top-K candidates, resolving topical ambiguities and scoring semantic reuse.
    """

    def __init__(
        self,
        retriever: Optional[SentenceBertModel] = None,
        reranker: Optional[CrossEncoderModel] = None
    ):
        self.retriever = retriever or get_sentence_bert_model()
        self.reranker = reranker or get_cross_encoder_model()

    def retrieve_and_rerank(
        self,
        query_passage: str,
        corpus_passages: List[str],
        corpus_metadata: Optional[List[Dict[str, Any]]] = None,
        retrieval_top_k: int = 10,
        rerank_top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Executes complete two-stage pipeline on a query passage against a reference corpus.
        """
        if not query_passage or not corpus_passages:
            return []

        # --- Stage 1: Sentence-BERT Bi-Encoder Candidate Retrieval ---
        query_emb = self.retriever.encode([query_passage], normalize=True)[0]
        corpus_embs = self.retriever.encode(corpus_passages, normalize=True)

        # Dot product of normalized vectors = Cosine similarity
        sbert_sims = np.dot(corpus_embs, query_emb)
        sbert_sims = np.clip(sbert_sims, 0.0, 1.0)

        # Retrieve Top-K candidate indices
        top_k_indices = np.argsort(sbert_sims)[::-1][:min(retrieval_top_k, len(corpus_passages))]

        candidate_passages = [corpus_passages[i] for i in top_k_indices]
        candidate_meta = [
            (corpus_metadata[i] if corpus_metadata and i < len(corpus_metadata) else {})
            for i in top_k_indices
        ]
        candidate_sbert_scores = [float(sbert_sims[i]) for i in top_k_indices]

        # Attach retrieval stage scores into metadata
        for meta, sbert_score in zip(candidate_meta, candidate_sbert_scores):
            meta["sbert_retrieval_score"] = round(sbert_score, 4)

        # --- Stage 2: Cross-Encoder Joint Attention Reranking ---
        reranked_results = self.reranker.rerank_candidates(
            query=query_passage,
            candidate_passages=candidate_passages,
            candidate_metadata=candidate_meta,
            top_k=rerank_top_k
        )

        return reranked_results
