import re
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from sqlalchemy.orm import Session

from app.services.passage_chunker import SlidingWindowPassageChunker, PassageChunk
from app.services.document_extractor import extract_text_from_bytes
from app.services.web_source_discovery import FreeWebSourceDiscoverer
from app.models.sentence_bert import get_sentence_bert_model
from app.models.cross_encoder import get_cross_encoder_model
from app.models.source_aware import get_source_aware_model, CLASS_NAMES
from app.models.explainability import get_explainability_engine
from app.schemas.document import PassageMatch, DocumentAnalysisResponse
from app.database.models import SourceDocumentRecord

# Canonical academic corpus documents spanning diverse domains
BUILTIN_CORPUS_DOCUMENTS = [
    {
        "filename": "Quantum_Computing_Principles.txt",
        "title": "Principles of Quantum Computation and Qubit Superposition",
        "text": (
            "Quantum computing exploits quantum mechanical phenomena such as superposition and entanglement "
            "to perform calculations exponentially faster than classical computers for specific problem classes. "
            "A qubit can exist in a superposition of states zero and one simultaneously. "
            "Quantum algorithms, such as Shor's algorithm for prime factorization and Grover's search algorithm, "
            "demonstrate computational supremacy. Quantum error correction and fault-tolerant physical implementations "
            "remain active frontiers in experimental quantum physics and solid-state engineering."
        )
    },
    {
        "filename": "Convolutional_Neural_Networks.txt",
        "title": "Hierarchical Representations in Convolutional Neural Networks",
        "text": (
            "Convolutional neural networks extract hierarchical spatial representations from visual inputs through localized receptive fields. "
            "By utilizing parameter sharing and spatial pooling, CNN architectures reduce parameter complexity while preserving translational invariance. "
            "Lower convolutional layers capture elementary visual features such as edges and textures, whereas deeper layers synthesize high-level semantic concepts. "
            "Backpropagation combined with stochastic gradient descent optimizes convolutional filter kernels across training datasets."
        )
    },
    {
        "filename": "CRISPR_Genomic_Engineering.txt",
        "title": "CRISPR-Cas9 Targeted Genomic Modifications",
        "text": (
            "The CRISPR-Cas9 endonuclease system enables precise site-specific genomic modifications in eukaryotic cellular organisms. "
            "Guided by a synthetic single guide RNA, the Cas9 enzyme induces targeted double-strand breaks at complementary chromosomal sequences. "
            "Cellular repair pathways, including non-homologous end joining and homology-directed repair, mediate gene knockouts or accurate nucleotide insertions. "
            "Therapeutic applications encompass genetic disorder remediation, agricultural biotechnology, and targeted cancer immunotherapies."
        )
    },
    {
        "filename": "Transformer_Architectures_NLP.txt",
        "title": "Attention Mechanisms and Transformer Architectures in NLP",
        "text": (
            "Transformer architectures dispense with recurrent connections and convolutions, relying entirely on multi-head self-attention mechanisms. "
            "Self-attention allows every token in an input sequence to dynamically attend to all other positions, capturing long-range linguistic dependencies. "
            "Positional encodings inject sequence order information into permutation-invariant representations. "
            "Pretrained language models based on transformer architectures achieve state-of-the-art results across machine translation, summarization, and semantic comprehension."
        )
    },
    {
        "filename": "Photovoltaic_Solar_Energy.txt",
        "title": "Perovskite Solar Cells and Photovoltaic Energy Conversion",
        "text": (
            "Photovoltaic solar cells convert incident solar photons directly into electrical direct current via the photoelectric effect. "
            "Halide perovskite materials have emerged as high-efficiency semiconductor absorbers owing to their tunable bandgaps and high charge-carrier mobilities. "
            "Electron and hole transport layers facilitate charge separation and collection at external electrode contacts. "
            "Current research emphasizes chemical stability under moisture, heat exposure, and large-scale roll-to-roll manufacturing viability."
        )
    }
]

_DOCUMENT_SCANNER_INSTANCE: Optional["DocumentScanner"] = None

class DocumentScanner:
    """
    Two-Stage Document-Level Plagiarism and Textual Reuse Scanner.
    
    1. Extracts text from multi-format files (PDF, DOCX, TXT).
    2. Decomposes query documents into overlapping sliding-window passages.
    3. Stage 1: Fast candidate retrieval against indexed reference corpus via Sentence-BERT.
    4. Stage 2: Deep joint reranking (Cross-Encoder) and 7-class Source-Aware classification.
    5. Generates granular evidence-backed report highlighting suspicious passages.
    """

    def __init__(self, db: Optional[Session] = None):
        self.chunker = SlidingWindowPassageChunker(target_words_per_passage=100, overlap_words=35)
        self.sbert = get_sentence_bert_model()
        self.cross_enc = get_cross_encoder_model()
        self.source_aware = get_source_aware_model()
        self.xai = get_explainability_engine()

        self.corpus_passages: List[PassageChunk] = []
        self.corpus_embeddings: Optional[np.ndarray] = None
        self.web_discoverer = FreeWebSourceDiscoverer()
        self._initialize_corpus(db)

    def _initialize_corpus(self, db: Optional[Session] = None):
        """Indexes builtin academic reference documents and database records."""
        self.corpus_passages = []
        
        # 1. Index built-in reference documents
        for doc in BUILTIN_CORPUS_DOCUMENTS:
            chunks = self.chunker.chunk_document(doc["text"], document_name=doc["filename"])
            self.corpus_passages.extend(chunks)

        # 2. Index any custom documents from DB if provided
        if db is not None:
            try:
                db_docs = db.query(SourceDocumentRecord).all()
                for d in db_docs:
                    chunks = self.chunker.chunk_document(d.raw_text, document_name=d.filename)
                    self.corpus_passages.extend(chunks)
            except Exception as e:
                print(f"[!] Warning reading custom corpus from DB: {e}")

        # Precompute dense embeddings for entire corpus
        if self.corpus_passages:
            texts = [c.text for c in self.corpus_passages]
            self.corpus_embeddings = self.sbert.encode(texts, normalize=True)
            print(f"[+] DocumentScanner initialized: {len(self.corpus_passages)} corpus passages indexed.")
        else:
            self.corpus_embeddings = np.zeros((0, self.sbert.embedding_dim), dtype=np.float32)

    def add_document_to_corpus(
        self,
        filename: str,
        text: str,
        title: Optional[str] = None,
        db: Optional[Session] = None
    ) -> int:
        """Adds a document to the reference corpus and updates passage index."""
        chunks = self.chunker.chunk_document(text, document_name=filename)
        if not chunks:
            return 0

        self.corpus_passages.extend(chunks)
        new_texts = [c.text for c in chunks]
        new_embs = self.sbert.encode(new_texts, normalize=True)

        if self.corpus_embeddings is not None and len(self.corpus_embeddings) > 0:
            self.corpus_embeddings = np.vstack([self.corpus_embeddings, new_embs])
        else:
            self.corpus_embeddings = new_embs

        # Persist to DB if session provided
        if db is not None:
            try:
                existing = db.query(SourceDocumentRecord).filter_by(filename=filename).first()
                if not existing:
                    rec = SourceDocumentRecord(
                        filename=filename,
                        title=title or filename,
                        file_type=filename.split(".")[-1].lower() if "." in filename else "txt",
                        raw_text=text,
                        passage_count=len(chunks),
                        word_count=len(text.split()),
                        is_built_in=False
                    )
                    db.add(rec)
                    db.commit()
            except Exception as e:
                db.rollback()
                print(f"[!] Warning persisting document to DB: {e}")

        return len(chunks)

    def scan_document_text(
        self,
        text: str,
        filename: str = "query_document.txt",
        file_type: str = "txt",
        retrieval_threshold: float = 0.38,
        top_k_candidates: int = 3,
        include_web: bool = False
    ) -> Dict[str, Any]:
        """
        Executes complete document-level plagiarism scan.
        Optionally queries free internet sources (OpenAlex & Wikipedia) when include_web=True.
        """
        query_passages = self.chunker.chunk_document(text, document_name=filename)
        if not query_passages:
            return {
                "filename": filename,
                "file_type": file_type,
                "total_passages": 0,
                "suspicious_passages_count": 0,
                "max_similarity": 0.0,
                "avg_similarity": 0.0,
                "summary_verdict": "Clean / Empty Document",
                "web_discovery_enabled": include_web,
                "web_sources_found": 0,
                "matches": []
            }

        # Encode query passages
        query_texts = [p.text for p in query_passages]
        query_embs = self.sbert.encode(query_texts, normalize=True)

        # Build active candidate corpus for this scan (local + optional free web sources)
        active_passages: List[PassageChunk] = list(self.corpus_passages)
        active_embeddings = self.corpus_embeddings
        source_meta_by_doc: Dict[str, Tuple[str, Optional[str]]] = {}
        web_sources_found = 0

        if include_web:
            web_chunks: List[PassageChunk] = []
            seen_web_urls = set()
            # Query up to 3 representative passages to keep latency low & respect free APIs
            for q_chunk in query_passages[:3]:
                discovered_docs = self.web_discoverer.discover_for_text(q_chunk.text)
                for wdoc in discovered_docs:
                    dedup_key = wdoc.url or wdoc.title
                    if dedup_key in seen_web_urls:
                        continue
                    seen_web_urls.add(dedup_key)
                    web_sources_found += 1
                    source_meta_by_doc[wdoc.title] = (wdoc.source_type, wdoc.url)
                    chunks = self.chunker.chunk_document(wdoc.text, document_name=wdoc.title)
                    web_chunks.extend(chunks)

            if web_chunks:
                web_embs = self.sbert.encode([c.text for c in web_chunks], normalize=True)
                active_passages.extend(web_chunks)
                if active_embeddings is not None and len(active_embeddings) > 0:
                    active_embeddings = np.vstack([active_embeddings, web_embs])
                else:
                    active_embeddings = web_embs

        matches: List[PassageMatch] = []
        similarities: List[float] = []

        has_corpus = active_embeddings is not None and len(active_embeddings) > 0

        for q_idx, q_chunk in enumerate(query_passages):
            best_match: Optional[PassageMatch] = None
            max_sim_for_passage = 0.0

            if has_corpus:
                # Stage 1: Dense Bi-Encoder Candidate Retrieval
                q_vec = query_embs[q_idx]
                cosine_scores = np.dot(active_embeddings, q_vec)
                top_indices = np.argsort(cosine_scores)[::-1][:top_k_candidates]

                # Filter by retrieval threshold
                valid_candidates = [
                    (idx, float(cosine_scores[idx]))
                    for idx in top_indices
                    if cosine_scores[idx] >= retrieval_threshold
                ]

                if valid_candidates:
                    # Stage 2: Cross-Encoder Reranking and Source-Aware 7-Class Classification
                    cand_pairs = [[q_chunk.text, active_passages[idx].text] for idx, _ in valid_candidates]
                    ce_scores = self.cross_enc.predict_pairs(cand_pairs)

                    # Select candidate with highest combined interaction
                    best_cand_pos = int(np.argmax(ce_scores))
                    best_cand_idx, sbert_score = valid_candidates[best_cand_pos]
                    best_cand_chunk = active_passages[best_cand_idx]
                    best_ce_score = float(ce_scores[best_cand_pos])

                    # Source-Aware 7-Class prediction
                    sa_pred = self.source_aware.predict(q_chunk.text, best_cand_chunk.text)
                    pred_rel = sa_pred["predicted_relationship"]
                    decision = sa_pred["decision"]
                    conf = sa_pred["confidence"]
                    features = sa_pred["features"]

                    # Explainability report
                    xai_report = self.xai.generate_explanation_report(q_chunk.text, best_cand_chunk.text, sa_pred)

                    max_sim_for_passage = max(sbert_score, best_ce_score)
                    similarities.append(max_sim_for_passage)

                    src_type, src_url = source_meta_by_doc.get(best_cand_chunk.document_name, ("local", None))

                    best_match = PassageMatch(
                        passage_id=q_chunk.passage_id,
                        passage_text=q_chunk.text,
                        source_document_name=best_cand_chunk.document_name,
                        source_url=src_url,
                        source_type=src_type,
                        matched_source_passage=best_cand_chunk.text,
                        similarity_score=round(float(sbert_score), 3),
                        lexical_similarity=round(float(features.get("lexical_jaccard", 0.0)), 3),
                        predicted_relationship=pred_rel,
                        decision=decision,
                        confidence=round(float(conf), 3),
                        evidence={
                            "cross_encoder_score": round(best_ce_score, 3),
                            "shared_concepts": xai_report["evidence"].shared_concepts[:6],
                            "divergence": round(float(features.get("lexical_semantic_divergence", 0.0)), 3),
                            "explanation": xai_report["explanation"],
                            "verbatim_spans": xai_report["verbatim_matching_spans"]
                        }
                    )

            if best_match is None:
                # Independent writing
                similarities.append(0.0)
                best_match = PassageMatch(
                    passage_id=q_chunk.passage_id,
                    passage_text=q_chunk.text,
                    source_document_name="None (Corpus Clean)",
                    source_url=None,
                    source_type="local",
                    matched_source_passage="No significant similarity detected across reference corpus.",
                    similarity_score=0.0,
                    lexical_similarity=0.0,
                    predicted_relationship="Independent writing",
                    decision="Likely independent",
                    confidence=0.95,
                    evidence={"shared_concepts": []}
                )

            matches.append(best_match)

        # Summary Metrics
        suspicious_count = len([m for m in matches if m.decision != "Likely independent"])
        max_sim = float(max(similarities)) if similarities else 0.0
        avg_sim = float(np.mean(similarities)) if similarities else 0.0

        if suspicious_count == 0:
            verdict = "Clean / Independent Writing"
        elif (suspicious_count / len(matches)) >= 0.35:
            verdict = "High Semantic Reuse Detected"
        else:
            verdict = "Moderate Topical Similarity / Review Recommended"

        return {
            "filename": filename,
            "file_type": file_type,
            "total_passages": len(matches),
            "suspicious_passages_count": suspicious_count,
            "max_similarity": round(max_sim, 3),
            "avg_similarity": round(avg_sim, 3),
            "summary_verdict": verdict,
            "web_discovery_enabled": include_web,
            "web_sources_found": web_sources_found,
            "matches": [m.model_dump() for m in matches]
        }

def get_document_scanner(db: Optional[Session] = None) -> DocumentScanner:
    global _DOCUMENT_SCANNER_INSTANCE
    if _DOCUMENT_SCANNER_INSTANCE is None:
        _DOCUMENT_SCANNER_INSTANCE = DocumentScanner(db)
    return _DOCUMENT_SCANNER_INSTANCE
