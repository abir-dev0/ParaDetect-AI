import re
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from app.utils.text_processor import split_into_sentences, clean_text
from app.models.sentence_bert import get_sentence_bert_model
from app.schemas.comparison import SentenceAlignment, EvidenceBreakdown

class ExplainabilityEngine:
    """
    Explainable AI (XAI) Engine for ParaDetect AI+.
    
    Generates transparent, evidence-based explanations grounded in:
    1. Sentence-level semantic alignment matrix
    2. Verbatim matching n-gram sequences
    3. Reformulated / paraphrased sentence pairs
    4. Shared technical concepts and domain entities
    5. Altered or substituted expressions
    6. Structural condensation or expansion metrics
    
    Adheres strictly to research integrity: explanations reflect observable
    linguistic evidence without fabricated or hallucinated reasoning.
    """

    def __init__(self):
        self.sbert = get_sentence_bert_model()

    def generate_explanation_report(
        self,
        text_1: str,
        text_2: str,
        prediction_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Synthesizes a complete explainability report.
        """
        sents_1 = split_into_sentences(text_1)
        sents_2 = split_into_sentences(text_2)

        # 1. Compute Sentence Alignments
        aligned_sentences = self._compute_sentence_alignments(sents_1, sents_2)

        # 2. Extract Verbatim Matching Spans
        verbatim_spans = self._extract_verbatim_matching_spans(text_1, text_2)

        # 3. Extract Shared Concepts & Named Entities
        shared_concepts = self._extract_shared_concepts(text_1, text_2)

        # 4. Identify Altered / Reformulated Expressions
        altered_expressions = self._identify_altered_expressions(aligned_sentences)

        # 5. Structural & Statistical Indicators
        feat = prediction_result.get("features", {})
        sem_sim = feat.get("sbert_similarity", 0.0)
        lex_sim = feat.get("lexical_jaccard", 0.0)
        divergence = feat.get("lexical_semantic_divergence", 0.0)
        len_ratio = feat.get("length_ratio", 1.0)
        is_cross = prediction_result.get("is_cross_lingual", False)
        pred_rel = prediction_result.get("predicted_relationship", "Unknown")
        confidence = prediction_result.get("confidence", 0.0)
        decision = prediction_result.get("decision", "Uncertain")

        # 6. Generate Academic Evidence Narrative
        narrative = self._generate_evidence_narrative(
            predicted_relationship=pred_rel,
            decision=decision,
            confidence=confidence,
            semantic_sim=sem_sim,
            lexical_sim=lex_sim,
            divergence=divergence,
            length_ratio=len_ratio,
            is_cross_lingual=is_cross,
            shared_concepts=shared_concepts,
            aligned_count=len([a for a in aligned_sentences if a.similarity >= 0.65]),
            verbatim_count=len(verbatim_spans)
        )

        evidence_breakdown = EvidenceBreakdown(
            semantic_similarity=round(float(sem_sim), 3),
            lexical_similarity=round(float(lex_sim), 3),
            concept_preservation_score=round(float(feat.get("concept_overlap_ratio", 0.0)), 3),
            structural_similarity=round(float(len_ratio), 3),
            shared_concepts=shared_concepts[:10],
            altered_expressions=altered_expressions[:6],
            aligned_sentences=aligned_sentences
        )

        return {
            "evidence": evidence_breakdown,
            "explanation": narrative,
            "verbatim_matching_spans": verbatim_spans,
            "alignment_summary": {
                "total_source_sentences": len(sents_1),
                "total_target_sentences": len(sents_2),
                "strongly_aligned_pairs": len([a for a in aligned_sentences if a.similarity >= 0.75]),
                "moderately_aligned_pairs": len([a for a in aligned_sentences if 0.55 <= a.similarity < 0.75])
            }
        }

    def _compute_sentence_alignments(
        self,
        sents_1: List[str],
        sents_2: List[str]
    ) -> List[SentenceAlignment]:
        """
        Aligns each sentence in text_1 to its highest scoring counterpart in text_2.
        """
        if not sents_1 or not sents_2:
            return []

        matrix = self.sbert.compute_passage_similarities(sents_1, sents_2)
        alignments = []

        for i, s1 in enumerate(sents_1):
            if matrix.ndim == 2:
                best_j = int(np.argmax(matrix[i]))
                sim = float(matrix[i, best_j])
            else:
                best_j = 0
                sim = float(matrix)

            s2 = sents_2[best_j]

            # Determine alignment type based on semantic similarity and lexical overlap
            w1 = set(re.findall(r"\b\w+\b", s1.lower()))
            w2 = set(re.findall(r"\b\w+\b", s2.lower()))
            lex = len(w1 & w2) / len(w1 | w2) if (w1 | w2) else 0.0

            if sim >= 0.85 and lex >= 0.70:
                align_type = "direct"
            elif sim >= 0.70 and lex < 0.40:
                align_type = "paraphrase"
            elif sim >= 0.60:
                align_type = "structural_change"
            else:
                align_type = "unrelated"

            alignments.append(SentenceAlignment(
                sentence_1=s1,
                sentence_2=s2,
                similarity=round(sim, 3),
                alignment_type=align_type
            ))

        return alignments

    def _extract_verbatim_matching_spans(
        self,
        text_1: str,
        text_2: str,
        min_words: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Extracts contiguous matching word n-grams (3+ words) between text_1 and text_2.
        """
        words_1 = re.findall(r"\b\w+\b", text_1.lower())
        words_2 = re.findall(r"\b\w+\b", text_2.lower())

        matches = []
        n1, n2 = len(words_1), len(words_2)

        i = 0
        while i < n1 - min_words + 1:
            best_match_len = 0
            best_match_phrase = ""
            for j in range(n2 - min_words + 1):
                k = 0
                while (i + k < n1) and (j + k < n2) and (words_1[i + k] == words_2[j + k]):
                    k += 1
                if k >= min_words and k > best_match_len:
                    best_match_len = k
                    best_match_phrase = " ".join(words_1[i:i + k])

            if best_match_len >= min_words:
                matches.append({
                    "matching_text": best_match_phrase,
                    "word_count": best_match_len,
                    "start_token_index": i
                })
                i += best_match_len
            else:
                i += 1

        return matches[:8]

    def _extract_shared_concepts(self, text_1: str, text_2: str) -> List[str]:
        """
        Identifies shared domain concepts, capitalized entities, and technical terms.
        """
        # Find informative words (>4 characters, non-stopwords)
        stopwords = {
            "about", "above", "after", "again", "against", "all", "and", "any", "are",
            "because", "been", "before", "being", "between", "both", "but", "by", "can",
            "could", "did", "does", "doing", "down", "during", "each", "few", "for", "from",
            "further", "had", "has", "have", "having", "her", "here", "hers", "herself", "him",
            "himself", "his", "how", "into", "its", "itself", "just", "more", "most", "other",
            "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should", "some",
            "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there",
            "these", "they", "this", "those", "through", "too", "under", "until", "very", "was",
            "were", "what", "when", "where", "which", "while", "who", "whom", "why", "with", "would",
            "dans", "pour", "avec", "cette", "sont", "leur", "comme", "mais", "plus", "tout", "nous", "vous"
        }

        w1 = {w.lower() for w in re.findall(r"\b[A-Za-zÀ-ÿ]{4,}\b", text_1) if w.lower() not in stopwords}
        w2 = {w.lower() for w in re.findall(r"\b[A-Za-zÀ-ÿ]{4,}\b", text_2) if w.lower() not in stopwords}

        shared = sorted(list(w1 & w2), key=lambda x: -len(x))
        return shared

    def _extract_candidate_phrases(self, sentence: str) -> List[str]:
        """
        Extracts meaningful clause/phrase chunks from a sentence for semantic alignment,
        splitting on punctuation and common syntactic connectors.
        """
        cleaned = clean_text(sentence)
        if not cleaned:
            return []

        # Split on punctuation and common FR/EN prepositional/conjunctive connectors
        raw_parts = re.split(
            r"[,;:\(\)]|\b(?:pour|avec|par|grâce à|à partir de|au sein de|afin de|sur|dans|et|and|for|with|from|using|via|by|to)\b",
            cleaned,
            flags=re.IGNORECASE,
        )
        phrases: List[str] = []
        seen = set()
        for part in raw_parts:
            p = part.strip(" .!?\"'«»-")
            words = re.findall(r"\b[A-Za-zÀ-ÿ0-9\-]+\b", p)
            # Keep phrases with 2-8 words so we compare expressions rather than isolated tokens
            if 2 <= len(words) <= 8:
                low = p.lower()
                if low not in seen:
                    seen.add(low)
                    phrases.append(p)
        return phrases

    def _identify_altered_expressions(
        self,
        alignments: List[SentenceAlignment]
    ) -> List[Dict[str, str]]:
        """
        Discovers semantically equivalent phrases that were reworded in paraphrased sentence pairs.
        Uses Sentence-BERT phrase-level similarity rather than arbitrary token pairing.
        """
        altered: List[Dict[str, str]] = []
        seen_pairs = set()

        for align in alignments:
            if align.alignment_type not in ["paraphrase", "structural_change"]:
                continue

            phrases_1 = self._extract_candidate_phrases(align.sentence_1)
            phrases_2 = self._extract_candidate_phrases(align.sentence_2)
            if not phrases_1 or not phrases_2:
                continue

            sim_matrix = self.sbert.compute_passage_similarities(phrases_1, phrases_2)
            if sim_matrix.size == 0:
                continue
            if sim_matrix.ndim == 1:
                sim_matrix = sim_matrix.reshape(len(phrases_1), len(phrases_2))

            # Collect candidate pairs above semantic threshold and not lexically identical
            candidates: List[Tuple[float, str, str]] = []
            for i, p1 in enumerate(phrases_1):
                w1 = set(re.findall(r"\b[A-Za-zÀ-ÿ0-9]+\b", p1.lower()))
                for j, p2 in enumerate(phrases_2):
                    sim = float(sim_matrix[i, j])
                    if sim < 0.55:
                        continue
                    w2 = set(re.findall(r"\b[A-Za-zÀ-ÿ0-9]+\b", p2.lower()))
                    jac = len(w1 & w2) / len(w1 | w2) if (w1 | w2) else 0.0
                    if jac < 0.70:
                        candidates.append((sim, p1, p2))

            # Greedy 1-to-1 matching by highest semantic similarity
            candidates.sort(key=lambda x: -x[0])
            used_1, used_2 = set(), set()
            for sim, p1, p2 in candidates:
                if p1 in used_1 or p2 in used_2:
                    continue
                pair_key = (p1.lower(), p2.lower())
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                used_1.add(p1)
                used_2.add(p2)
                altered.append({"original": p1, "replacement": p2})

        return altered

    def _generate_evidence_narrative(
        self,
        predicted_relationship: str,
        decision: str,
        confidence: float,
        semantic_sim: float,
        lexical_sim: float,
        divergence: float,
        length_ratio: float,
        is_cross_lingual: bool,
        shared_concepts: List[str],
        aligned_count: int,
        verbatim_count: int
    ) -> str:
        """
        Creates a coherent, objective, well-structured French explanation.
        """
        conf_pct = round(confidence * 100, 1)
        sem_pct = round(semantic_sim * 100, 1)
        lex_pct = round(lexical_sim * 100, 1)
        div_pct = round(divergence * 100, 1)
        concepts_str = ", ".join(shared_concepts[:4]) if shared_concepts else "aucun terme clé identique"

        rel_fr = {
            "Independent writing": "Rédaction originale indépendante",
            "Same topic but independently written": "Même sujet, rédaction indépendante",
            "Direct plagiarism": "Copie directe",
            "Human paraphrase": "Reformulation manuelle",
            "AI-generated paraphrase": "Reformulation sémantique (IA)",
            "Cross-lingual paraphrase": "Traduction-plagiat",
            "Summarized or structurally modified source": "Résumé ou refonte structurelle",
        }.get(predicted_relationship, predicted_relationship)

        decision_fr = {
            "Likely independent": "Aucun problème détecté",
            "Potential semantic reuse": "Réutilisation probable détectée",
            "Uncertain: human review recommended": "Vérification humaine recommandée",
        }.get(decision, decision)

        if is_cross_lingual or predicted_relationship == "Cross-lingual paraphrase":
            reason = (
                f"Les deux textes sont rédigés dans des langues différentes mais présentent une proximité de sens "
                f"{'forte' if semantic_sim >= 0.70 else 'modérée'} ({sem_pct}%) malgré un faible taux de mots identiques ({lex_pct}%)."
            )
        elif predicted_relationship == "Direct plagiarism":
            reason = (
                f"Un fort chevauchement de mots ({lex_pct}%) et {verbatim_count} séquence(s) identique(s) "
                f"confirment une similarité de sens élevée ({sem_pct}%), caractéristique d'une copie directe."
            )
        elif predicted_relationship == "AI-generated paraphrase":
            reason = (
                f"Forte proximité de sens ({sem_pct}%) accompagnée d'une reformulation importante "
                f"({div_pct}% d'écart lexical, seulement {lex_pct}% de mots identiques). "
                f"Les notions principales sont conservées ({concepts_str}) avec une formulation entièrement réécrite."
            )
        elif predicted_relationship == "Human paraphrase":
            reason = (
                f"Forte proximité de sens ({sem_pct}%) avec {lex_pct}% de mots identiques. "
                f"{aligned_count} phrase(s) alignée(s) présentent des remplacements par synonymes et une réorganisation de la structure."
            )
        elif predicted_relationship == "Summarized or structurally modified source":
            reason = (
                f"Le rapport de longueur est de {round(length_ratio, 2)}, indiquant une condensation du texte "
                f"tout en conservant les idées centrales ({concepts_str}) avec {sem_pct}% de similarité de sens."
            )
        elif predicted_relationship == "Same topic but independently written":
            reason = (
                f"Des notions communes ({concepts_str}) créent une proximité de sens ({sem_pct}%) avec {lex_pct}% de mots identiques, "
                f"sans séquences copiées. L'origine commune ne peut pas être confirmée sur la seule base des mots."
            )
        else:
            if semantic_sim >= 0.70:
                reason = (
                    f"Forte similarité de sens ({sem_pct}%) malgré un faible taux de mots identiques ({lex_pct}%). "
                    f"Les deux passages expriment des idées très proches avec des formulations différentes, "
                    f"sans qu'il soit possible d'établir avec certitude la source d'origine."
                )
            elif semantic_sim >= 0.40:
                reason = (
                    f"Similarité de sens modérée ({sem_pct}%) et faible chevauchement de mots ({lex_pct}%). "
                    f"Les textes abordent des éléments proches sans preuve concluante de réutilisation."
                )
            else:
                reason = (
                    f"Faible similarité de sens ({sem_pct}%) et peu de mots identiques ({lex_pct}%), "
                    f"indiquant une rédaction indépendante."
                )

        summary = (
            f"Catégorie : {rel_fr} (confiance : {conf_pct}%)\n"
            f"Décision : {decision_fr}\n"
            f"Analyse : {reason}\n"
            f"Indicateurs : {sem_pct}% de sens commun · {lex_pct}% de mots identiques · {aligned_count} phrase(s) alignée(s)\n"
            f"Remarque : Ce résultat fournit des indices d'analyse linguistique et ne constitue pas un jugement juridique."
        )
        return summary

_EXPLAINABILITY_INSTANCE: Optional[ExplainabilityEngine] = None

def get_explainability_engine() -> ExplainabilityEngine:
    global _EXPLAINABILITY_INSTANCE
    if _EXPLAINABILITY_INSTANCE is None:
        _EXPLAINABILITY_INSTANCE = ExplainabilityEngine()
    return _EXPLAINABILITY_INSTANCE
