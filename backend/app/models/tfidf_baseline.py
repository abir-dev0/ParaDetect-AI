import os
import re
import joblib
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, accuracy_score

# Standard stop words for English and French
ENGLISH_STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
    "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves",
    "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until",
    "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "with", "would", "you", "your", "yours", "yourself", "yourselves"
}

FRENCH_STOP_WORDS = {
    "alors", "au", "aucuns", "aussi", "autre", "avant", "avec", "avoir", "bon", "car", "ce",
    "cela", "ces", "ceux", "chaque", "ci", "comme", "comment", "dans", "des", "du", "dedans",
    "dehors", "depuis", "devrait", "doit", "donc", "dos", "droite", "début", "elle", "elles",
    "en", "encore", "essai", "est", "et", "eu", "fait", "faites", "fois", "font", "hors", "ici",
    "il", "ils", "je", "juste", "la", "le", "les", "leur", "là", "ma", "maintenant", "mais",
    "mes", "mien", "moins", "mon", "mot", "même", "ni", "nommés", "notre", "nous", "nouveaux",
    "ou", "où", "par", "parce", "pas", "peut", "peu", "plupart", "pour", "pourquoi", "quand",
    "que", "quel", "quelle", "quelles", "quels", "qui", "sa", "sans", "ses", "seulement", "si",
    "sien", "son", "sont", "sous", "soyez", "sujet", "sur", "ta", "tandis", "tellement", "tels",
    "tes", "ton", "tous", "tout", "trop", "très", "tu", "voient", "vont", "votre", "vous", "vu",
    "ça", "étaient", "état", "étions", "été", "être"
}

COMBINED_STOP_WORDS = list(ENGLISH_STOP_WORDS.union(FRENCH_STOP_WORDS))

def preprocess_text(text: str) -> str:
    """
    Multilingual preprocessing:
    - Normalizes case.
    - Handles French elisions (l'architecture -> architecture, d'un -> un).
    - Removes punctuation while preserving accented characters.
    - Normalizes excessive whitespace.
    """
    if not text:
        return ""
    text = text.lower()
    # Expand/strip French elisions: l', d', qu', n', s', c', j', m', t'
    text = re.sub(r"\b[ldqnsjcmt]['’]", " ", text)
    # Strip non-alphanumeric except accented latin
    text = re.sub(r"[^a-z0-9àâäéèêëîïôöùûüÿçœæ\s]", " ", text)
    # Normalize spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text

class TfidfBaselineModel:
    """
    Model 1: Multilingual TF-IDF baseline for plagiarism & semantic similarity detection.
    Features:
    - Sublinear term-frequency scaling.
    - Word unigrams and bigrams.
    - Exact cosine similarity.
    - Validation-calibrated decision threshold.
    """

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        threshold: float = 0.45
    ):
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.threshold = threshold
        self.vectorizer = TfidfVectorizer(
            preprocessor=preprocess_text,
            stop_words=COMBINED_STOP_WORDS,
            ngram_range=self.ngram_range,
            sublinear_tf=self.sublinear_tf,
            norm="l2",
            min_df=1
        )
        self.is_fitted = False

    def fit(self, texts: List[str]) -> "TfidfBaselineModel":
        """Fit the TF-IDF vocabulary on a collection of training texts."""
        clean_texts = [preprocess_text(t) for t in texts if t and len(t.strip()) > 0]
        if not clean_texts:
            raise ValueError("Cannot fit TF-IDF vectorizer on empty text collection.")
        self.vectorizer.fit(clean_texts)
        self.is_fitted = True
        return self

    def compute_similarity(self, text_1: str, text_2: str) -> float:
        """
        Compute cosine similarity between two texts.
        If the vectorizer is not fitted yet, fits on the input pair ad-hoc.
        """
        p1 = preprocess_text(text_1)
        p2 = preprocess_text(text_2)

        if not p1 or not p2:
            return 0.0

        if self.is_fitted:
            v1 = self.vectorizer.transform([p1])
            v2 = self.vectorizer.transform([p2])
        else:
            # Local fit on the pair
            tfidf = TfidfVectorizer(
                preprocessor=preprocess_text,
                stop_words=COMBINED_STOP_WORDS,
                ngram_range=self.ngram_range,
                sublinear_tf=self.sublinear_tf,
                norm="l2"
            )
            matrix = tfidf.fit_transform([p1, p2])
            v1 = matrix[0]
            v2 = matrix[1]

        score = float(cosine_similarity(v1, v2)[0][0])
        return max(0.0, min(1.0, score))

    def predict_pair(self, text_1: str, text_2: str) -> Dict[str, Any]:
        """
        Runs full inference on a text pair:
        - Computes cosine similarity.
        - Classifies binary verdict against calibrated threshold.
        - Estimates probability and confidence.
        """
        similarity = self.compute_similarity(text_1, text_2)
        is_plagiarized = similarity >= self.threshold

        # Probability calibration via sigmoid scaling relative to threshold
        # logit = 8.0 * (similarity - threshold)
        logit = 8.0 * (similarity - self.threshold)
        prob_plag = 1.0 / (1.0 + np.exp(-logit))
        confidence = float(max(prob_plag, 1.0 - prob_plag))

        if similarity < (self.threshold * 0.75):
            decision = "Likely independent"
            predicted_rel = "Independent writing"
        elif similarity < self.threshold:
            decision = "Likely independent"
            predicted_rel = "Same topic but independently written"
        elif similarity >= (self.threshold * 1.4):
            decision = "Potential semantic reuse"
            predicted_rel = "Direct plagiarism"
        else:
            decision = "Potential semantic reuse"
            predicted_rel = "Human paraphrase"

        return {
            "model_id": "tfidf_baseline",
            "model_name": "TF-IDF N-gram Baseline",
            "similarity_score": round(similarity, 4),
            "threshold": round(self.threshold, 4),
            "is_flagged": bool(is_plagiarized),
            "confidence": round(confidence, 4),
            "decision": decision,
            "predicted_relationship": predicted_rel,
            "probability_reuse": round(float(prob_plag), 4)
        }

    def calibrate_threshold(
        self,
        validation_pairs: List[Tuple[str, str, int]],
        threshold_range: Tuple[float, float] = (0.15, 0.75),
        steps: int = 60
    ) -> Dict[str, Any]:
        """
        Calibrates optimal binary threshold strictly on validation data to maximize F1-score.
        Binary target:
          - Label 0, 1 -> 0 (Negative: Independent or independent topic discussion)
          - Label 2, 3, 4, 5, 6 -> 1 (Positive: Any form of source reuse)
        """
        sims = []
        targets = []
        for t1, t2, label in validation_pairs:
            sim = self.compute_similarity(t1, t2)
            sims.append(sim)
            # Binary classification target: 1 if plagiarism/paraphrase, 0 if independent
            binary_target = 1 if label >= 2 else 0
            targets.append(binary_target)

        sims = np.array(sims)
        targets = np.array(targets)

        best_f1 = -1.0
        best_threshold = 0.45
        best_metrics = {}

        candidate_thresholds = np.linspace(threshold_range[0], threshold_range[1], steps)
        for cand in candidate_thresholds:
            preds = (sims >= cand).astype(int)
            prec, rec, f1, _ = precision_recall_fscore_support(targets, preds, average="binary", zero_division=0)
            acc = accuracy_score(targets, preds)

            if f1 > best_f1:
                best_f1 = f1
                best_threshold = float(cand)
                best_metrics = {
                    "accuracy": round(float(acc), 4),
                    "precision": round(float(prec), 4),
                    "recall": round(float(rec), 4),
                    "f1_score": round(float(f1), 4),
                    "optimal_threshold": round(float(cand), 4)
                }

        self.threshold = best_threshold
        try:
            auc = float(roc_auc_score(targets, sims))
        except Exception:
            auc = 0.5
        best_metrics["validation_roc_auc"] = round(auc, 4)
        return best_metrics

    def save(self, filepath: str):
        """Save the fitted model and parameters to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            "ngram_range": self.ngram_range,
            "sublinear_tf": self.sublinear_tf,
            "threshold": self.threshold,
            "is_fitted": self.is_fitted,
            "vectorizer": self.vectorizer
        }, filepath)

    @classmethod
    def load(cls, filepath: str) -> "TfidfBaselineModel":
        """Load a persisted TF-IDF model from disk."""
        data = joblib.load(filepath)
        model = cls(
            ngram_range=data["ngram_range"],
            sublinear_tf=data["sublinear_tf"],
            threshold=data["threshold"]
        )
        model.is_fitted = data["is_fitted"]
        model.vectorizer = data["vectorizer"]
        return model

_global_tfidf_model: Optional[TfidfBaselineModel] = None

def get_tfidf_model() -> TfidfBaselineModel:
    global _global_tfidf_model
    if _global_tfidf_model is None:
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "trained_models",
            "tfidf_model.joblib"
        )
        if os.path.exists(model_path):
            try:
                _global_tfidf_model = TfidfBaselineModel.load(model_path)
            except Exception:
                _global_tfidf_model = TfidfBaselineModel()
        else:
            _global_tfidf_model = TfidfBaselineModel()
    return _global_tfidf_model

