import re
from typing import List, Tuple

# Supported languages
LANG_EN = "en"
LANG_FR = "fr"
LANG_AR = "ar"

# Common French markers for lightweight fallback language identification
FRENCH_MARKERS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "et", "est", "dans", "en",
    "qui", "que", "pour", "avec", "sur", "ce", "cette", "ces", "par", "au", "aux", "sont",
    "nous", "vous", "ils", "elles", "grâce", "sein", "ainsi", "comme", "plus", "entre", "être", "avoir"
}

ENGLISH_MARKERS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "with",
    "and", "or", "of", "that", "this", "these", "those", "from", "by", "it", "they", "which", "using"
}

def clean_text(text: str) -> str:
    """Normalize whitespace and strip non-printable characters."""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def detect_language(text: str) -> str:
    """
    Lightweight, fast language detector for English, French, and Arabic.
    Detects Arabic via Unicode ranges and EN/FR via lexical marker frequencies.
    """
    if not text:
        return LANG_EN
        
    # Check Arabic unicode range (0600 - 06FF)
    arabic_chars = re.findall(r'[\u0600-\u06FF]', text)
    if len(arabic_chars) > len(text) * 0.15:
        return LANG_AR

    # Tokenize lowercase words
    words = re.findall(r'\b[a-zàâçéèêëîïôûùüÿñæœ]+\b', text.lower())
    if not words:
        return LANG_EN

    fr_hits = sum(1 for w in words if w in FRENCH_MARKERS)
    en_hits = sum(1 for w in words if w in ENGLISH_MARKERS)
    fr_diacritics = len(re.findall(r'[àâçéèêëîïôûùüÿæœ]', text.lower()))

    if (fr_hits + (1 if fr_diacritics >= 2 else 0)) > en_hits:
        return LANG_FR
    return LANG_EN

def split_into_sentences(text: str) -> List[str]:
    """
    Robust sentence boundary splitter handling abbreviations and punctuation.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []
    # Standard regex split on punctuation followed by space and capital letter or end
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\u0600-\u06FF"«])', cleaned)
    return [s.strip() for s in sentences if len(s.strip()) > 3]

def generate_sliding_window_passages(
    sentences: List[str], 
    window_size: int = 4, 
    overlap: int = 1
) -> List[str]:
    """
    Groups sentences into overlapping passages for document-level plagiarism scanning.
    """
    if not sentences:
        return []
    if len(sentences) <= window_size:
        return [" ".join(sentences)]
        
    step = max(1, window_size - overlap)
    passages = []
    for i in range(0, len(sentences), step):
        chunk = sentences[i:i + window_size]
        if chunk:
            passages.append(" ".join(chunk))
        if i + window_size >= len(sentences):
            break
    return passages
