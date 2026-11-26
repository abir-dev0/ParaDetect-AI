from .text_processor import (
    clean_text,
    detect_language,
    split_into_sentences,
    generate_sliding_window_passages,
    LANG_EN,
    LANG_FR,
    LANG_AR
)

__all__ = [
    "clean_text",
    "detect_language",
    "split_into_sentences",
    "generate_sliding_window_passages",
    "LANG_EN",
    "LANG_FR",
    "LANG_AR"
]
