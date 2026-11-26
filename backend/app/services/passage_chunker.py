import re
from typing import List, Dict, Any
from app.utils.text_processor import split_into_sentences

class PassageChunk:
    def __init__(
        self,
        passage_id: int,
        text: str,
        start_sentence_idx: int,
        end_sentence_idx: int,
        word_count: int,
        document_name: str = ""
    ):
        self.passage_id = passage_id
        self.text = text
        self.start_sentence_idx = start_sentence_idx
        self.end_sentence_idx = end_sentence_idx
        self.word_count = word_count
        self.document_name = document_name

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passage_id": self.passage_id,
            "text": self.text,
            "start_sentence_idx": self.start_sentence_idx,
            "end_sentence_idx": self.end_sentence_idx,
            "word_count": self.word_count,
            "document_name": self.document_name
        }

class SlidingWindowPassageChunker:
    """
    Sentence-boundary-preserving sliding window passage chunker.
    Avoids comparing entire long documents by decomposing them into
    overlapping contextual passages.
    """

    def __init__(
        self,
        target_words_per_passage: int = 120,
        overlap_words: int = 40,
        min_words_per_passage: int = 25
    ):
        self.target_words = target_words_per_passage
        self.overlap_words = overlap_words
        self.min_words = min_words_per_passage

    def chunk_document(self, text: str, document_name: str = "") -> List[PassageChunk]:
        """
        Chunks text into overlapping passages adhering strictly to sentence boundaries.
        """
        if not text or not text.strip():
            return []

        sentences = split_into_sentences(text)
        if not sentences:
            return []

        # Count words per sentence
        sent_word_counts = [len(re.findall(r"\b\w+\b", s)) for s in sentences]
        total_sents = len(sentences)

        chunks: List[PassageChunk] = []
        start_idx = 0
        passage_num = 1

        while start_idx < total_sents:
            current_words = 0
            end_idx = start_idx

            # Accumulate full sentences until reaching target word count
            while end_idx < total_sents and (current_words < self.target_words or (end_idx - start_idx) < 1):
                current_words += sent_word_counts[end_idx]
                end_idx += 1

            chunk_sents = sentences[start_idx:end_idx]
            chunk_text = " ".join(chunk_sents).strip()

            if current_words >= self.min_words or not chunks:
                chunks.append(PassageChunk(
                    passage_id=passage_num,
                    text=chunk_text,
                    start_sentence_idx=start_idx,
                    end_sentence_idx=end_idx - 1,
                    word_count=current_words,
                    document_name=document_name
                ))
                passage_num += 1

            if end_idx >= total_sents:
                break

            # Calculate step forward respecting word overlap
            accumulated_overlap = 0
            step_back_idx = end_idx - 1
            while step_back_idx > start_idx and accumulated_overlap + sent_word_counts[step_back_idx] <= self.overlap_words:
                accumulated_overlap += sent_word_counts[step_back_idx]
                step_back_idx -= 1

            next_start = max(start_idx + 1, step_back_idx + 1)
            start_idx = next_start

        return chunks
