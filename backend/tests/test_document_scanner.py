import io
import pytest
import docx
from pypdf import PdfWriter
from fastapi.testclient import TestClient

from app.main import app
from app.services.document_extractor import extract_text_from_bytes
from app.services.passage_chunker import SlidingWindowPassageChunker
from app.services.document_scanner import DocumentScanner, get_document_scanner

client = TestClient(app)

def test_document_extractor_txt():
    sample_text = "This is a sample research document.\nIt contains multiple academic lines."
    content = sample_text.encode("utf-8")
    extracted, meta = extract_text_from_bytes(content, "sample.txt")
    assert meta["file_type"] == "txt"
    assert "sample research document" in extracted

def test_document_extractor_docx():
    # Build in-memory docx
    doc = docx.Document()
    doc.add_paragraph("First paragraph discussing deep convolutional networks.")
    doc.add_paragraph("Second paragraph addressing pooling and filter kernels.")
    bio = io.BytesIO()
    doc.save(bio)
    bio.seek(0)

    extracted, meta = extract_text_from_bytes(bio.read(), "networks.docx")
    assert meta["file_type"] == "docx"
    assert "convolutional networks" in extracted
    assert "pooling and filter" in extracted

def test_sliding_window_passage_chunker():
    chunker = SlidingWindowPassageChunker(target_words_per_passage=18, overlap_words=6, min_words_per_passage=5)
    text = (
        "Sentence one discusses natural language processing and token embeddings. "
        "Sentence two introduces deep transformer models with self-attention. "
        "Sentence three explains bidirectional encoder representations. "
        "Sentence four outlines masked language modeling objectives. "
        "Sentence five evaluates cross-lingual generalization on academic benchmarks."
    )
    chunks = chunker.chunk_document(text, "nlp_study.txt")
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.passage_id > 0
        assert chunk.word_count > 0
        assert len(chunk.text) > 20

def test_document_scanner_clean_independent_doc():
    scanner = get_document_scanner()
    # Topic unrelated to STEM corpus (e.g. Renaissance art)
    independent_doc = (
        "The Italian Renaissance witnessed unprecedented flourishing in painting, sculpture, and classical philosophy. "
        "Florentine artists developed linear perspective and atmospheric depth techniques. "
        "Patrons such as the Medici family financed architectural masterpieces across Northern Italy."
    )
    result = scanner.scan_document_text(independent_doc, "renaissance_art.txt")
    assert result["total_passages"] >= 1
    assert result["suspicious_passages_count"] == 0
    assert "Clean" in result["summary_verdict"]

def test_document_scanner_detects_plagiarism():
    scanner = get_document_scanner()
    # Paraphrased version of the built-in Quantum Computing corpus document
    suspicious_doc = (
        "Quantum computing harnesses superposition and entanglement to execute operations exponentially faster than classical CPUs. "
        "A qubit occupies a superposition of states zero and one simultaneously. "
        "Quantum algorithms like Shor's algorithm demonstrate quantum computational supremacy."
    )
    result = scanner.scan_document_text(suspicious_doc, "student_physics_essay.txt")
    assert result["total_passages"] >= 1
    assert result["suspicious_passages_count"] >= 1
    assert result["max_similarity"] >= 0.70
    match = result["matches"][0]
    assert match["source_document_name"] == "Quantum_Computing_Principles.txt"
    assert match["decision"] != "Likely independent"

def test_api_document_upload_endpoint():
    file_content = b"Neural networks learn representations from training data."
    response = client.post(
        "/api/documents/upload",
        files={"file": ("neural.txt", file_content, "text/plain")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "neural.txt"
    assert data["file_type"] == "txt"
    assert data["estimated_passages"] >= 1

def test_api_document_analyze_endpoint():
    query_text = (
        "Quantum computing exploits superposition and entanglement "
        "to perform calculations exponentially faster than classical computers."
    )
    response = client.post(
        "/api/documents/analyze",
        files={"file": ("quantum_query.txt", query_text.encode("utf-8"), "text/plain")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "quantum_query.txt"
    assert data["total_passages"] >= 1
    assert len(data["matches"]) >= 1


def test_web_source_discovery_utilities_and_mocked_scan(monkeypatch):
    from app.services.web_source_discovery import (
        reconstruct_openalex_abstract,
        extract_search_query,
        detect_query_language,
        WebSourceDocument,
    )

    inverted = {"Transformer": [0], "models": [1], "use": [2], "attention.": [3]}
    assert reconstruct_openalex_abstract(inverted) == "Transformer models use attention."
    assert "Transformer" in extract_search_query("The Transformer models use self-attention mechanisms.")
    assert detect_query_language("Les réseaux de neurones sont très efficaces pour le traitement.") == "fr"
    assert detect_query_language("Neural networks learn representations from training data.") == "en"

    scanner = get_document_scanner()
    mock_web_doc = WebSourceDocument(
        source_type="openalex",
        title="OpenAlex: Deep Reinforcement Learning Survey (2023)",
        url="https://openalex.org/W123456789",
        text=(
            "Deep reinforcement learning combines artificial neural networks with reinforcement learning "
            "principles to enable software agents to learn optimal decision policies in complex environments."
        ),
    )
    monkeypatch.setattr(scanner.web_discoverer, "discover_for_text", lambda text: [mock_web_doc])

    query = (
        "Deep reinforcement learning combines artificial neural networks with reinforcement learning "
        "principles to enable software agents to learn optimal decision policies in complex environments."
    )
    result = scanner.scan_document_text(query, "rl_essay.txt", include_web=True)
    assert result["web_discovery_enabled"] is True
    assert result["web_sources_found"] == 1
    assert result["suspicious_passages_count"] >= 1
    match = result["matches"][0]
    assert match["source_type"] == "openalex"
    assert match["source_url"] == "https://openalex.org/W123456789"
    assert "OpenAlex:" in match["source_document_name"]

