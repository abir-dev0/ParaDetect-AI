from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends
from sqlalchemy.orm import Session
from typing import List, Dict, Any, Optional
from datetime import datetime

from app.database.session import get_db
from app.database.models import DocumentAnalysisRecord, SourceDocumentRecord
from app.schemas.document import DocumentUploadResponse, DocumentAnalysisResponse, PassageMatch
from app.services.document_extractor import extract_text_from_bytes
from app.services.document_scanner import get_document_scanner

router = APIRouter()

@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Validates uploaded file (PDF, DOCX, TXT) and extracts text preview.
    """
    content = await file.read()
    filename = file.filename or "unknown.txt"

    try:
        text, metadata = extract_text_from_bytes(content, filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    scanner = get_document_scanner()
    chunks = scanner.chunker.chunk_document(text, document_name=filename)

    preview = text[:500] + ("..." if len(text) > 500 else "")

    return DocumentUploadResponse(
        filename=filename,
        file_type=metadata.get("file_type", "txt"),
        size_bytes=len(content),
        extracted_text_preview=preview,
        total_characters=len(text),
        estimated_passages=len(chunks)
    )

@router.post("/documents/analyze", response_model=DocumentAnalysisResponse)
async def analyze_document(
    file: UploadFile = File(...),
    include_web: bool = Form(True),
    db: Session = Depends(get_db)
):
    """
    Full Two-Stage Document-Level Analysis:
    1. Extracts text from PDF, DOCX, or TXT.
    2. Segments into overlapping sliding-window passages.
    3. Stage 1: S-BERT candidate retrieval against indexed academic corpus (+ optional free OpenAlex/Wikipedia discovery).
    4. Stage 2: Cross-Encoder reranking & 7-class Source-Aware classification.
    5. Saves analysis report in database and returns granular evidence.
    """
    content = await file.read()
    filename = file.filename or "uploaded_document.txt"

    try:
        text, metadata = extract_text_from_bytes(content, filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not text.strip():
        raise HTTPException(status_code=400, detail="Document contains no readable text.")

    scanner = get_document_scanner(db)
    scan_result = scanner.scan_document_text(
        text=text,
        filename=filename,
        file_type=metadata.get("file_type", "txt"),
        include_web=include_web,
    )

    # Persist report in database
    record = DocumentAnalysisRecord(
        filename=filename,
        file_type=metadata.get("file_type", "txt"),
        total_passages=scan_result["total_passages"],
        suspicious_passages_count=scan_result["suspicious_passages_count"],
        max_similarity=scan_result["max_similarity"],
        avg_similarity=scan_result["avg_similarity"],
        summary_verdict=scan_result["summary_verdict"],
        detailed_results=scan_result["matches"]
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    matches = [PassageMatch(**m) for m in scan_result["matches"]]

    return DocumentAnalysisResponse(
        id=record.id,
        filename=record.filename,
        file_type=record.file_type,
        total_passages=record.total_passages,
        suspicious_passages_count=record.suspicious_passages_count,
        max_similarity=record.max_similarity,
        avg_similarity=record.avg_similarity,
        summary_verdict=record.summary_verdict,
        web_discovery_enabled=scan_result.get("web_discovery_enabled", False),
        web_sources_found=scan_result.get("web_sources_found", 0),
        matches=matches,
        timestamp=record.created_at
    )

@router.get("/documents/corpus")
def list_corpus_documents(db: Session = Depends(get_db)):
    """Lists all reference documents in the active plagiarism detection corpus."""
    scanner = get_document_scanner(db)
    docs_summary = {}
    for p in scanner.corpus_passages:
        doc_name = p.document_name
        if doc_name not in docs_summary:
            docs_summary[doc_name] = {"filename": doc_name, "passages": 0, "total_words": 0}
        docs_summary[doc_name]["passages"] += 1
        docs_summary[doc_name]["total_words"] += p.word_count

    return {
        "total_corpus_passages": len(scanner.corpus_passages),
        "total_reference_documents": len(docs_summary),
        "documents": list(docs_summary.values())
    }

@router.post("/documents/corpus")
async def add_corpus_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """Uploads and indexes a new reference document into the comparison corpus."""
    content = await file.read()
    filename = file.filename or "corpus_doc.txt"

    try:
        text, metadata = extract_text_from_bytes(content, filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    scanner = get_document_scanner(db)
    indexed_chunks = scanner.add_document_to_corpus(filename=filename, text=text, db=db)

    return {
        "status": "success",
        "filename": filename,
        "indexed_passages": indexed_chunks,
        "total_corpus_passages": len(scanner.corpus_passages)
    }

@router.get("/documents/reports")
def list_analysis_reports(db: Session = Depends(get_db)):
    """Lists past document analysis reports."""
    records = db.query(DocumentAnalysisRecord).order_by(DocumentAnalysisRecord.created_at.desc()).limit(20).all()
    return [
        {
            "id": r.id,
            "filename": r.filename,
            "created_at": r.created_at,
            "total_passages": r.total_passages,
            "suspicious_passages_count": r.suspicious_passages_count,
            "max_similarity": r.max_similarity,
            "summary_verdict": r.summary_verdict
        }
        for r in records
    ]

@router.get("/documents/reports/{report_id}", response_model=DocumentAnalysisResponse)
def get_analysis_report(report_id: int, db: Session = Depends(get_db)):
    """Retrieves full detailed report for a previous document scan."""
    record = db.query(DocumentAnalysisRecord).filter_by(id=report_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Analysis report not found.")

    matches = [PassageMatch(**m) for m in (record.detailed_results or [])]

    return DocumentAnalysisResponse(
        id=record.id,
        filename=record.filename,
        file_type=record.file_type,
        total_passages=record.total_passages,
        suspicious_passages_count=record.suspicious_passages_count,
        max_similarity=record.max_similarity,
        avg_similarity=record.avg_similarity,
        summary_verdict=record.summary_verdict,
        web_discovery_enabled=scan_result.get("web_discovery_enabled", False),
        web_sources_found=scan_result.get("web_sources_found", 0),
        matches=matches,
        timestamp=record.created_at
    )
