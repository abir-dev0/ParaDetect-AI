import io
import re
from typing import Tuple, Dict, Any, Optional

def extract_text_from_bytes(content: bytes, filename: str) -> Tuple[str, Dict[str, Any]]:
    """
    Extracts plain text and metadata from PDF, DOCX, or TXT file bytes.
    """
    ext = filename.split(".")[-1].lower() if "." in filename else "txt"
    metadata: Dict[str, Any] = {
        "filename": filename,
        "file_type": ext,
        "size_bytes": len(content)
    }

    if ext == "txt":
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("latin-1", errors="ignore")
        metadata["pages"] = 1

    elif ext == "pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(content))
            pages_text = []
            for i, page in enumerate(reader.pages):
                extracted = page.extract_text()
                if extracted:
                    pages_text.append(extracted)
            text = "\n\n".join(pages_text)
            metadata["pages"] = len(reader.pages)
        except Exception as e:
            text = f"[PDF Extraction Error: {e}]"
            metadata["error"] = str(e)
            metadata["pages"] = 0

    elif ext in ["docx", "doc"]:
        try:
            import docx
            doc = docx.Document(io.BytesIO(content))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            text = "\n\n".join(paragraphs)
            metadata["paragraphs"] = len(paragraphs)
        except Exception as e:
            text = f"[DOCX Extraction Error: {e}]"
            metadata["error"] = str(e)

    else:
        raise ValueError(f"Unsupported file format '.{ext}'. Supported formats are: PDF, DOCX, TXT.")

    clean = _clean_extracted_text(text)
    metadata["character_count"] = len(clean)
    metadata["word_count"] = len(clean.split())

    return clean, metadata

def _clean_extracted_text(text: str) -> str:
    """Normalizes whitespace and removes unprintable control characters."""
    if not text:
        return ""
    # Normalize multiple line breaks and carriage returns
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\r", "\n", text)
    # Remove control characters except standard whitespace
    text = "".join(ch for ch in text if ch.isprintable() or ch in "\n\t")
    # Consolidate excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
