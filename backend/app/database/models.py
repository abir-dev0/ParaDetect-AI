from sqlalchemy import Column, Integer, String, Float, DateTime, Text, JSON, Boolean
from datetime import datetime
from app.database.session import Base

class TextComparisonRecord(Base):
    __tablename__ = "text_comparisons"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    
    text_1 = Column(Text, nullable=False)
    text_2 = Column(Text, nullable=False)
    language_1 = Column(String(10), default="en")
    language_2 = Column(String(10), default="en")
    
    model_name = Column(String(50), default="sentence_bert")
    similarity_score = Column(Float, nullable=False)
    lexical_similarity = Column(Float, default=0.0)
    
    predicted_label = Column(Integer, default=0)
    predicted_relationship = Column(String(100), nullable=False)
    confidence = Column(Float, nullable=False)
    uncertainty = Column(Float, default=0.0)
    
    decision = Column(String(50), default="Likely independent")  # Likely independent, Potential semantic reuse, Uncertain: human review recommended
    
    class_probabilities = Column(JSON, nullable=True)
    evidence_breakdown = Column(JSON, nullable=True)
    explanation = Column(Text, nullable=True)

class DocumentAnalysisRecord(Base):
    __tablename__ = "document_analyses"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    
    filename = Column(String(255), nullable=False)
    file_type = Column(String(20), nullable=False)
    total_passages = Column(Integer, default=0)
    suspicious_passages_count = Column(Integer, default=0)
    max_similarity = Column(Float, default=0.0)
    avg_similarity = Column(Float, default=0.0)
    
    summary_verdict = Column(String(100), default="Clean")
    detailed_results = Column(JSON, nullable=True)

class SourceDocumentRecord(Base):
    __tablename__ = "source_documents"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    filename = Column(String(255), nullable=False, unique=True, index=True)
    title = Column(String(255), nullable=True)
    file_type = Column(String(20), default="txt")
    raw_text = Column(Text, nullable=False)
    passage_count = Column(Integer, default=0)
    word_count = Column(Integer, default=0)
    is_built_in = Column(Boolean, default=False)
