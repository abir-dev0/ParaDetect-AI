from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from typing import List
from app.database.session import get_db
from app.database.models import TextComparisonRecord
from app.schemas.comparison import ComparisonHistoryItem

router = APIRouter()

@router.get("/history", response_model=List[ComparisonHistoryItem])
def get_analysis_history(limit: int = 20, db: Session = Depends(get_db)):
    """
    Fetch recent text comparison logs for the dashboard history view.
    """
    records = db.query(TextComparisonRecord).order_by(TextComparisonRecord.created_at.desc()).limit(limit).all()
    results = []
    for r in records:
        results.append(ComparisonHistoryItem(
            id=r.id,
            created_at=r.created_at,
            text_1_preview=r.text_1[:80] + ("..." if len(r.text_1) > 80 else ""),
            text_2_preview=r.text_2[:80] + ("..." if len(r.text_2) > 80 else ""),
            similarity_score=r.similarity_score,
            predicted_relationship=r.predicted_relationship,
            decision=r.decision,
            confidence=r.confidence
        ))
    return results
