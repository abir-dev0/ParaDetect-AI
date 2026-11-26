from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class MetricSummary(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    macro_f1: float
    roc_auc: float
    pr_auc: float
    false_positive_rate: float
    ece_calibration_error: float

class ConfusionMatrixData(BaseModel):
    labels: List[str]
    matrix: List[List[int]]

class CurvePoint(BaseModel):
    x: float  # FPR for ROC, Recall for PR
    y: float  # TPR for ROC, Precision for PR
    threshold: Optional[float] = None

class ModelEvaluationReport(BaseModel):
    model_name: str
    dataset_name: str
    test_samples_count: int
    metrics: MetricSummary
    confusion_matrix: ConfusionMatrixData
    roc_curve: List[CurvePoint]
    pr_curve: List[CurvePoint]
    per_language_metrics: Dict[str, Dict[str, float]]
    per_transformation_metrics: Dict[str, Dict[str, float]]
