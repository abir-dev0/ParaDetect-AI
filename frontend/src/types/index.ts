export interface SentenceAlignment {
  sentence_1: string;
  sentence_2: string;
  similarity: number;
  alignment_type: string;
}

export interface EvidenceBreakdown {
  semantic_similarity: number;
  lexical_similarity: number;
  concept_preservation_score: number;
  structural_similarity: number;
  shared_concepts: string[];
  altered_expressions: Array<{ original: string; replacement: string }>;
  aligned_sentences: SentenceAlignment[];
}

export interface TextComparisonResponse {
  similarity_score: number;
  lexical_similarity: number;
  predicted_label: number;
  predicted_relationship: string;
  decision: 'Likely independent' | 'Potential semantic reuse' | 'Uncertain: human review recommended';
  confidence: number;
  uncertainty: number;
  class_probabilities: Record<string, number>;
  evidence: EvidenceBreakdown;
  explanation: string;
  language_1: string;
  language_2: string;
  model_used: string;
  timestamp: string;
}

export interface ModelInfo {
  id: string;
  name: string;
  architecture: string;
  description: string;
  parameters_count: string;
  supported_languages: string[];
  is_loaded: boolean;
  is_fine_tuned: boolean;
  status: string;
}

export interface SingleModelComparisonResult {
  model_id: string;
  model_name: string;
  similarity_score: number;
  latency_ms: number;
  classification: string;
  confidence: number;
  notes: string;
}

export interface PassageMatch {
  passage_id: number;
  passage_text: string;
  source_document_name: string;
  source_url?: string | null;
  source_type?: string;
  matched_source_passage: string;
  similarity_score: number;
  lexical_similarity: number;
  predicted_relationship: string;
  decision: string;
  confidence: number;
  evidence?: any;
}

export interface DocumentAnalysisResponse {
  id?: number;
  filename: string;
  file_type: string;
  total_passages: number;
  suspicious_passages_count: number;
  max_similarity: number;
  avg_similarity: number;
  summary_verdict: string;
  web_discovery_enabled?: boolean;
  web_sources_found?: number;
  matches: PassageMatch[];
  timestamp: string;
}

export interface MetricSummary {
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  macro_f1: number;
  roc_auc: number;
  pr_auc: number;
  false_positive_rate: number;
  ece_calibration_error: number;
}

export interface ConfusionMatrixData {
  labels: string[];
  matrix: number[][];
}

export interface CurvePoint {
  x: number;
  y: number;
  threshold?: number;
}

export interface ModelEvaluationReport {
  model_name: string;
  dataset_name: string;
  test_samples_count: number;
  metrics: MetricSummary;
  confusion_matrix: ConfusionMatrixData;
  roc_curve: CurvePoint[];
  pr_curve: CurvePoint[];
  per_language_metrics: Record<string, Record<string, number>>;
  per_transformation_metrics: Record<string, Record<string, number>>;
}

export interface ComparisonHistoryItem {
  id: number;
  created_at: string;
  text_1_preview: string;
  text_2_preview: string;
  similarity_score: number;
  predicted_relationship: string;
  decision: string;
  confidence: number;
}

export interface DocumentUploadResponse {
  filename: string;
  file_type: string;
  size_bytes: number;
  extracted_text_preview: string;
  total_characters: number;
  estimated_passages: number;
}

export interface AIDetectionResponse {
  verdict: string;
  confidence_score: number;
  perplexity_proxy_score: number;
  burstiness_score: number;
  type_token_ratio: number;
  repetition_index: number;
  sentence_count: number;
  word_count: number;
  linguistic_cues: string[];
  disclaimer: string;
  models_comparison?: Record<string, any>;
}

export interface ModelLaboratoryComparisonResponse {
  results: SingleModelComparisonResult[];
}
