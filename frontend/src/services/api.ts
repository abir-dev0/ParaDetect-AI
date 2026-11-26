import axios from 'axios';
import {
  TextComparisonResponse,
  ModelInfo,
  ModelLaboratoryComparisonResponse,
  DocumentUploadResponse,
  DocumentAnalysisResponse,
  ModelEvaluationReport,
  ComparisonHistoryItem,
  AIDetectionResponse
} from '../types';

const API_BASE = '/api';

export const apiClient = axios.create({
  baseURL: API_BASE,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const checkHealth = async () => {
  const response = await apiClient.get('/health');
  return response.data;
};

export const compareTexts = async (
  text1: string,
  text2: string,
  modelName: string = 'ensemble',
  lang1?: string,
  lang2?: string,
  sensitivity: string = 'standard'
): Promise<TextComparisonResponse> => {
  const response = await apiClient.post<TextComparisonResponse>('/compare', {
    text_1: text1,
    text_2: text2,
    model_name: modelName,
    language_1: lang1,
    language_2: lang2,
    sensitivity,
  });
  return response.data;
};

export const getModels = async (): Promise<ModelInfo[]> => {
  const response = await apiClient.get<ModelInfo[]>('/models');
  return response.data;
};

export const runModelLaboratoryComparison = async (
  text1: string,
  text2: string
): Promise<ModelLaboratoryComparisonResponse> => {
  const response = await apiClient.post<ModelLaboratoryComparisonResponse>(
    '/models/laboratory/compare',
    { text_1: text1, text_2: text2 }
  );
  return response.data;
};

export const uploadDocument = async (file: File): Promise<DocumentUploadResponse> => {
  const formData = new FormData();
  formData.append('file', file);
  const response = await apiClient.post<DocumentUploadResponse>('/documents/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
};

export const analyzeDocument = async (
  file: File,
  includeWeb: boolean = true
): Promise<DocumentAnalysisResponse> => {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('include_web', String(includeWeb));
  const response = await apiClient.post<DocumentAnalysisResponse>('/documents/analyze', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
};

export const runCrossLingualComparison = async (
  sourceText: string,
  targetText: string,
  srcLang: string = 'en',
  tgtLang: string = 'fr'
) => {
  const response = await apiClient.post('/cross-lingual/compare', {
    text_source: sourceText,
    text_target: targetText,
    source_language: srcLang,
    target_language: tgtLang,
  });
  return response.data;
};

export const runAdversarialTest = async (originalText: string) => {
  const response = await apiClient.post('/adversarial/test', {
    original_text: originalText,
  });
  return response.data;
};

export const getEvaluationReport = async (model: string = 'ensemble'): Promise<ModelEvaluationReport> => {
  const response = await apiClient.get<ModelEvaluationReport>('/evaluation', {
    params: { model },
  });
  return response.data;
};

export const getHistory = async (limit: number = 20): Promise<ComparisonHistoryItem[]> => {
  const response = await apiClient.get<ComparisonHistoryItem[]>('/history', {
    params: { limit },
  });
  return response.data;
};

export const getDatasetSummary = async () => {
  const response = await apiClient.get('/datasets/summary');
  return response.data;
};

export const getPublicDatasets = async () => {
  const response = await apiClient.get('/datasets/public');
  return response.data;
};

export const analyzeAIText = async (
  text: string,
  detector: string = 'ensemble'
): Promise<AIDetectionResponse> => {
  const response = await apiClient.post<AIDetectionResponse>('/ai-detection/analyze', {
    text,
    detector,
  });
  return response.data;
};

export const getAIDetectionBenchmark = async () => {
  const response = await apiClient.get('/ai-detection/benchmark');
  return response.data;
};

export const getAIDetectionRobustness = async () => {
  const response = await apiClient.get('/ai-detection/robustness');
  return response.data;
};

export const getThreeModelBenchmark = async () => {
  const response = await apiClient.get('/evaluation/three-model-benchmark');
  return response.data;
};

export const getAblationStudy = async () => {
  const response = await apiClient.get('/evaluation/ablation');
  return response.data;
};

export const getAdversarialBenchmark = async () => {
  const response = await apiClient.get('/adversarial/benchmark');
  return response.data;
};
