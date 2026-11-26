import React, { useState } from 'react';
import {
  UploadCloud,
  FileText,
  AlertTriangle,
  CheckCircle,
  Eye,
  Layers,
  ChevronDown,
  ChevronUp,
  FileCheck2
} from 'lucide-react';
import { uploadDocument, analyzeDocument } from '../services/api';
import { DocumentUploadResponse, DocumentAnalysisResponse } from '../types';

export const DocumentAnalysisPage: React.FC = () => {
  const [file, setFile] = useState<File | null>(null);
  const [uploadInfo, setUploadInfo] = useState<DocumentUploadResponse | null>(null);
  const [analysisResult, setAnalysisResult] = useState<DocumentAnalysisResponse | null>(null);
  const [uploading, setUploading] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [expandedPassage, setExpandedPassage] = useState<number | null>(null);

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const selected = e.target.files[0];
      setFile(selected);
      setUploading(true);
      setAnalysisResult(null);
      try {
        const info = await uploadDocument(selected);
        setUploadInfo(info);
      } catch (err) {
        console.error("Upload parsing failed:", err);
      } finally {
        setUploading(false);
      }
    }
  };

  const handleRunAnalysis = async () => {
    if (!file) return;
    setAnalyzing(true);
    try {
      const res = await analyzeDocument(file);
      setAnalysisResult(res);
    } catch (err) {
      console.error("Document analysis error:", err);
    } finally {
      setAnalyzing(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Upload Dropzone */}
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
        <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wider mb-2">
          Upload Research Document or Thesis
        </h3>
        <p className="text-xs text-slate-500 mb-4">
          Supported formats: PDF, DOCX, TXT. Documents are tokenized and divided into overlapping passages (window: 4 sentences, overlap: 1).
        </p>

        <div className="border-2 border-dashed border-slate-300 hover:border-brand-blue rounded-xl p-8 text-center transition-colors bg-slate-50/50">
          <input
            type="file"
            id="fileInput"
            accept=".pdf,.docx,.doc,.txt"
            onChange={handleFileChange}
            className="hidden"
          />
          <label htmlFor="fileInput" className="cursor-pointer flex flex-col items-center">
            <UploadCloud className="w-10 h-10 text-brand-blue mb-2" />
            <span className="text-sm font-semibold text-slate-800">
              {file ? file.name : 'Click or drag document to upload'}
            </span>
            <span className="text-xs text-slate-500 mt-1">
              Max file size 25MB • Automated paragraph & sentence chunking
            </span>
          </label>
        </div>

        {uploadInfo && (
          <div className="mt-4 p-4 rounded-lg bg-slate-50 border border-slate-200 flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center space-x-3">
              <FileCheck2 className="w-5 h-5 text-emerald-600" />
              <div>
                <p className="text-xs font-bold text-slate-800">{uploadInfo.filename}</p>
                <p className="text-[11px] text-slate-500">
                  {uploadInfo.file_type.toUpperCase()} • {(uploadInfo.size_bytes / 1024).toFixed(1)} KB • {uploadInfo.total_characters} characters • ~{uploadInfo.estimated_passages} passages
                </p>
              </div>
            </div>

            <button
              onClick={handleRunAnalysis}
              disabled={analyzing}
              className="px-5 py-2 bg-brand-blue hover:bg-blue-600 disabled:opacity-50 text-white rounded-lg text-xs font-semibold transition-colors flex items-center space-x-2 shadow-sm"
            >
              <Layers className="w-3.5 h-3.5" />
              <span>{analyzing ? 'Scanning Corpus Passages...' : 'Execute Passage-Level Scan'}</span>
            </button>
          </div>
        )}
      </div>

      {/* Analysis Results */}
      {analysisResult && (
        <div className="space-y-6">
          {/* Summary Dashboard */}
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-xs text-slate-500 font-medium">Total Passages</span>
              <p className="text-2xl font-bold text-slate-900 mt-1">{analysisResult.total_passages}</p>
              <span className="text-[11px] text-slate-400">Sliding window chunks</span>
            </div>
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-xs text-slate-500 font-medium">Suspicious Passages</span>
              <p className="text-2xl font-bold text-amber-600 mt-1">{analysisResult.suspicious_passages_count}</p>
              <span className="text-[11px] text-slate-400">Exceeds reuse threshold</span>
            </div>
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-xs text-slate-500 font-medium">Peak Semantic Similarity</span>
              <p className="text-2xl font-bold text-slate-900 mt-1">{(analysisResult.max_similarity * 100).toFixed(1)}%</p>
              <span className="text-[11px] text-slate-400">Highest passage match</span>
            </div>
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-xs text-slate-500 font-medium">Overall Status</span>
              <p className="text-lg font-bold text-emerald-600 mt-1">{analysisResult.summary_verdict}</p>
              <span className="text-[11px] text-slate-400">Cross-Encoder validated</span>
            </div>
          </div>

          {/* Passage Matches List */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
            <div className="p-4 border-b border-slate-200 bg-slate-50/50 flex items-center justify-between">
              <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider">
                Passage-Level Match Reports ({analysisResult.matches.length})
              </h4>
              <span className="text-xs text-slate-500">Sentence-BERT retrieval + Cross-Encoder reranking</span>
            </div>

            <div className="divide-y divide-slate-100">
              {analysisResult.matches.map((m) => {
                const isExpanded = expandedPassage === m.passage_id;
                return (
                  <div key={m.passage_id} className="p-4 hover:bg-slate-50/50 transition-colors">
                    <div
                      className="flex items-center justify-between cursor-pointer"
                      onClick={() => setExpandedPassage(isExpanded ? null : m.passage_id)}
                    >
                      <div className="flex items-center space-x-3">
                        <span className="px-2 py-0.5 rounded bg-slate-100 text-slate-600 font-mono text-xs font-semibold">
                          #{m.passage_id}
                        </span>
                        <div>
                          <p className="text-xs font-bold text-slate-800">{m.predicted_relationship}</p>
                          <p className="text-[11px] text-slate-500">Source: {m.source_document_name}</p>
                        </div>
                      </div>

                      <div className="flex items-center space-x-4">
                        <div className="text-right">
                          <span className="text-xs font-bold text-slate-900">{(m.similarity_score * 100).toFixed(1)}%</span>
                          <span className="text-[10px] text-slate-400 block">similarity</span>
                        </div>
                        <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-100 text-emerald-800">
                          {m.decision}
                        </span>
                        {isExpanded ? <ChevronUp className="w-4 h-4 text-slate-400" /> : <ChevronDown className="w-4 h-4 text-slate-400" />}
                      </div>
                    </div>

                    {isExpanded && (
                      <div className="mt-4 pt-4 border-t border-slate-100 grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                        <div className="p-3 bg-slate-50 rounded-lg border border-slate-200">
                          <span className="font-semibold text-slate-700 block mb-1">Document Passage:</span>
                          <p className="text-slate-600 font-serif leading-relaxed">{m.passage_text}</p>
                        </div>
                        <div className="p-3 bg-slate-50 rounded-lg border border-slate-200">
                          <span className="font-semibold text-slate-700 block mb-1">Matched Reference Passage:</span>
                          <p className="text-slate-600 font-serif leading-relaxed">{m.matched_source_passage}</p>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
