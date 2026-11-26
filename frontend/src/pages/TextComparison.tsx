import React, { useState } from 'react';
import {
  Sparkles,
  GitCompare,
  AlertCircle,
  HelpCircle,
  ShieldCheck,
  ChevronRight,
  ArrowRightLeft,
  Info
} from 'lucide-react';
import { compareTexts } from '../services/api';
import { TextComparisonResponse } from '../types';

export const TextComparisonPage: React.FC = () => {
  const [text1, setText1] = useState(
    'Artificial neural networks are computing systems inspired by the biological neural networks that constitute animal brains. An ANN is based on a collection of connected units or nodes called artificial neurons.'
  );
  const [text2, setText2] = useState(
    'Inspired by biological brain architectures, artificial neural networks consist of interconnected computational units termed neurons that learn representations through weighted connections.'
  );
  const [model, setModel] = useState('ensemble');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<TextComparisonResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleCompare = async () => {
    if (!text1.trim() || !text2.trim()) {
      setError('Please provide non-empty text for both passages.');
      return;
    }
    setError(null);
    setLoading(true);
    try {
      const res = await compareTexts(text1, text2, model);
      setResult(res);
    } catch (err: any) {
      setError(err?.response?.data?.detail || err.message || 'Comparison request failed.');
    } finally {
      setLoading(false);
    }
  };

  const getVerdictBadge = (decision: string) => {
    if (decision === 'Potential semantic reuse') {
      return (
        <span className="inline-flex items-center space-x-1.5 px-3 py-1 rounded-full text-xs font-bold bg-rose-100 text-rose-800 border border-rose-200">
          <AlertCircle className="w-3.5 h-3.5" />
          <span>Potential Semantic Reuse Flagged</span>
        </span>
      );
    } else if (decision === 'Uncertain: human review recommended') {
      return (
        <span className="inline-flex items-center space-x-1.5 px-3 py-1 rounded-full text-xs font-bold bg-amber-100 text-amber-800 border border-amber-200">
          <HelpCircle className="w-3.5 h-3.5" />
          <span>Uncertain: Human Review Recommended</span>
        </span>
      );
    }
    return (
      <span className="inline-flex items-center space-x-1.5 px-3 py-1 rounded-full text-xs font-bold bg-emerald-100 text-emerald-800 border border-emerald-200">
        <ShieldCheck className="w-3.5 h-3.5" />
        <span>Likely Independent Writing</span>
      </span>
    );
  };

  return (
    <div className="space-y-6">
      {/* Controls Bar */}
      <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center space-x-3">
          <label className="text-xs font-bold text-slate-700 uppercase tracking-wider">Analysis Model:</label>
          <select
            value={model}
            onChange={(e) => setModel(e.target.value)}
            className="px-3 py-1.5 bg-slate-50 border border-slate-300 rounded-lg text-xs font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-brand-blue"
          >
            <option value="ensemble">Source-Aware Ensemble (Recommended)</option>
            <option value="sentence_bert">Sentence-BERT (MiniLM-L12-v2)</option>
            <option value="cross_encoder">Cross-Encoder (mmarco-mMiniLMv2)</option>
            <option value="tfidf">TF-IDF Lexical Baseline</option>
          </select>
        </div>

        <button
          onClick={handleCompare}
          disabled={loading}
          className="px-5 py-2 bg-brand-blue hover:bg-blue-600 disabled:opacity-50 text-white rounded-lg text-sm font-semibold transition-colors flex items-center space-x-2 shadow-sm"
        >
          <GitCompare className="w-4 h-4" />
          <span>{loading ? 'Evaluating Semantics...' : 'Compare Passages'}</span>
        </button>
      </div>

      {error && (
        <div className="p-4 bg-rose-50 border border-rose-200 rounded-lg text-rose-800 text-xs font-medium flex items-center space-x-2">
          <AlertCircle className="w-4 h-4 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Dual Passage Input Columns */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-600">Source Passage (Text A)</span>
            <span className="text-[11px] text-slate-400 font-mono">{text1.length} chars</span>
          </div>
          <textarea
            value={text1}
            onChange={(e) => setText1(e.target.value)}
            rows={7}
            placeholder="Paste original reference passage here..."
            className="w-full p-3 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-brand-blue resize-none font-sans"
          />
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-600">Compared Passage (Text B)</span>
            <span className="text-[11px] text-slate-400 font-mono">{text2.length} chars</span>
          </div>
          <textarea
            value={text2}
            onChange={(e) => setText2(e.target.value)}
            rows={7}
            placeholder="Paste suspicious or compared passage here..."
            className="w-full p-3 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-brand-blue resize-none font-sans"
          />
        </div>
      </div>

      {/* Results View */}
      {result && (
        <div className="space-y-6">
          {/* Executive Verdict Banner */}
          <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
              <div>
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">Predicted Relationship</span>
                <h3 className="text-xl font-bold text-slate-900 mt-1">{result.predicted_relationship}</h3>
              </div>
              <div className="flex items-center space-x-3">
                {getVerdictBadge(result.decision)}
              </div>
            </div>

            {/* Metric Sliders / Scores */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-5">
              <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
                <span className="text-[11px] text-slate-500 font-medium">Semantic Similarity</span>
                <p className="text-lg font-bold text-slate-900 mt-0.5">{(result.similarity_score * 100).toFixed(1)}%</p>
                <div className="w-full bg-slate-200 h-1.5 rounded-full mt-2 overflow-hidden">
                  <div className="bg-brand-blue h-full rounded-full" style={{ width: `${result.similarity_score * 100}%` }} />
                </div>
              </div>

              <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
                <span className="text-[11px] text-slate-500 font-medium">Lexical Overlap</span>
                <p className="text-lg font-bold text-slate-900 mt-0.5">{(result.lexical_similarity * 100).toFixed(1)}%</p>
                <div className="w-full bg-slate-200 h-1.5 rounded-full mt-2 overflow-hidden">
                  <div className="bg-indigo-500 h-full rounded-full" style={{ width: `${result.lexical_similarity * 100}%` }} />
                </div>
              </div>

              <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
                <span className="text-[11px] text-slate-500 font-medium">Confidence Level</span>
                <p className="text-lg font-bold text-slate-900 mt-0.5">{(result.confidence * 100).toFixed(1)}%</p>
                <div className="w-full bg-slate-200 h-1.5 rounded-full mt-2 overflow-hidden">
                  <div className="bg-emerald-500 h-full rounded-full" style={{ width: `${result.confidence * 100}%` }} />
                </div>
              </div>

              <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
                <span className="text-[11px] text-slate-500 font-medium">Model Uncertainty</span>
                <p className="text-lg font-bold text-slate-900 mt-0.5">{(result.uncertainty * 100).toFixed(1)}%</p>
                <div className="w-full bg-slate-200 h-1.5 rounded-full mt-2 overflow-hidden">
                  <div className="bg-amber-500 h-full rounded-full" style={{ width: `${result.uncertainty * 100}%` }} />
                </div>
              </div>
            </div>

            {/* Explainable AI Narrative */}
            <div className="mt-5 p-4 bg-blue-50/60 border border-blue-200/60 rounded-lg">
              <div className="flex items-start space-x-2">
                <Info className="w-4 h-4 text-brand-blue flex-shrink-0 mt-0.5" />
                <div className="text-xs text-slate-700 leading-relaxed">
                  <span className="font-bold text-slate-900">Explainable AI Evidence: </span>
                  {result.explanation}
                </div>
              </div>
            </div>
          </div>

          {/* Probability Distribution & Evidence Breakdown Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* 7-Class Probability Distribution */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700 mb-4">
                Multi-Class Relationship Probabilities
              </h4>
              <div className="space-y-3">
                {Object.entries(result.class_probabilities).map(([className, prob]) => {
                  const percentage = (prob * 100).toFixed(1);
                  return (
                    <div key={className} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className="font-medium text-slate-700 capitalize">
                          {className.replace(/^[0-9]_/, '').replace(/_/g, ' ')}
                        </span>
                        <span className="font-mono text-slate-500">{percentage}%</span>
                      </div>
                      <div className="w-full bg-slate-100 h-2 rounded-full overflow-hidden">
                        <div
                          className={`h-full rounded-full ${
                            className.includes('direct') || className.includes('ai_paraphrase')
                              ? 'bg-rose-500'
                              : className.includes('same_topic')
                              ? 'bg-amber-500'
                              : 'bg-brand-blue'
                          }`}
                          style={{ width: `${percentage}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Concept & Lexical Preservation */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col justify-between">
              <div>
                <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700 mb-3">
                  Preserved Concepts & Semantic Features
                </h4>
                <p className="text-xs text-slate-500 mb-3">
                  Observable entities and domain keywords shared across both texts:
                </p>
                <div className="flex flex-wrap gap-2">
                  {result.evidence.shared_concepts.length > 0 ? (
                    result.evidence.shared_concepts.map((concept, i) => (
                      <span
                        key={i}
                        className="px-2.5 py-1 bg-slate-100 text-slate-700 rounded-md text-xs font-mono border border-slate-200"
                      >
                        {concept}
                      </span>
                    ))
                  ) : (
                    <span className="text-xs text-slate-400 italic">No direct concept overlap detected.</span>
                  )}
                </div>
              </div>

              <div className="mt-6 pt-4 border-t border-slate-100 text-[11px] text-slate-500">
                <span className="font-semibold text-slate-700">Methodology Note: </span>
                High semantic similarity paired with low lexical overlap indicates either human paraphrase or AI paraphrastic generation.
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
