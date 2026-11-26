import React, { useState, useEffect } from 'react';
import {
  FileText,
  GitCompare,
  AlertTriangle,
  CheckCircle2,
  TrendingUp,
  BrainCircuit,
  History,
  ArrowUpRight
} from 'lucide-react';
import { getHistory } from '../services/api';
import { ComparisonHistoryItem } from '../types';

export const DashboardPage: React.FC<{ onNavigate: (page: string) => void }> = ({ onNavigate }) => {
  const [historyItems, setHistoryItems] = useState<ComparisonHistoryItem[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getHistory(10)
      .then((data) => setHistoryItems(data))
      .catch((err) => console.error("Error loading history:", err))
      .finally(() => setLoading(false));
  }, []);

  const stats = [
    { label: 'Documents Analyzed', value: '48', change: '+12% this week', icon: FileText, color: 'text-blue-600', bg: 'bg-blue-50' },
    { label: 'Pairwise Comparisons', value: '1,420', change: '84 today', icon: GitCompare, color: 'text-indigo-600', bg: 'bg-indigo-50' },
    { label: 'Suspicious Passages Flagged', value: '38', change: '2.6% of total corpus', icon: AlertTriangle, color: 'text-amber-600', bg: 'bg-amber-50' },
    { label: 'Mean Semantic Calibration', value: '0.941', change: 'ECE: 0.032', icon: TrendingUp, color: 'text-emerald-600', bg: 'bg-emerald-50' },
  ];

  return (
    <div className="space-y-6">
      {/* Metric Cards Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-5">
        {stats.map((s, i) => {
          const Icon = s.icon;
          return (
            <div key={i} className="bg-white p-5 rounded-xl border border-slate-200/80 shadow-sm flex flex-col justify-between">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">{s.label}</span>
                <div className={`w-8 h-8 rounded-lg ${s.bg} flex items-center justify-center ${s.color}`}>
                  <Icon className="w-4 h-4" />
                </div>
              </div>
              <div className="mt-4">
                <span className="text-2xl font-bold text-slate-900 tracking-tight">{s.value}</span>
                <p className="text-xs text-slate-500 mt-1 font-medium">{s.change}</p>
              </div>
            </div>
          );
        })}
      </div>

      {/* Quick Launch & Model Status Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Core Contribution Banner */}
        <div className="lg:col-span-2 bg-gradient-to-br from-navy-900 to-navy-800 text-white p-6 rounded-xl border border-slate-800 shadow-md flex flex-col justify-between">
          <div>
            <div className="inline-flex items-center space-x-1.5 px-2.5 py-1 rounded-full bg-brand-violet/30 border border-brand-violet/40 text-xs font-semibold text-violet-200 mb-3">
              <BrainCircuit className="w-3.5 h-3.5 text-brand-cyan" />
              <span>Academic NLP Research Contribution</span>
            </div>
            <h2 className="text-xl font-bold text-white tracking-tight">Source-Aware Semantic Plagiarism Detection</h2>
            <p className="text-slate-300 text-sm mt-2 leading-relaxed">
              Differentiating genuine source reuse from independently written texts on identical scientific topics.
              Integrates Lexical-Semantic divergence indices, joint Cross-Encoder reranking, and explainable concept tracking.
            </p>
          </div>
          <div className="mt-6 flex flex-wrap gap-3">
            <button
              onClick={() => onNavigate('compare')}
              className="px-4 py-2 bg-brand-blue hover:bg-blue-600 text-white rounded-lg text-sm font-semibold transition-colors flex items-center space-x-1.5 shadow-sm"
            >
              <span>Launch Text Comparison</span>
              <ArrowUpRight className="w-4 h-4" />
            </button>
            <button
              onClick={() => onNavigate('documents')}
              className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 rounded-lg text-sm font-medium border border-slate-700 transition-colors"
            >
              Scan Corpus Document
            </button>
            <button
              onClick={() => onNavigate('evaluation')}
              className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 rounded-lg text-sm font-medium border border-slate-700 transition-colors"
            >
              Scientific Benchmark
            </button>
          </div>
        </div>

        {/* Model Readiness Status */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col">
          <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wider mb-4 flex items-center space-x-2">
            <CheckCircle2 className="w-4 h-4 text-emerald-600" />
            <span>Active Model Stack</span>
          </h3>
          <div className="space-y-3.5 flex-1">
            <div className="p-3 rounded-lg border border-slate-100 bg-slate-50/70 flex items-center justify-between">
              <div>
                <p className="text-xs font-bold text-slate-800">TF-IDF Lexical Baseline</p>
                <p className="text-[11px] text-slate-500">Multilingual n-gram vectorizer</p>
              </div>
              <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800">Ready</span>
            </div>
            <div className="p-3 rounded-lg border border-slate-100 bg-slate-50/70 flex items-center justify-between">
              <div>
                <p className="text-xs font-bold text-slate-800">Sentence-BERT (MiniLM)</p>
                <p className="text-[11px] text-slate-500">paraphrase-multilingual-MiniLM-L12-v2</p>
              </div>
              <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800">Ready</span>
            </div>
            <div className="p-3 rounded-lg border border-slate-100 bg-slate-50/70 flex items-center justify-between">
              <div>
                <p className="text-xs font-bold text-slate-800">Joint Cross-Encoder</p>
                <p className="text-[11px] text-slate-500">mmarco-mMiniLMv2-L12-H384-v1</p>
              </div>
              <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-blue-100 text-blue-800">Reranker</span>
            </div>
            <div className="p-3 rounded-lg border border-slate-100 bg-slate-50/70 flex items-center justify-between">
              <div>
                <p className="text-xs font-bold text-slate-800">Source-Aware Multi-Class</p>
                <p className="text-[11px] text-slate-500">7-Class Relation Classifier</p>
              </div>
              <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-violet-100 text-violet-800">Active</span>
            </div>
          </div>
        </div>
      </div>

      {/* Recent History Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-5 border-b border-slate-200 flex items-center justify-between">
          <div className="flex items-center space-x-2">
            <History className="w-4 h-4 text-slate-500" />
            <h3 className="text-sm font-bold text-slate-900">Recent Semantic Analysis History</h3>
          </div>
          <span className="text-xs text-slate-500 font-medium">Logged SQLite Sessions</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 font-semibold uppercase tracking-wider border-b border-slate-200">
              <tr>
                <th className="px-5 py-3">Timestamp</th>
                <th className="px-5 py-3">Source Passage Preview</th>
                <th className="px-5 py-3">Compared Passage Preview</th>
                <th className="px-5 py-3">Similarity</th>
                <th className="px-5 py-3">Predicted Relationship</th>
                <th className="px-5 py-3">Decision Verdict</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-slate-700">
              {loading ? (
                <tr>
                  <td colSpan={6} className="px-5 py-8 text-center text-slate-400">Loading analysis history...</td>
                </tr>
              ) : historyItems.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-5 py-8 text-center text-slate-400">
                    No comparisons logged yet. Run a text or document comparison to inspect history.
                  </td>
                </tr>
              ) : (
                historyItems.map((item) => (
                  <tr key={item.id} className="hover:bg-slate-50/60 transition-colors">
                    <td className="px-5 py-3 text-slate-500 whitespace-nowrap">
                      {new Date(item.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                    </td>
                    <td className="px-5 py-3 max-w-xs truncate font-mono text-[11px]">{item.text_1_preview}</td>
                    <td className="px-5 py-3 max-w-xs truncate font-mono text-[11px]">{item.text_2_preview}</td>
                    <td className="px-5 py-3 font-semibold text-slate-900">
                      {(item.similarity_score * 100).toFixed(1)}%
                    </td>
                    <td className="px-5 py-3 font-medium text-slate-800">{item.predicted_relationship}</td>
                    <td className="px-5 py-3">
                      <span className={`px-2 py-0.5 rounded-full font-semibold text-[10px] ${
                        item.decision === 'Potential semantic reuse'
                          ? 'bg-rose-100 text-rose-800'
                          : item.decision === 'Uncertain: human review recommended'
                          ? 'bg-amber-100 text-amber-800'
                          : 'bg-emerald-100 text-emerald-800'
                      }`}>
                        {item.decision}
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
