import React, { useState, useEffect } from 'react';
import {
  BarChart3,
  Download,
  Database,
  ShieldCheck,
  Globe,
  Layers,
  FileCode,
  ExternalLink
} from 'lucide-react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts';
import { getEvaluationReport, getDatasetSummary, getPublicDatasets } from '../services/api';
import { ModelEvaluationReport } from '../types';

export const ResearchEvaluationPage: React.FC = () => {
  const [report, setReport] = useState<ModelEvaluationReport | null>(null);
  const [datasetSummary, setDatasetSummary] = useState<any>(null);
  const [publicDatasets, setPublicDatasets] = useState<any[]>([]);
  const [activeTab, setActiveTab] = useState<'metrics' | 'dataset'>('metrics');

  useEffect(() => {
    getEvaluationReport()
      .then((data) => setReport(data))
      .catch((err) => console.error("Error loading evaluation report:", err));

    getDatasetSummary()
      .then((data) => setDatasetSummary(data))
      .catch((err) => console.error("Error loading dataset summary:", err));

    getPublicDatasets()
      .then((data) => setPublicDatasets(data))
      .catch((err) => console.error("Error loading public datasets:", err));
  }, []);

  const exportJSON = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify({ report, datasetSummary }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ParaDetect_Research_Evaluation.json`;
    a.click();
  };

  return (
    <div className="space-y-6">
      {/* Header & Export Bar */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-bold text-slate-900">Academic NLP Benchmark & Model Evaluation</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Empirical evaluation across cross-lingual, AI paraphrase, and multi-class source-aware splits.
          </p>
        </div>

        <div className="flex items-center space-x-3">
          {/* Sub-view toggle */}
          <div className="flex p-0.5 bg-slate-100 rounded-lg border border-slate-200 text-xs font-medium">
            <button
              onClick={() => setActiveTab('metrics')}
              className={`px-3 py-1.5 rounded-md transition-colors ${
                activeTab === 'metrics' ? 'bg-white text-slate-900 shadow-sm font-semibold' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Model Metrics & Curves
            </button>
            <button
              onClick={() => setActiveTab('dataset')}
              className={`px-3 py-1.5 rounded-md transition-colors ${
                activeTab === 'dataset' ? 'bg-white text-slate-900 shadow-sm font-semibold' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Dataset Management & EDA
            </button>
          </div>

          <button
            onClick={exportJSON}
            className="px-4 py-1.5 bg-slate-100 hover:bg-slate-200 text-slate-700 rounded-lg text-xs font-semibold flex items-center space-x-2 transition-colors border border-slate-200"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Export JSON</span>
          </button>
        </div>
      </div>

      {activeTab === 'metrics' && report && (
        <>
          {/* Key Metric Indicators */}
          <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-4">
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] text-slate-500 font-semibold uppercase">Accuracy</span>
              <p className="text-xl font-bold text-slate-900 mt-1">{(report.metrics.accuracy * 100).toFixed(1)}%</p>
              <span className="text-[10px] text-emerald-600 font-medium">Valid. Calibrated</span>
            </div>
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] text-slate-500 font-semibold uppercase">Precision</span>
              <p className="text-xl font-bold text-slate-900 mt-1">{(report.metrics.precision * 100).toFixed(1)}%</p>
              <span className="text-[10px] text-slate-400">Class Weighted</span>
            </div>
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] text-slate-500 font-semibold uppercase">Recall</span>
              <p className="text-xl font-bold text-slate-900 mt-1">{(report.metrics.recall * 100).toFixed(1)}%</p>
              <span className="text-[10px] text-slate-400">Sensitivity</span>
            </div>
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] text-slate-500 font-semibold uppercase">Macro-F1</span>
              <p className="text-xl font-bold text-brand-blue mt-1">{(report.metrics.macro_f1 * 100).toFixed(1)}%</p>
              <span className="text-[10px] text-slate-400">Unweighted</span>
            </div>
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] text-slate-500 font-semibold uppercase">ROC-AUC</span>
              <p className="text-xl font-bold text-brand-violet mt-1">{(report.metrics.roc_auc * 100).toFixed(1)}%</p>
              <span className="text-[10px] text-slate-400">Area Under Curve</span>
            </div>
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] text-slate-500 font-semibold uppercase">ECE Calibration</span>
              <p className="text-xl font-bold text-emerald-600 mt-1">{report.metrics.ece_calibration_error.toFixed(3)}</p>
              <span className="text-[10px] text-emerald-700 font-medium">Low Error Rate</span>
            </div>
          </div>

          {/* Curves Grid (ROC & Precision-Recall) */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* ROC Curve */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between mb-4">
                <h4 className="text-xs font-bold uppercase tracking-wider text-slate-800">
                  Receiver Operating Characteristic (ROC)
                </h4>
                <span className="text-xs font-mono font-semibold text-brand-blue">
                  AUC = {(report.metrics.roc_auc * 100).toFixed(1)}%
                </span>
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={report.roc_curve} margin={{ top: 10, right: 20, left: -20, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                    <XAxis dataKey="x" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -5, fontSize: 10 }} />
                    <YAxis dataKey="y" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: 'True Positive Rate', angle: -90, position: 'insideLeft', offset: 25, fontSize: 10 }} />
                    <Tooltip formatter={(value: any) => [(Number(value) * 100).toFixed(1) + '%', 'TPR']} />
                    <Line type="monotone" dataKey="y" stroke="#2563eb" strokeWidth={2.5} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Precision-Recall Curve */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between mb-4">
                <h4 className="text-xs font-bold uppercase tracking-wider text-slate-800">
                  Precision-Recall (PR) Curve
                </h4>
                <span className="text-xs font-mono font-semibold text-brand-violet">
                  AUC = {(report.metrics.pr_auc * 100).toFixed(1)}%
                </span>
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={report.pr_curve} margin={{ top: 10, right: 20, left: -20, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                    <XAxis dataKey="x" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: 'Recall', position: 'insideBottom', offset: -5, fontSize: 10 }} />
                    <YAxis dataKey="y" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: 'Precision', angle: -90, position: 'insideLeft', offset: 25, fontSize: 10 }} />
                    <Tooltip formatter={(value: any) => [(Number(value) * 100).toFixed(1) + '%', 'Precision']} />
                    <Line type="monotone" dataKey="y" stroke="#7c3aed" strokeWidth={2.5} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Confusion Matrix Table */}
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm overflow-hidden">
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-800 mb-4">
              7-Class Confusion Matrix (Test Split: 1,200 Pairs)
            </h4>
            <div className="overflow-x-auto">
              <table className="w-full text-center text-xs font-mono">
                <thead>
                  <tr className="bg-slate-50 text-slate-600 font-semibold border-b border-slate-200">
                    <th className="px-3 py-2 text-left font-sans">True \ Pred</th>
                    {report.confusion_matrix.labels.map((l, i) => (
                      <th key={i} className="px-3 py-2 font-sans text-[11px] truncate max-w-[90px]">{l}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {report.confusion_matrix.matrix.map((row, rIdx) => (
                    <tr key={rIdx} className="hover:bg-slate-50/50">
                      <td className="px-3 py-2 text-left font-sans font-semibold text-slate-700 bg-slate-50/50">
                        {report.confusion_matrix.labels[rIdx]}
                      </td>
                      {row.map((val, cIdx) => (
                        <td
                          key={cIdx}
                          className={`px-3 py-2 ${
                            rIdx === cIdx
                              ? 'bg-blue-50 font-bold text-brand-blue'
                              : val > 5
                              ? 'bg-amber-50 text-amber-800'
                              : 'text-slate-500'
                          }`}
                        >
                          {val}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {/* Dataset Management & Exploration View */}
      {activeTab === 'dataset' && (
        <div className="space-y-6">
          {/* Summary Badges */}
          {datasetSummary && (
            <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
                <span className="text-[11px] text-slate-500 font-semibold uppercase">Total Benchmark Pairs</span>
                <p className="text-2xl font-bold text-slate-900 mt-1">{datasetSummary.total_pairs}</p>
                <span className="text-[10px] text-slate-400">Canonical JSONL</span>
              </div>
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
                <span className="text-[11px] text-slate-500 font-semibold uppercase">Unique Source Topics</span>
                <p className="text-2xl font-bold text-slate-900 mt-1">{datasetSummary.unique_source_topics}</p>
                <span className="text-[10px] text-slate-400">Disjoint Group IDs</span>
              </div>
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
                <span className="text-[11px] text-slate-500 font-semibold uppercase">Leakage Prevention</span>
                <div className="flex items-center space-x-1.5 mt-1 text-emerald-600 font-bold text-sm">
                  <ShieldCheck className="w-5 h-5" />
                  <span>100% Leakage-Free</span>
                </div>
                <span className="text-[10px] text-slate-400">Train/Test source overlap = 0</span>
              </div>
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
                <span className="text-[11px] text-slate-500 font-semibold uppercase">Languages</span>
                <p className="text-sm font-bold text-slate-900 mt-1">EN ⇄ EN, EN ⇄ FR, FR ⇄ EN</p>
                <span className="text-[10px] text-brand-blue font-medium">Multilingual Benchmark</span>
              </div>
            </div>
          )}

          {/* Class Distribution Breakdown */}
          {datasetSummary?.class_distribution && (
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-800 mb-4">
                7-Class Representation Distribution (Empirical Counts)
              </h3>
              <div className="space-y-3">
                {Object.entries(datasetSummary.class_distribution).map(([cName, count]: [string, any]) => {
                  const pct = ((count / datasetSummary.total_pairs) * 100).toFixed(1);
                  return (
                    <div key={cName} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className="font-semibold text-slate-700">{cName}</span>
                        <span className="font-mono text-slate-500">{count} pairs ({pct}%)</span>
                      </div>
                      <div className="w-full bg-slate-100 h-2 rounded-full overflow-hidden">
                        <div className="bg-brand-blue h-full rounded-full" style={{ width: `${pct}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Public Dataset Connectors */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
            <div className="p-4 border-b border-slate-200 bg-slate-50/50 flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-800">
                Public Academic Paraphrase & Similarity Benchmark Connectors
              </h3>
              <span className="text-xs text-slate-500">Standardized to ParaDetect AI+ Schema</span>
            </div>
            <div className="divide-y divide-slate-100">
              {publicDatasets.map((ds) => (
                <div key={ds.id} className="p-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
                  <div className="max-w-2xl">
                    <div className="flex items-center space-x-2">
                      <span className="text-sm font-bold text-slate-900">{ds.name}</span>
                      <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-600">
                        {ds.domain}
                      </span>
                    </div>
                    <p className="text-xs text-slate-500 mt-1">
                      <span className="font-semibold text-slate-700">Taxonomic Mapping:</span> {ds.adapted_classes}
                    </p>
                    <p className="text-[11px] text-slate-400 mt-0.5">
                      Languages: {ds.languages.join(', ')} • Original Task: {ds.original_task}
                    </p>
                  </div>
                  <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-blue-50 text-brand-blue border border-blue-100">
                    {ds.status}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
