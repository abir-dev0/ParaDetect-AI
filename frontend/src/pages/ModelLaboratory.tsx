import React, { useState, useEffect } from 'react';
import { FlaskConical, Play, Cpu, Zap, Scale, Layers } from 'lucide-react';
import { getModels, runModelLaboratoryComparison } from '../services/api';
import { ModelInfo, SingleModelComparisonResult } from '../types';

export const ModelLaboratoryPage: React.FC = () => {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [testText1, setTestText1] = useState(
    'Convolutional neural networks apply learnable kernel filters across spatial dimensions to extract hierarchical image features.'
  );
  const [testText2, setTestText2] = useState(
    'By sliding parameterized filters over visual inputs, CNN architectures capture spatial hierarchies of patterns for visual recognition.'
  );
  const [comparisonResults, setComparisonResults] = useState<SingleModelComparisonResult[]>([]);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    getModels()
      .then((data) => setModels(data))
      .catch((err) => console.error("Error loading models:", err));
  }, []);

  const handleRunComparison = async () => {
    setRunning(true);
    try {
      const res = await runModelLaboratoryComparison(testText1, testText2);
      setComparisonResults(res.results);
    } catch (err) {
      console.error("Comparison laboratory failed:", err);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Intro Banner */}
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
        <div className="flex items-center space-x-3 mb-2">
          <div className="w-8 h-8 rounded-lg bg-indigo-50 text-indigo-600 flex items-center justify-center">
            <FlaskConical className="w-4 h-4" />
          </div>
          <h2 className="text-base font-bold text-slate-900">Multi-Model Comparative Laboratory</h2>
        </div>
        <p className="text-xs text-slate-500 leading-relaxed max-w-4xl">
          Evaluate how different NLP architectural paradigms behave on identical input pairs:
          Lexical n-gram matching (TF-IDF), Bi-Encoder Dense Embedding space (Sentence-BERT),
          and Joint Full-Attention Cross-Encoding (Cross-Encoder).
        </p>
      </div>

      {/* Test Benchmark Inputs */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
        <div className="flex items-center justify-between">
          <span className="text-xs font-bold uppercase tracking-wider text-slate-700">Test Paraphrase Pair</span>
          <button
            onClick={handleRunComparison}
            disabled={running}
            className="px-4 py-2 bg-brand-blue hover:bg-blue-600 disabled:opacity-50 text-white rounded-lg text-xs font-semibold transition-colors flex items-center space-x-2 shadow-sm"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            <span>{running ? 'Benchmarking Models...' : 'Execute Comparative Benchmark'}</span>
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label className="text-[11px] font-medium text-slate-500 block mb-1">Text 1 (Reference)</label>
            <textarea
              value={testText1}
              onChange={(e) => setTestText1(e.target.value)}
              rows={3}
              className="w-full p-2.5 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-800 resize-none"
            />
          </div>
          <div>
            <label className="text-[11px] font-medium text-slate-500 block mb-1">Text 2 (Transformed/Paraphrased)</label>
            <textarea
              value={testText2}
              onChange={(e) => setTestText2(e.target.value)}
              rows={3}
              className="w-full p-2.5 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-800 resize-none"
            />
          </div>
        </div>
      </div>

      {/* Model Benchmark Comparative Cards */}
      {comparisonResults.length > 0 && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {comparisonResults.map((res) => (
            <div key={res.model_id} className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-900">{res.model_name}</span>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-600">
                    {res.latency_ms} ms
                  </span>
                </div>

                <div className="mt-4 p-3 bg-slate-50 rounded-lg border border-slate-100">
                  <span className="text-[11px] text-slate-500 font-medium">Similarity Score</span>
                  <div className="flex items-baseline space-x-2 mt-0.5">
                    <span className="text-2xl font-bold text-brand-blue">{(res.similarity_score * 100).toFixed(1)}%</span>
                    <span className="text-xs text-slate-400">cosine / cross-attn</span>
                  </div>
                </div>

                <div className="mt-3">
                  <span className="text-[11px] text-slate-500 font-medium">Classification:</span>
                  <p className="text-xs font-semibold text-slate-800 mt-0.5">{res.classification}</p>
                </div>

                <p className="text-[11px] text-slate-500 mt-3 italic leading-relaxed">
                  "{res.notes}"
                </p>
              </div>

              <div className="mt-4 pt-3 border-t border-slate-100 flex items-center justify-between text-[11px] text-slate-400">
                <span>Confidence: {(res.confidence * 100).toFixed(0)}%</span>
                <span className="font-mono">{res.model_id}</span>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Active Model Stack Inventory */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-4 border-b border-slate-200 bg-slate-50/50">
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-800">
            NLP Architectural Catalog & Checkpoint Inventory
          </h3>
        </div>
        <div className="divide-y divide-slate-100">
          {models.map((m) => (
            <div key={m.id} className="p-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div className="max-w-2xl">
                <div className="flex items-center space-x-2">
                  <span className="text-sm font-bold text-slate-900">{m.name}</span>
                  <span className="px-2 py-0.5 text-[10px] font-mono rounded bg-slate-100 text-slate-600 border border-slate-200">
                    {m.architecture}
                  </span>
                </div>
                <p className="text-xs text-slate-500 mt-1">{m.description}</p>
                <div className="flex flex-wrap gap-1.5 mt-2">
                  {m.supported_languages.map((l) => (
                    <span key={l} className="text-[10px] uppercase font-mono px-1.5 py-0.5 rounded bg-blue-50 text-blue-700">
                      {l}
                    </span>
                  ))}
                  <span className="text-[10px] text-slate-400 ml-2">Params: {m.parameters_count}</span>
                </div>
              </div>

              <div className="flex items-center space-x-3">
                <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-100 text-emerald-800">
                  {m.status.toUpperCase()}
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
