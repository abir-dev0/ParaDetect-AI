import React, { useState } from 'react';
import { ShieldAlert, Play, TrendingDown, CheckCircle2, AlertTriangle } from 'lucide-react';
import { runAdversarialTest } from '../services/api';

export const AdversarialTestingPage: React.FC = () => {
  const [inputText, setInputText] = useState(
    'Support Vector Machines identify an optimal hyperplane that maximizes the geometric margin between two distinct classes of data points in a high-dimensional feature space.'
  );
  const [results, setResults] = useState<any[]>([]);
  const [running, setRunning] = useState(false);

  const handleRun = async () => {
    setRunning(true);
    try {
      const res = await runAdversarialTest(inputText);
      setResults(res.results);
    } catch (err) {
      console.error("Adversarial test error:", err);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Intro Box */}
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
        <div className="flex items-center space-x-3 mb-2">
          <div className="w-8 h-8 rounded-lg bg-amber-50 text-amber-600 flex items-center justify-center">
            <ShieldAlert className="w-4 h-4" />
          </div>
          <h2 className="text-base font-bold text-slate-900">Adversarial Paraphrase Robustness Suite</h2>
        </div>
        <p className="text-xs text-slate-500 leading-relaxed max-w-4xl">
          Stress-test plagiarism detection models against intentional evasion strategies:
          automated synonym substitution, active/passive voice transformation, LLM rewrite attacks,
          and back-translation loops. Measures empirical degradation of cosine and cross-attention scores.
        </p>
      </div>

      {/* Input Passage */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
        <div className="flex items-center justify-between">
          <span className="text-xs font-bold uppercase tracking-wider text-slate-700">Reference Passage</span>
          <button
            onClick={handleRun}
            disabled={running}
            className="px-4 py-2 bg-brand-blue hover:bg-blue-600 disabled:opacity-50 text-white rounded-lg text-xs font-semibold transition-colors flex items-center space-x-2 shadow-sm"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            <span>{running ? 'Simulating Perturbations...' : 'Launch Adversarial Attacks'}</span>
          </button>
        </div>

        <textarea
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          rows={3}
          className="w-full p-3 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-800 resize-none font-serif leading-relaxed"
        />
      </div>

      {/* Attack Results Grid */}
      {results.length > 0 && (
        <div className="space-y-4">
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700">
            Perturbation Evaluation & Model Resilience Breakdown
          </h3>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {results.map((r, i) => (
              <div key={i} className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-bold text-slate-900">{r.transformation_name}</span>
                    <span className="text-xs font-bold text-rose-600 flex items-center space-x-1">
                      <TrendingDown className="w-3.5 h-3.5" />
                      <span>-{r.performance_drop_percentage}%</span>
                    </span>
                  </div>

                  <p className="text-xs text-slate-500 mt-2 p-2.5 bg-slate-50 rounded border border-slate-100 font-mono text-[11px]">
                    {r.perturbed_text}
                  </p>

                  {/* Comparative Model Scores */}
                  <div className="grid grid-cols-3 gap-2 mt-4 text-center">
                    <div className="p-2 bg-slate-50 rounded border border-slate-100">
                      <span className="text-[10px] text-slate-400 uppercase font-semibold block">TF-IDF</span>
                      <span className="text-xs font-bold text-slate-700">{(r.tfidf_similarity * 100).toFixed(0)}%</span>
                    </div>
                    <div className="p-2 bg-blue-50/60 rounded border border-blue-100">
                      <span className="text-[10px] text-brand-blue uppercase font-semibold block">S-BERT</span>
                      <span className="text-xs font-bold text-brand-blue">{(r.sbert_similarity * 100).toFixed(0)}%</span>
                    </div>
                    <div className="p-2 bg-violet-50/60 rounded border border-violet-100">
                      <span className="text-[10px] text-brand-violet uppercase font-semibold block">Cross-Enc</span>
                      <span className="text-xs font-bold text-brand-violet">{(r.cross_encoder_similarity * 100).toFixed(0)}%</span>
                    </div>
                  </div>
                </div>

                <div className="mt-4 pt-3 border-t border-slate-100 flex items-center justify-between text-[11px]">
                  <span className="text-slate-500">Robustness Verdict:</span>
                  <span className="font-semibold text-slate-800">{r.robustness_status}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
