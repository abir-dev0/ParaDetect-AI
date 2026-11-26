import React, { useState } from 'react';
import { Settings as SettingsIcon, Sliders, Shield, Save, Check } from 'lucide-react';

export const SettingsPage: React.FC = () => {
  const [indepThresh, setIndepThresh] = useState(0.35);
  const [reviewLower, setReviewLower] = useState(0.50);
  const [reviewUpper, setReviewUpper] = useState(0.72);
  const [chunkSentences, setChunkSentences] = useState(4);
  const [chunkOverlap, setChunkOverlap] = useState(1);
  const [saved, setSaved] = useState(false);

  const handleSave = () => {
    setSaved(true);
    setTimeout(() => setSaved(false), 2500);
  };

  return (
    <div className="space-y-6 max-w-4xl">
      {/* Title */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex items-center justify-between">
        <div>
          <h2 className="text-base font-bold text-slate-900">System Parameters & Detection Thresholds</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Configure empirical thresholds, sliding window segmentation parameters, and calibration bounds.
          </p>
        </div>
        <button
          onClick={handleSave}
          className="px-4 py-2 bg-brand-blue hover:bg-blue-600 text-white rounded-lg text-xs font-semibold flex items-center space-x-1.5 transition-colors shadow-sm"
        >
          {saved ? <Check className="w-3.5 h-3.5" /> : <Save className="w-3.5 h-3.5" />}
          <span>{saved ? 'Saved Successfully' : 'Save Configuration'}</span>
        </button>
      </div>

      {/* Thresholds Card */}
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-6">
        <h3 className="text-xs font-bold uppercase tracking-wider text-slate-800 flex items-center space-x-2">
          <Sliders className="w-4 h-4 text-brand-blue" />
          <span>Decision Boundary Thresholds</span>
        </h3>

        <div className="space-y-5">
          <div>
            <div className="flex justify-between text-xs font-semibold mb-1">
              <span className="text-slate-700">Independent Writing Threshold (Upper Bound)</span>
              <span className="font-mono text-brand-blue">{indepThresh.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.10"
              max="0.50"
              step="0.01"
              value={indepThresh}
              onChange={(e) => setIndepThresh(parseFloat(e.target.value))}
              className="w-full accent-brand-blue"
            />
            <span className="text-[11px] text-slate-400 block mt-1">
              Pairs with similarity below this value are classified as independent without human intervention.
            </span>
          </div>

          <div>
            <div className="flex justify-between text-xs font-semibold mb-1">
              <span className="text-slate-700">Human Review Uncertain Zone (Lower - Upper)</span>
              <span className="font-mono text-amber-600">[{reviewLower.toFixed(2)} - {reviewUpper.toFixed(2)}]</span>
            </div>
            <div className="grid grid-cols-2 gap-4">
              <input
                type="range"
                min="0.30"
                max="0.60"
                step="0.01"
                value={reviewLower}
                onChange={(e) => setReviewLower(parseFloat(e.target.value))}
                className="w-full accent-amber-500"
              />
              <input
                type="range"
                min="0.61"
                max="0.85"
                step="0.01"
                value={reviewUpper}
                onChange={(e) => setReviewUpper(parseFloat(e.target.value))}
                className="w-full accent-amber-500"
              />
            </div>
            <span className="text-[11px] text-slate-400 block mt-1">
              Pairs within this confidence bracket are flagged as 'Uncertain: human review recommended'.
            </span>
          </div>
        </div>
      </div>

      {/* Document Segmentation */}
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-4">
        <h3 className="text-xs font-bold uppercase tracking-wider text-slate-800">
          Document Passage Chunking
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div>
            <label className="font-semibold text-slate-700 block mb-1">Sentences per Passage Window</label>
            <input
              type="number"
              min={2}
              max={10}
              value={chunkSentences}
              onChange={(e) => setChunkSentences(parseInt(e.target.value) || 4)}
              className="w-full p-2 bg-slate-50 border border-slate-200 rounded text-slate-800 font-mono"
            />
          </div>
          <div>
            <label className="font-semibold text-slate-700 block mb-1">Sentence Overlap (Step Size)</label>
            <input
              type="number"
              min={0}
              max={3}
              value={chunkOverlap}
              onChange={(e) => setChunkOverlap(parseInt(e.target.value) || 1)}
              className="w-full p-2 bg-slate-50 border border-slate-200 rounded text-slate-800 font-mono"
            />
          </div>
        </div>
      </div>

      {/* Ethical Research Disclaimer */}
      <div className="p-4 rounded-xl bg-slate-100 border border-slate-200 text-xs text-slate-600 leading-relaxed">
        <div className="flex items-center space-x-2 font-bold text-slate-800 mb-1">
          <Shield className="w-4 h-4 text-slate-600" />
          <span>Academic NLP Ethics & Investigative Guidelines</span>
        </div>
        ParaDetect AI+ produces probabilistic similarity metrics and structural alignments for academic investigation.
        Outputs must never be interpreted as an automated disciplinary accusation or definitive judgment of plagiarism.
      </div>
    </div>
  );
};
