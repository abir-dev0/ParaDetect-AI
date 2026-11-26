import React, { useState } from 'react';
import { Languages, ArrowRightLeft, Sparkles, BookOpen, Check } from 'lucide-react';
import { runCrossLingualComparison } from '../services/api';

export const CrossLingualPage: React.FC = () => {
  const [sourceText, setSourceText] = useState(
    'Machine learning models optimize parameters using gradient descent algorithms to minimize empirical loss.'
  );
  const [targetText, setTargetText] = useState(
    "Les algorithmes d'apprentissage automatique optimisent leurs paramètres par descente de gradient pour minimiser la perte empirique."
  );
  const [srcLang, setSrcLang] = useState('en');
  const [tgtLang, setTgtLang] = useState('fr');
  const [result, setResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  const handleSwap = () => {
    const tempText = sourceText;
    setSourceText(targetText);
    setTargetText(tempText);

    const tempLang = srcLang;
    setSrcLang(tgtLang);
    setTgtLang(tempLang);
  };

  const handleRun = async () => {
    setLoading(true);
    try {
      const res = await runCrossLingualComparison(sourceText, targetText, srcLang, tgtLang);
      setResult(res);
    } catch (err) {
      console.error("Cross-lingual test failed:", err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Intro Box */}
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
        <div className="flex items-center space-x-3 mb-2">
          <div className="w-8 h-8 rounded-lg bg-blue-50 text-brand-blue flex items-center justify-center">
            <Languages className="w-4 h-4" />
          </div>
          <h2 className="text-base font-bold text-slate-900">Cross-Lingual Semantic Plagiarism Verification</h2>
        </div>
        <p className="text-xs text-slate-500 leading-relaxed max-w-4xl">
          Detecting translated textual reuse where a student translates an academic publication from English to French
          (or French to English) while restructuring phrases. Multilingual Sentence-BERT maps both languages into a shared dense vector space.
        </p>
      </div>

      {/* Language Selector & Swap */}
      <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm flex items-center justify-between gap-4">
        <div className="flex items-center space-x-3 text-xs">
          <span className="font-semibold text-slate-700">Source Language:</span>
          <select
            value={srcLang}
            onChange={(e) => setSrcLang(e.target.value)}
            className="p-1.5 bg-slate-50 border border-slate-300 rounded font-semibold text-slate-800"
          >
            <option value="en">English (EN)</option>
            <option value="fr">French (FR)</option>
            <option value="ar">Arabic (AR - Experimental)</option>
          </select>
        </div>

        <button
          onClick={handleSwap}
          className="p-2 bg-slate-100 hover:bg-slate-200 text-slate-600 rounded-lg text-xs font-semibold flex items-center space-x-1.5 transition-colors"
          title="Swap source and target passages"
        >
          <ArrowRightLeft className="w-3.5 h-3.5" />
          <span>Swap Directions</span>
        </button>

        <div className="flex items-center space-x-3 text-xs">
          <span className="font-semibold text-slate-700">Compared Language:</span>
          <select
            value={tgtLang}
            onChange={(e) => setTgtLang(e.target.value)}
            className="p-1.5 bg-slate-50 border border-slate-300 rounded font-semibold text-slate-800"
          >
            <option value="fr">French (FR)</option>
            <option value="en">English (EN)</option>
            <option value="ar">Arabic (AR - Experimental)</option>
          </select>
        </div>

        <button
          onClick={handleRun}
          disabled={loading}
          className="px-5 py-2 bg-brand-blue hover:bg-blue-600 disabled:opacity-50 text-white rounded-lg text-xs font-semibold transition-colors shadow-sm"
        >
          {loading ? 'Aligning Embeddings...' : 'Evaluate Cross-Lingual Match'}
        </button>
      </div>

      {/* Dual Inputs */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <span className="text-xs font-bold uppercase tracking-wider text-slate-600 block mb-2">
            Original Text ({srcLang.toUpperCase()})
          </span>
          <textarea
            value={sourceText}
            onChange={(e) => setSourceText(e.target.value)}
            rows={6}
            className="w-full p-3 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-800 resize-none font-serif leading-relaxed"
          />
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <span className="text-xs font-bold uppercase tracking-wider text-slate-600 block mb-2">
            Translated / Paraphrased Text ({tgtLang.toUpperCase()})
          </span>
          <textarea
            value={targetText}
            onChange={(e) => setTargetText(e.target.value)}
            rows={6}
            className="w-full p-3 bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-800 resize-none font-serif leading-relaxed"
          />
        </div>
      </div>

      {/* Result Card */}
      {result && (
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
            <div>
              <span className="text-xs text-slate-500 font-semibold uppercase">Classification</span>
              <h3 className="text-lg font-bold text-slate-900 mt-0.5">{result.predicted_relationship}</h3>
            </div>
            <div className="text-right">
              <span className="text-xs text-slate-500 font-semibold uppercase">Cross-Lingual Cosine</span>
              <p className="text-2xl font-bold text-brand-blue mt-0.5">{(result.cross_lingual_similarity * 100).toFixed(1)}%</p>
            </div>
          </div>

          <div className="p-4 bg-slate-50 rounded-lg border border-slate-200 text-xs text-slate-700">
            <span className="font-bold text-slate-900">Cross-Lingual Explanation: </span>
            {result.explanation}
          </div>

          <div>
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-800 mb-3">
              Identified Multilingual Semantic Equivalences
            </h4>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              {result.concept_mappings?.map((c: any, i: number) => (
                <div key={i} className="p-3 bg-blue-50/50 rounded-lg border border-blue-100 text-xs flex flex-col justify-between">
                  <span className="font-semibold text-slate-800 font-mono">{c.source_term}</span>
                  <span className="text-slate-400 text-[10px] my-1">⇄</span>
                  <span className="font-semibold text-brand-blue font-mono">{c.target_term}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
