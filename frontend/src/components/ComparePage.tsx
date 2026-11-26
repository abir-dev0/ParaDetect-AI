import React, { useState } from 'react';
import { ArrowLeftRight, Loader2, RotateCcw, Lightbulb, SlidersHorizontal, Sparkles } from 'lucide-react';
import { compareTexts } from '../services/api';
import { TextComparisonResponse } from '../types';
import { ResultCard } from './ResultCard';

const PRESETS = [
  {
    label: 'Paraphrase simple',
    text1: 'Le changement climatique représente une menace majeure pour notre planète et l\'avenir de l\'humanité.',
    text2: 'La crise climatique constitue un danger considérable pour la Terre et les générations futures.',
  },
  {
    label: 'Textes indépendants',
    text1: 'La photosynthèse est le processus par lequel les plantes convertissent la lumière en énergie chimique.',
    text2: 'Les abeilles jouent un rôle crucial dans la pollinisation des plantes à fleurs du monde entier.',
  },
  {
    label: 'Copie directe',
    text1: 'Les réseaux de neurones artificiels sont inspirés du fonctionnement du cerveau humain.',
    text2: 'Les réseaux de neurones artificiels sont inspirés du fonctionnement du cerveau humain.',
  },
];

type Sensitivity = 'tolerant' | 'standard' | 'strict';

const SENSITIVITY_OPTIONS: { value: Sensitivity; label: string; desc: string }[] = [
  { value: 'tolerant',  label: 'Tolérant',  desc: 'Moins de faux positifs – adapté pour usage informel' },
  { value: 'standard', label: 'Standard',  desc: 'Équilibre précision / rappel (recommandé)' },
  { value: 'strict',   label: 'Strict',    desc: 'Seuil rigoureux – pour usage académique' },
];

export function ComparePage() {
  const [text1, setText1] = useState('');
  const [text2, setText2] = useState('');
  const [sensitivity, setSensitivity] = useState<Sensitivity>('standard');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<TextComparisonResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!text1.trim() || !text2.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const data = await compareTexts(text1, text2, 'source_aware', undefined, undefined, sensitivity);
      setResult(data);
      setTimeout(() => {
        document.getElementById('result-anchor')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 100);
    } catch (err: any) {
      setError(err?.response?.data?.detail ?? 'Une erreur est survenue. Veuillez réessayer.');
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setText1('');
    setText2('');
    setResult(null);
    setError(null);
  };

  const applyPreset = (p: typeof PRESETS[0]) => {
    setText1(p.text1);
    setText2(p.text2);
    setResult(null);
    setError(null);
  };

  return (
    <div className="max-w-4xl mx-auto px-4 py-10">
      <div className="mb-8">
        <div className="flex items-center gap-3 mb-2">
          <div className="w-10 h-10 rounded-2xl bg-slate-100 flex items-center justify-center text-[#172554]">
            <ArrowLeftRight className="w-5 h-5" />
          </div>
          <h1 className="text-2xl font-bold text-[#172554]">Comparer deux textes</h1>
        </div>
        <p className="text-slate-500 text-sm">
          Collez deux extraits pour mesurer leur similarité sémantique et détecter d'éventuelles reformulations.
        </p>
      </div>

      {/* Presets */}
      <div className="flex flex-wrap gap-2 mb-6 items-center">
        <span className="flex items-center gap-1 text-xs text-slate-500 font-medium">
          <Lightbulb className="w-3.5 h-3.5 text-amber-500" /> Exemples :
        </span>
        {PRESETS.map((p) => (
          <button
            key={p.label}
            onClick={() => applyPreset(p)}
            className="px-3.5 py-1 rounded-full text-xs bg-white hover:bg-slate-50 text-slate-600 hover:text-[#172554] border border-slate-200 transition-colors shadow-2xs cursor-pointer"
          >
            {p.label}
          </button>
        ))}
      </div>

      {/* Sensitivity selector */}
      <div className="mb-6 p-4 rounded-3xl border border-slate-200/80 bg-white shadow-2xs">
        <div className="flex items-center gap-2 mb-3">
          <SlidersHorizontal className="w-4 h-4 text-slate-500" />
          <span className="text-xs font-bold text-[#172554] uppercase tracking-wider">Sensibilité de détection</span>
        </div>
        <div className="flex flex-wrap gap-2">
          {SENSITIVITY_OPTIONS.map((opt) => (
            <button
              key={opt.value}
              type="button"
              onClick={() => setSensitivity(opt.value)}
              title={opt.desc}
              className={`px-4 py-1.5 rounded-full text-xs font-semibold border transition-all cursor-pointer ${
                sensitivity === opt.value
                  ? 'bg-[#172554] text-white border-[#172554] shadow-xs'
                  : 'bg-white text-slate-600 border-slate-200 hover:border-slate-300'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
        <p className="mt-2 text-xs text-slate-400">
          {SENSITIVITY_OPTIONS.find(o => o.value === sensitivity)?.desc}
        </p>
      </div>

      <form onSubmit={handleSubmit} className="space-y-5">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* Text A */}
          <div className="flex flex-col gap-2">
            <label className="text-xs font-bold text-slate-600 uppercase tracking-wider flex justify-between">
              <span>Texte A (Référence)</span>
              <span className="text-xs font-normal text-slate-400">{text1.length} car.</span>
            </label>
            <textarea
              value={text1}
              onChange={(e) => setText1(e.target.value)}
              placeholder="Collez le premier extrait textuel..."
              rows={9}
              className="w-full rounded-2xl border border-slate-200 bg-white p-4 text-sm text-slate-800 placeholder-slate-400 resize-none focus:outline-none focus:ring-2 focus:ring-[#172554]/10 focus:border-[#172554] transition shadow-2xs"
            />
          </div>

          {/* Text B */}
          <div className="flex flex-col gap-2">
            <label className="text-xs font-bold text-slate-600 uppercase tracking-wider flex justify-between">
              <span>Texte B (À comparer)</span>
              <span className="text-xs font-normal text-slate-400">{text2.length} car.</span>
            </label>
            <textarea
              value={text2}
              onChange={(e) => setText2(e.target.value)}
              placeholder="Collez le second extrait textuel..."
              rows={9}
              className="w-full rounded-2xl border border-slate-200 bg-white p-4 text-sm text-slate-800 placeholder-slate-400 resize-none focus:outline-none focus:ring-2 focus:ring-[#172554]/10 focus:border-[#172554] transition shadow-2xs"
            />
          </div>
        </div>

        <div className="flex items-center gap-3">
          <button
            type="submit"
            disabled={loading || !text1.trim() || !text2.trim()}
            className="flex items-center gap-2 px-7 py-3 rounded-full bg-[#172554] hover:bg-[#1e3a8a] text-white font-semibold text-sm shadow-xs hover:shadow-sm transition-all disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
          >
            {loading ? (
              <><Loader2 className="w-4 h-4 animate-spin text-white" /> Comparaison…</>
            ) : (
              <><Sparkles className="w-4 h-4 text-amber-400" /> Comparer les textes</>
            )}
          </button>

          {(text1 || text2 || result) && (
            <button
              type="button"
              onClick={handleReset}
              className="flex items-center gap-2 px-5 py-3 rounded-full bg-slate-100 hover:bg-slate-200 text-slate-600 font-medium text-sm transition-colors cursor-pointer"
            >
              <RotateCcw className="w-4 h-4" /> Réinitialiser
            </button>
          )}
        </div>
      </form>

      {/* Error */}
      {error && (
        <div className="mt-6 rounded-2xl border border-rose-200 bg-rose-50/80 p-4 text-sm text-rose-700">
          {error}
        </div>
      )}

      {/* Result */}
      {result && (
        <div id="result-anchor" className="mt-10">
          <p className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-3">Diagnostic</p>
          <ResultCard result={result} />
        </div>
      )}
    </div>
  );
}
