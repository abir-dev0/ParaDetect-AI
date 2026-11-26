import React, { useState } from 'react';
import { Bot, Loader2, RotateCcw, Lightbulb, AlertTriangle, CheckCircle, HelpCircle, Sparkles, BookOpen } from 'lucide-react';
import { analyzeAIText } from '../services/api';
import { AIDetectionResponse } from '../types';

const PRESETS = [
  {
    label: 'Style IA (uniforme & connecteurs redondants)',
    text: "En outre, il convient de noter que l'intégration des technologies émergentes joue un rôle crucial dans la transformation organisationnelle. Par ailleurs, force est de constater que ces avancées permettent d'optimiser l'ensemble des processus décisionnels. En conclusion, il est important de souligner que cette dynamique novatrice façonne durablement l'avenir de notre écosystème.",
  },
  {
    label: 'Style Humain (rythme asymétrique & spontané)',
    text: "Hier soir, j'ai relu mes notes de cours. Rien n'allait ! Le modèle ne voulait pas converger, et après trois heures à fouiller dans la doc de PyTorch, j'ai enfin compris mon erreur : un simple oubli dans la fonction de perte.",
  },
];

export function AIDetectionPage() {
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<AIDetectionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showModelsDetails, setShowModelsDetails] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const data = await analyzeAIText(text);
      setResult(data);
      setTimeout(() => {
        document.getElementById('ai-result-anchor')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 100);
    } catch (err: any) {
      setError(err?.response?.data?.detail ?? 'Une erreur est survenue lors de l\'analyse stylistique.');
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setText('');
    setResult(null);
    setError(null);
  };

  const applyPreset = (p: typeof PRESETS[0]) => {
    setText(p.text);
    setResult(null);
    setError(null);
  };

  const getVerdictBadge = (verdict: string) => {
    if (verdict.includes('IA') || verdict.includes('AI')) {
      return {
        bg: 'bg-rose-50 border-rose-200 text-rose-800',
        icon: <AlertTriangle className="w-5 h-5 text-rose-600" />,
        label: 'Motifs stylistiques d\'IA détectés',
      };
    }
    if (verdict.includes('humain') || verdict.includes('Human')) {
      return {
        bg: 'bg-emerald-50 border-emerald-200 text-emerald-800',
        icon: <CheckCircle className="w-5 h-5 text-emerald-600" />,
        label: 'Style naturel / Probablement humain',
      };
    }
    return {
      bg: 'bg-amber-50 border-amber-200 text-amber-800',
      icon: <HelpCircle className="w-5 h-5 text-amber-600" />,
      label: 'Résultat mixte / Non concluant',
    };
  };

  return (
    <div className="max-w-4xl mx-auto px-4 py-10">
      <div className="mb-8">
        <div className="flex items-center gap-3 mb-2">
          <div className="w-10 h-10 rounded-2xl bg-slate-100 flex items-center justify-center text-[#172554]">
            <Bot className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-2xl font-bold text-[#172554]">Détection de texte généré par IA</h1>
            <p className="text-xs text-slate-500 font-medium">Analyse stylométrique & validation multi-modèles</p>
          </div>
        </div>
        <p className="text-slate-600 text-sm">
          Évalue la régularité structurelle (burstiness), la diversité lexicale et la présence de connecteurs formels.
        </p>
      </div>

      {/* Exemples */}
      <div className="flex flex-wrap gap-2 mb-6 items-center">
        <span className="flex items-center gap-1 text-xs text-slate-500 font-medium">
          <Lightbulb className="w-3.5 h-3.5 text-amber-500" /> Exemples :
        </span>
        {PRESETS.map((p) => (
          <button
            key={p.label}
            onClick={() => applyPreset(p)}
            className="px-3.5 py-1 rounded-full text-xs bg-white hover:bg-slate-50 text-slate-600 hover:text-[#172554] border border-slate-200 transition-colors shadow-2xs cursor-pointer font-medium"
          >
            {p.label}
          </button>
        ))}
      </div>

      <form onSubmit={handleSubmit} className="space-y-5">
        <div className="flex flex-col gap-2">
          <label className="text-xs font-bold text-slate-600 uppercase tracking-wider flex justify-between">
            <span>Texte à évaluer</span>
            <span className="text-xs font-normal text-slate-400">
              {text.trim().split(/\s+/).filter(Boolean).length} mots | {text.length} caractères
            </span>
          </label>
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Collez ici le texte à analyser (au moins 20 caractères)..."
            rows={8}
            className="w-full rounded-2xl border border-slate-200 bg-white p-4 text-sm text-slate-800 placeholder-slate-400 resize-none focus:outline-none focus:ring-2 focus:ring-[#172554]/10 focus:border-[#172554] transition shadow-2xs"
          />
        </div>

        <div className="flex items-center gap-3">
          <button
            type="submit"
            disabled={loading || text.trim().length < 20}
            className="flex items-center gap-2 px-7 py-3 rounded-full bg-[#172554] hover:bg-[#1e3a8a] text-white font-semibold text-sm shadow-xs hover:shadow-sm transition-all disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
          >
            {loading ? (
              <><Loader2 className="w-4 h-4 animate-spin text-white" /> Analyse stylométrique...</>
            ) : (
              <><Sparkles className="w-4 h-4 text-amber-400" /> Analyser le style</>
            )}
          </button>

          {(text || result) && (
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

      {error && (
        <div className="mt-6 rounded-2xl border border-rose-200 bg-rose-50/80 p-4 text-sm text-rose-700">
          {error}
        </div>
      )}

      {/* Résultat */}
      {result && (
        <div id="ai-result-anchor" className="mt-10 space-y-6">
          <p className="text-xs font-bold text-slate-400 uppercase tracking-widest">Résultats de l'analyse</p>

          {/* Verdict Banner */}
          {(() => {
            const badge = getVerdictBadge(result.verdict);
            return (
              <div className={`p-5 rounded-3xl border ${badge.bg} flex items-start gap-4 shadow-2xs`}>
                <div className="mt-0.5">{badge.icon}</div>
                <div className="flex-1">
                  <div className="flex items-center justify-between flex-wrap gap-2">
                    <h3 className="text-base font-bold text-slate-900">{badge.label}</h3>
                    <span className="text-xs px-3 py-1 rounded-full font-bold bg-white text-slate-800 border border-slate-200 shadow-2xs">
                      Indice calibré : {Math.round(result.confidence_score * 100)}%
                    </span>
                  </div>
                  <p className="text-xs text-slate-500 mt-1">
                    Évalué sur {result.sentence_count} phrase(s) et {result.word_count} mot(s).
                  </p>
                </div>
              </div>
            );
          })()}

          {/* Stylistic Metrics Grid */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="p-4 rounded-3xl border border-slate-200/80 bg-white shadow-2xs">
              <span className="text-[11px] font-bold text-slate-400 uppercase tracking-wider">Burstiness (Variance)</span>
              <p className="text-2xl font-bold text-[#172554] mt-1">{result.burstiness_score}</p>
              <p className="text-xs text-slate-500 mt-1">
                {result.burstiness_score < 0.25 ? '⚠️ Phrases uniformes (typique IA)' : '✓ Cadence variée et naturelle'}
              </p>
            </div>

            <div className="p-4 rounded-3xl border border-slate-200/80 bg-white shadow-2xs">
              <span className="text-[11px] font-bold text-slate-400 uppercase tracking-wider">Diversité lexicale (TTR)</span>
              <p className="text-2xl font-bold text-[#172554] mt-1">{Math.round(result.type_token_ratio * 100)}%</p>
              <p className="text-xs text-slate-500 mt-1">
                {result.type_token_ratio < 0.45 ? '⚠️ Vocabulaire restreint' : '✓ Richesse lexicale satisfaisante'}
              </p>
            </div>

            <div className="p-4 rounded-3xl border border-slate-200/80 bg-white shadow-2xs">
              <span className="text-[11px] font-bold text-slate-400 uppercase tracking-wider">Indice de répétition</span>
              <p className="text-2xl font-bold text-[#172554] mt-1">{Math.round(result.repetition_index * 100)}%</p>
              <p className="text-xs text-slate-500 mt-1">Ratio de redondance morphologique</p>
            </div>
          </div>

          {/* Indices linguistiques observés */}
          {result.linguistic_cues && result.linguistic_cues.length > 0 && (
            <div className="p-5 rounded-3xl border border-slate-200/80 bg-white shadow-2xs">
              <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider mb-3">Indices stylistiques relevés</h4>
              <ul className="space-y-2 text-sm text-slate-700">
                {result.linguistic_cues.map((cue, idx) => (
                  <li key={idx} className="flex items-start gap-2">
                    <span className="text-amber-500 font-bold">•</span>
                    <span>{cue}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Comparaison multi-modèles */}
          {result.models_comparison && (
            <div className="p-5 rounded-3xl border border-slate-200/80 bg-white shadow-2xs space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold text-slate-700 uppercase tracking-wider">
                  Validation multi-modèles (Recherche)
                </span>
                <button
                  type="button"
                  onClick={() => setShowModelsDetails(!showModelsDetails)}
                  className="text-xs font-semibold text-[#172554] hover:underline cursor-pointer"
                >
                  {showModelsDetails ? 'Masquer' : 'Afficher les 3 modèles'}
                </button>
              </div>

              {showModelsDetails && (
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 pt-2">
                  <div className="p-3 rounded-2xl bg-slate-50 border border-slate-200/70 text-xs">
                    <p className="font-bold text-slate-800">Modèle A : Heuristique</p>
                    <p className="text-slate-600 font-medium mt-1">Score : {Math.round((result.models_comparison.heuristic?.stylistic_score ?? 0) * 100)}%</p>
                    <p className="text-slate-400 text-[11px] mt-0.5">Règles empiriques</p>
                  </div>
                  <div className="p-3 rounded-2xl bg-slate-50 border border-slate-200/70 text-xs">
                    <p className="font-bold text-slate-800">Modèle B : Random Forest</p>
                    <p className="text-slate-600 font-medium mt-1">Proba : {Math.round((result.models_comparison.traditional_ml?.ai_probability ?? 0) * 100)}%</p>
                    <p className="text-slate-400 text-[11px] mt-0.5">Stylométrie calibrée</p>
                  </div>
                  <div className="p-3 rounded-2xl bg-slate-50 border border-slate-200/70 text-xs">
                    <p className="font-bold text-slate-800">Modèle C : Transformer</p>
                    <p className="text-slate-600 font-medium mt-1">Proba : {Math.round((result.models_comparison.transformer?.ai_probability ?? 0) * 100)}%</p>
                    <p className="text-slate-400 text-[11px] mt-0.5">S-BERT multilingue</p>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Discussion critique de fiabilité académique */}
          <div className="p-5 rounded-3xl border border-amber-200/80 bg-amber-50/40 text-slate-800 shadow-2xs">
            <div className="flex items-center gap-2 font-bold text-amber-950 text-xs mb-2">
              <BookOpen className="w-4 h-4 text-amber-600" />
              <span>Discussion scientifique sur la fiabilité</span>
            </div>
            <div className="space-y-1.5 text-xs leading-relaxed text-slate-600">
              <p>
                <strong>1. Nature statistique :</strong> La détection ne repose pas sur une signature binaire infaillible, mais sur des indices de régularité syntaxique.
              </p>
              <p>
                <strong>2. Faux positifs :</strong> Un style académique rigide ou des auteurs non-natifs peuvent être signalés à tort.
              </p>
              <p>
                <strong>3. Usage institutionnel :</strong> {result.disclaimer}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
