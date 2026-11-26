import React from 'react';
import { CheckCircle, AlertTriangle, XCircle, Eye } from 'lucide-react';
import { TextComparisonResponse } from '../types';

interface ResultCardProps {
  result: TextComparisonResponse;
}

const CLASS_LABELS: Record<string, string> = {
  'Direct plagiarism': 'Copie directe',
  'Human paraphrase': 'Reformulation manuelle',
  'AI-generated paraphrase': 'Reformulation sémantique (IA)',
  'Cross-lingual paraphrase': 'Traduction-plagiat',
  'Summarized or structurally modified source': 'Résumé ou refonte structurelle',
  'Same topic but independently written': 'Même sujet, rédaction indépendante',
  'Independent writing': 'Rédaction originale indépendante',
};

function getVerdict(decision: string) {
  if (decision === 'Likely independent') {
    return {
      icon: <CheckCircle className="w-7 h-7 text-emerald-600" />,
      label: 'Textes indépendants',
      sublabel: 'Aucune réutilisation suspecte n\'a été détectée.',
      color: 'emerald',
      barColor: 'bg-emerald-500',
      bgColor: 'bg-emerald-50/50',
      borderColor: 'border-emerald-200',
      textColor: 'text-emerald-900',
      badgeBg: 'bg-emerald-100 text-emerald-800 border border-emerald-200',
    };
  }
  if (decision === 'Potential semantic reuse') {
    return {
      icon: <XCircle className="w-7 h-7 text-rose-600" />,
      label: 'Réutilisation sémantique probable',
      sublabel: 'Des similitudes importantes ont été identifiées entre les deux textes.',
      color: 'rose',
      barColor: 'bg-rose-500',
      bgColor: 'bg-rose-50/50',
      borderColor: 'border-rose-200',
      textColor: 'text-rose-900',
      badgeBg: 'bg-rose-100 text-rose-800 border border-rose-200',
    };
  }
  return {
    icon: <AlertTriangle className="w-7 h-7 text-amber-500" />,
    label: 'Vérification manuelle conseillée',
    sublabel: 'Indice statistique ambigu. Une relecture humaine est recommandée.',
    color: 'amber',
    barColor: 'bg-amber-400',
    bgColor: 'bg-amber-50/50',
    borderColor: 'border-amber-200',
    textColor: 'text-amber-900',
    badgeBg: 'bg-amber-100 text-amber-800 border border-amber-200',
  };
}

export function ResultCard({ result }: ResultCardProps) {
  const verdict = getVerdict(result.decision);
  const similarityPct = Math.round(result.similarity_score * 100);
  const lexicalPct = Math.round((result.lexical_similarity ?? 0) * 100);
  const confidencePct = Math.round(result.confidence * 100);
  const classProb = result.class_probabilities?.[result.predicted_relationship];
  const classProbPct = classProb !== undefined ? Math.round(classProb * 100) : confidencePct;
  const userLabel = CLASS_LABELS[result.predicted_relationship] ?? result.predicted_relationship;

  const topAlignments = result.evidence?.aligned_sentences?.slice(0, 3) ?? [];
  const alterations = result.evidence?.altered_expressions?.slice(0, 3) ?? [];

  return (
    <div className={`rounded-3xl border ${verdict.borderColor} ${verdict.bgColor} p-6 space-y-6 shadow-2xs`}>
      {/* Header verdict */}
      <div className="flex items-start gap-4">
        <div className="flex-shrink-0 mt-0.5">{verdict.icon}</div>
        <div>
          <p className={`text-lg font-bold ${verdict.textColor}`}>{verdict.label}</p>
          <p className="text-slate-600 text-xs mt-0.5">{verdict.sublabel}</p>
          <span className={`inline-block mt-2 px-3 py-1 rounded-full text-xs font-semibold ${verdict.badgeBg}`}>
            {userLabel}
          </span>
        </div>
      </div>

      {/* Similarity meter + metrics */}
      <div className="space-y-3">
        <div>
          <div className="flex justify-between items-center mb-1.5">
            <span className="text-xs font-semibold text-slate-700">Similarité sémantique globale</span>
            <span className={`text-base font-bold ${verdict.textColor}`}>{similarityPct}%</span>
          </div>
          <div className="h-2.5 bg-slate-200/80 rounded-full overflow-hidden">
            <div
              className={`h-full rounded-full transition-all duration-700 ${verdict.barColor}`}
              style={{ width: `${similarityPct}%` }}
            />
          </div>
        </div>

        <div className="grid grid-cols-3 gap-3 pt-1">
          <div className="rounded-2xl bg-white border border-slate-200/70 p-3 text-center shadow-2xs">
            <p className="text-[11px] text-slate-500 font-medium">Mots identiques</p>
            <p className="text-base font-bold text-slate-800 mt-0.5">{lexicalPct}%</p>
          </div>
          <div className="rounded-2xl bg-white border border-slate-200/70 p-3 text-center shadow-2xs">
            <p className="text-[11px] text-slate-500 font-medium">Probabilité classe</p>
            <p className="text-base font-bold text-slate-800 mt-0.5">{classProbPct}%</p>
          </div>
          <div className="rounded-2xl bg-white border border-slate-200/70 p-3 text-center shadow-2xs">
            <p className="text-[11px] text-slate-500 font-medium">Confiance</p>
            <p className="text-base font-bold text-[#172554] mt-0.5">{confidencePct}%</p>
          </div>
        </div>
      </div>

      {/* Explanation */}
      {result.explanation && (
        <div className="rounded-2xl bg-white border border-slate-200/70 p-4 space-y-1.5 text-xs text-slate-700 shadow-2xs">
          {result.explanation.split('\n').filter(Boolean).map((line, idx) => {
            const colonIdx = line.indexOf(':');
            if (colonIdx > 0 && colonIdx < 25) {
              const label = line.slice(0, colonIdx).trim();
              const value = line.slice(colonIdx + 1).trim();
              return (
                <p key={idx} className="leading-relaxed">
                  <span className="font-bold text-[#172554]">{label} :</span> {value}
                </p>
              );
            }
            return (
              <p key={idx} className="leading-relaxed text-slate-600">
                {line}
              </p>
            );
          })}
        </div>
      )}

      {/* Matching sentences */}
      {topAlignments.length > 0 && (
        <div>
          <div className="flex items-center gap-1.5 mb-2.5">
            <Eye className="w-3.5 h-3.5 text-slate-500" />
            <span className="text-xs font-bold text-slate-700 uppercase tracking-wider">Passages similaires identifiés</span>
          </div>
          <div className="space-y-2">
            {topAlignments.map((al, idx) => (
              <div key={idx} className="rounded-2xl bg-white border border-slate-200/70 p-3 text-xs grid grid-cols-1 md:grid-cols-2 gap-2.5 shadow-2xs">
                <div className="p-2.5 rounded-xl bg-slate-50 border border-slate-100">
                  <p className="text-[10px] font-bold text-slate-400 uppercase tracking-wider mb-1">Extrait A</p>
                  <p className="text-slate-800 italic">« {al.sentence_1} »</p>
                </div>
                <div className="p-2.5 rounded-xl bg-slate-50 border border-slate-100">
                  <p className="text-[10px] font-bold text-slate-400 uppercase tracking-wider mb-1">Extrait B</p>
                  <p className="text-slate-800 italic">« {al.sentence_2} »</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Altered expressions */}
      {alterations.length > 0 && (
        <div>
          <p className="text-xs font-bold text-slate-700 uppercase tracking-wider mb-2">Expressions reformulées</p>
          <div className="flex flex-wrap gap-2">
            {alterations.map((alt, idx) => (
              <div key={idx} className="rounded-full bg-white border border-slate-200 px-3 py-1 text-xs text-slate-700 flex items-center gap-2 shadow-2xs">
                <span className="text-rose-600 font-medium">« {alt.original} »</span>
                <span className="text-slate-400 font-bold">→</span>
                <span className="text-emerald-700 font-medium">« {alt.replacement} »</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
