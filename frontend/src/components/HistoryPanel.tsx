import React, { useState, useEffect } from 'react';
import { History, ArrowLeftRight, CheckCircle, AlertTriangle, XCircle, RefreshCw } from 'lucide-react';
import { getHistory } from '../services/api';
import { ComparisonHistoryItem } from '../types';

function decisionBadge(decision: string) {
  if (decision === 'Likely independent') {
    return (
      <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-emerald-100 text-emerald-800 border border-emerald-200 text-xs font-semibold">
        <CheckCircle className="w-3 h-3 text-emerald-600" /> Original
      </span>
    );
  }
  if (decision === 'Potential semantic reuse') {
    return (
      <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-rose-100 text-rose-800 border border-rose-200 text-xs font-semibold">
        <XCircle className="w-3 h-3 text-rose-600" /> Suspect
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-amber-100 text-amber-800 border border-amber-200 text-xs font-semibold">
      <AlertTriangle className="w-3 h-3 text-amber-600" /> À vérifier
    </span>
  );
}

function formatDate(ts: string) {
  try {
    return new Date(ts).toLocaleString('fr-FR', { dateStyle: 'short', timeStyle: 'short' });
  } catch {
    return ts;
  }
}

export function HistoryPanel() {
  const [items, setItems] = useState<ComparisonHistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getHistory(20);
      setItems(data);
    } catch {
      setError('Impossible de charger l\'historique.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { load(); }, []);

  return (
    <div className="max-w-3xl mx-auto px-4 py-10">
      <div className="mb-8 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-2xl bg-slate-100 flex items-center justify-center text-[#172554]">
            <History className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-2xl font-bold text-[#172554]">Historique</h1>
            <p className="text-slate-500 text-xs">Vos 20 dernières vérifications de similarité</p>
          </div>
        </div>
        <button
          onClick={load}
          disabled={loading}
          className="flex items-center gap-2 px-4 py-2 rounded-full bg-white hover:bg-slate-50 text-slate-700 border border-slate-200 text-xs font-semibold shadow-2xs transition-colors disabled:opacity-40 cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 text-slate-500 ${loading ? 'animate-spin' : ''}`} /> Actualiser
        </button>
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-200 bg-rose-50/80 p-4 text-sm text-rose-700">{error}</div>
      )}

      {loading && (
        <div className="text-center py-16 text-slate-400">
          <RefreshCw className="w-6 h-6 animate-spin mx-auto mb-2 text-slate-400" />
          <p className="text-xs">Chargement…</p>
        </div>
      )}

      {!loading && !error && items.length === 0 && (
        <div className="text-center py-20 text-slate-400">
          <History className="w-10 h-10 mx-auto mb-2 text-slate-300" />
          <p className="font-semibold text-slate-700 text-sm">Aucune analyse enregistrée</p>
          <p className="text-xs mt-1 text-slate-400">Vos futures comparaisons apparaîtront ici.</p>
        </div>
      )}

      {!loading && items.length > 0 && (
        <div className="space-y-3">
          {items.map((item) => (
            <div key={item.id} className="rounded-3xl border border-slate-200/80 bg-white p-4 flex items-start gap-4 shadow-2xs hover:shadow-xs transition-shadow">
              <div className="w-9 h-9 rounded-2xl bg-slate-100 flex items-center justify-center flex-shrink-0 mt-0.5 text-[#172554]">
                <ArrowLeftRight className="w-4 h-4" />
              </div>
              <div className="flex-1 min-w-0">
                <div className="flex items-center justify-between gap-2 mb-1">
                  {decisionBadge(item.decision)}
                  <span className="text-[11px] text-slate-400 font-medium">{formatDate(item.created_at)}</span>
                </div>
                <p className="text-xs text-slate-700 truncate">
                  <span className="font-bold text-[#172554]">A :</span> {item.text_1_preview}
                </p>
                <p className="text-xs text-slate-700 truncate">
                  <span className="font-bold text-[#172554]">B :</span> {item.text_2_preview}
                </p>
              </div>
              <div className="flex-shrink-0 text-right">
                <p className="text-base font-bold text-slate-800">{Math.round(item.similarity_score * 100)}%</p>
                <p className="text-[10px] text-slate-400 uppercase tracking-wider font-semibold">similarité</p>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
