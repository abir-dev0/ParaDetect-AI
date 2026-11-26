import React, { useState, useRef } from 'react';
import { FileText, Upload, Loader2, RotateCcw, CheckCircle, XCircle, AlertTriangle, Globe, ExternalLink, Sparkles } from 'lucide-react';
import { analyzeDocument } from '../services/api';
import { DocumentAnalysisResponse, PassageMatch } from '../types';

function PassageCard({ match }: { match: PassageMatch }) {
  const isSuspicious = match.decision !== 'Likely independent';
  return (
    <div className={`rounded-2xl border p-4 shadow-2xs ${
      isSuspicious
        ? 'border-rose-200 bg-rose-50/60'
        : 'border-emerald-200 bg-emerald-50/60'
    }`}>
      <div className="flex items-start justify-between gap-3 mb-2">
        <div className="flex items-center gap-2">
          {isSuspicious
            ? <XCircle className="w-4 h-4 text-rose-500 flex-shrink-0" />
            : <CheckCircle className="w-4 h-4 text-emerald-500 flex-shrink-0" />}
          <span className={`text-xs font-bold uppercase tracking-wider ${
            isSuspicious ? 'text-rose-700' : 'text-emerald-700'
          }`}>
            {isSuspicious ? 'Passage suspect' : 'Passage original'}
          </span>
        </div>
        <span className={`text-sm font-bold ${isSuspicious ? 'text-rose-700' : 'text-emerald-700'}`}>
          {Math.round(match.similarity_score * 100)}%
        </span>
      </div>
      <p className="text-xs text-slate-700 italic mb-2">« {match.passage_text.slice(0, 200)}{match.passage_text.length > 200 ? '…' : ''} »</p>
      {isSuspicious && match.matched_source_passage && (
        <div className="text-xs text-slate-600 border-t border-rose-100 pt-2 mt-2 space-y-1">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-slate-700">
              Source : {match.source_document_name}
            </span>
            {match.source_url && (
              <a
                href={match.source_url}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-[#172554] hover:underline font-semibold"
              >
                Consulter <ExternalLink className="w-3 h-3" />
              </a>
            )}
          </div>
          <p className="italic text-slate-500">« {match.matched_source_passage.slice(0, 160)}… »</p>
        </div>
      )}
    </div>
  );
}

export function DocumentPage() {
  const [file, setFile] = useState<File | null>(null);
  const [includeWeb, setIncludeWeb] = useState(true);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<DocumentAnalysisResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const handleFile = (f: File) => {
    const ext = f.name.split('.').pop()?.toLowerCase();
    if (!['pdf', 'docx', 'txt'].includes(ext ?? '')) {
      setError('Format non supporté. Veuillez utiliser un fichier PDF, DOCX ou TXT.');
      return;
    }
    setFile(f);
    setResult(null);
    setError(null);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files[0];
    if (f) handleFile(f);
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const data = await analyzeDocument(file, includeWeb);
      setResult(data);
      setTimeout(() => {
        document.getElementById('doc-result-anchor')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 100);
    } catch (err: any) {
      setError(err?.response?.data?.detail ?? 'Erreur lors de l\'analyse du document.');
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setFile(null);
    setResult(null);
    setError(null);
  };

  const suspiciousPct = result ? Math.round((result.suspicious_passages_count / Math.max(result.total_passages, 1)) * 100) : 0;
  const globalVerdict = result
    ? (result.suspicious_passages_count === 0 ? 'clean' : result.suspicious_passages_count / result.total_passages < 0.3 ? 'warn' : 'flag')
    : null;

  return (
    <div className="max-w-4xl mx-auto px-4 py-10">
      <div className="mb-8">
        <div className="flex items-center gap-3 mb-2">
          <div className="w-10 h-10 rounded-2xl bg-slate-100 flex items-center justify-center text-[#172554]">
            <FileText className="w-5 h-5" />
          </div>
          <h1 className="text-2xl font-bold text-[#172554]">Analyser un document</h1>
        </div>
        <p className="text-slate-500 text-sm">Déposez un fichier PDF, Word ou TXT pour un scan segmenté passage par passage.</p>
      </div>

      {/* Drop zone */}
      {!file && !result && (
        <div
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => fileRef.current?.click()}
          className={`rounded-3xl border-2 border-dashed cursor-pointer flex flex-col items-center justify-center gap-3 py-16 px-8 transition-all ${
            dragging
              ? 'border-amber-400 bg-amber-50/30'
              : 'border-slate-300 bg-white hover:border-slate-400 hover:bg-slate-50/50'
          }`}
        >
          <div className="w-12 h-12 rounded-2xl bg-slate-100 flex items-center justify-center text-[#172554]">
            <Upload className="w-6 h-6" />
          </div>
          <div className="text-center">
            <p className="font-bold text-slate-800 text-sm">Déposez votre document ici</p>
            <p className="text-slate-500 text-xs mt-0.5">ou cliquez pour sélectionner un fichier</p>
            <p className="text-slate-400 text-[11px] mt-2">PDF · DOCX · TXT — Jusqu'à 10 Mo</p>
          </div>
          <input
            ref={fileRef}
            type="file"
            accept=".pdf,.docx,.txt"
            className="hidden"
            onChange={(e) => { const f = e.target.files?.[0]; if (f) handleFile(f); }}
          />
        </div>
      )}

      {/* File selected */}
      {file && !result && (
        <div className="space-y-4">
          <div className="rounded-3xl border border-slate-200/80 bg-white p-5 flex items-center justify-between gap-4 shadow-2xs">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-2xl bg-slate-100 flex items-center justify-center text-[#172554]">
                <FileText className="w-5 h-5" />
              </div>
              <div>
                <p className="font-bold text-slate-800 text-sm">{file.name}</p>
                <p className="text-xs text-slate-400">{(file.size / 1024).toFixed(1)} Ko</p>
              </div>
            </div>
            <div className="flex gap-2">
              <button
                onClick={handleReset}
                className="px-4 py-2 rounded-full text-xs bg-slate-100 hover:bg-slate-200 text-slate-600 font-medium transition-colors cursor-pointer"
              >
                Changer
              </button>
              <button
                onClick={handleAnalyze}
                disabled={loading}
                className="flex items-center gap-2 px-6 py-2 rounded-full bg-[#172554] hover:bg-[#1e3a8a] text-white text-xs font-semibold shadow-xs transition-all disabled:opacity-40 cursor-pointer"
              >
                {loading ? <><Loader2 className="w-3.5 h-3.5 animate-spin" /> Analyse…</> : <><Sparkles className="w-3.5 h-3.5 text-amber-400" /> Analyser</>}
              </button>
            </div>
          </div>

          <label className="flex items-center gap-3 px-4 py-3 rounded-2xl bg-white border border-slate-200/80 text-xs text-slate-600 font-medium cursor-pointer select-none shadow-2xs">
            <input
              type="checkbox"
              checked={includeWeb}
              onChange={(e) => setIncludeWeb(e.target.checked)}
              className="rounded border-slate-300 text-[#172554] focus:ring-[#172554] w-4 h-4"
            />
            <Globe className="w-4 h-4 text-slate-500 flex-shrink-0" />
            <span>Rechercher aussi des sources scientifiques en ligne (OpenAlex & Wikipédia)</span>
          </label>
        </div>
      )}

      {error && (
        <div className="mt-6 rounded-2xl border border-rose-200 bg-rose-50/80 p-4 text-sm text-rose-700">{error}</div>
      )}

      {/* Results */}
      {result && (
        <div id="doc-result-anchor" className="space-y-6 mt-4">
          {/* Global summary */}
          <div className={`rounded-3xl border p-6 shadow-2xs ${
            globalVerdict === 'clean' ? 'border-emerald-200 bg-emerald-50/50' :
            globalVerdict === 'warn' ? 'border-amber-200 bg-amber-50/50' :
            'border-rose-200 bg-rose-50/50'
          }`}>
            <div className="flex items-start gap-4 mb-5">
              {globalVerdict === 'clean'
                ? <CheckCircle className="w-7 h-7 text-emerald-600 flex-shrink-0" />
                : globalVerdict === 'warn'
                ? <AlertTriangle className="w-7 h-7 text-amber-500 flex-shrink-0" />
                : <XCircle className="w-7 h-7 text-rose-600 flex-shrink-0" />}
              <div>
                <p className={`text-base font-bold ${
                  globalVerdict === 'clean' ? 'text-emerald-900' : globalVerdict === 'warn' ? 'text-amber-900' : 'text-rose-900'
                }`}>
                  {globalVerdict === 'clean' ? 'Document authentique — aucun passage suspect' :
                   globalVerdict === 'warn' ? 'Quelques passages similaires détectés' :
                   'Forte concentration de réutilisations textuelles'}
                </p>
                <p className="text-slate-600 text-xs mt-0.5">{result.filename}</p>
                {result.web_discovery_enabled && (
                  <p className="inline-flex items-center gap-1.5 text-xs text-slate-600 mt-2 bg-white px-3 py-1 rounded-full border border-slate-200">
                    <Globe className="w-3.5 h-3.5 text-slate-500" />
                    {result.web_sources_found ?? 0} source(s) en ligne consultée(s)
                  </p>
                )}
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3 text-center">
              <div className="rounded-2xl bg-white border border-slate-200/70 p-3 shadow-2xs">
                <p className="text-xl font-bold text-slate-800">{result.total_passages}</p>
                <p className="text-[11px] text-slate-500 mt-0.5">Passages analysés</p>
              </div>
              <div className="rounded-2xl bg-white border border-slate-200/70 p-3 shadow-2xs">
                <p className={`text-xl font-bold ${result.suspicious_passages_count > 0 ? 'text-rose-600' : 'text-emerald-600'}`}>
                  {result.suspicious_passages_count}
                </p>
                <p className="text-[11px] text-slate-500 mt-0.5">Suspects</p>
              </div>
              <div className="rounded-2xl bg-white border border-slate-200/70 p-3 shadow-2xs">
                <p className={`text-xl font-bold ${suspiciousPct > 30 ? 'text-rose-600' : suspiciousPct > 0 ? 'text-amber-600' : 'text-emerald-600'}`}>
                  {suspiciousPct}%
                </p>
                <p className="text-[11px] text-slate-500 mt-0.5">Taux similarité</p>
              </div>
            </div>
          </div>

          {/* Passage list */}
          <div>
            <div className="flex items-center justify-between mb-3">
              <p className="text-xs font-bold text-slate-500 uppercase tracking-wider">Détail par passage</p>
              <button onClick={handleReset} className="flex items-center gap-1.5 text-xs text-slate-500 hover:text-slate-800 transition-colors cursor-pointer">
                <RotateCcw className="w-3.5 h-3.5" /> Nouveau document
              </button>
            </div>
            <div className="space-y-3">
              {result.matches.map((m, idx) => <PassageCard key={idx} match={m} />)}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
