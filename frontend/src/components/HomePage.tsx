import React from 'react';
import { FileText, ArrowLeftRight, Bot, Shield, ChevronRight, Award, Lock, Sparkles } from 'lucide-react';

interface HomePageProps {
  onNavigate: (view: 'compare' | 'document' | 'ai-detection') => void;
}

export function HomePage({ onNavigate }: HomePageProps) {
  return (
    <div className="min-h-[calc(100vh-64px)] flex flex-col">
      {/* Hero */}
      <section className="flex-1 flex flex-col items-center justify-center px-4 py-16 text-center max-w-5xl mx-auto">
        <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-amber-50 border border-amber-200/60 text-amber-900 text-xs font-semibold mb-6 shadow-2xs">
          <Award className="w-3.5 h-3.5 text-amber-600" />
          <span>Plateforme Académique d'Intégrité & Détection IA</span>
        </div>

        <h1 className="text-4xl md:text-5xl lg:text-6xl font-extrabold text-[#172554] mb-5 leading-tight tracking-tight max-w-3xl">
          Vérifiez vos textes avec
          <span className="text-amber-600"> rigueur & clarté</span>
        </h1>

        <p className="text-base md:text-lg text-slate-600 max-w-2xl mb-12 leading-relaxed">
          Détection de similarité sémantique, de plagiat et de textes générés par IA.
          Des indicateurs statistiques transparents conçus pour les étudiants et enseignants.
        </p>

        {/* CTA Cards */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5 w-full max-w-4xl mb-16">
          {/* Card 1: Compare */}
          <button
            onClick={() => onNavigate('compare')}
            className="rounded-3xl border border-slate-200/80 bg-white p-6 text-left group flex flex-col gap-4 shadow-sm hover:shadow-md hover:border-amber-400/50 transition-all cursor-pointer"
          >
            <div className="w-12 h-12 rounded-2xl bg-slate-100 flex items-center justify-center text-[#172554] group-hover:bg-[#172554] group-hover:text-amber-400 transition-colors">
              <ArrowLeftRight className="w-5 h-5" />
            </div>
            <div>
              <p className="text-base font-bold text-[#172554]">Comparer deux textes</p>
              <p className="text-xs text-slate-500 mt-1">Collez deux extraits pour détecter immédiatement les reformulations.</p>
            </div>
            <div className="flex items-center text-xs font-bold text-[#172554] group-hover:text-amber-600 transition-colors mt-auto pt-2">
              Commencer <ChevronRight className="w-3.5 h-3.5 ml-1 group-hover:translate-x-1 transition-transform" />
            </div>
          </button>

          {/* Card 2: Document */}
          <button
            onClick={() => onNavigate('document')}
            className="rounded-3xl border border-slate-200/80 bg-white p-6 text-left group flex flex-col gap-4 shadow-sm hover:shadow-md hover:border-amber-400/50 transition-all cursor-pointer"
          >
            <div className="w-12 h-12 rounded-2xl bg-slate-100 flex items-center justify-center text-[#172554] group-hover:bg-[#172554] group-hover:text-amber-400 transition-colors">
              <FileText className="w-5 h-5" />
            </div>
            <div>
              <p className="text-base font-bold text-[#172554]">Analyser un document</p>
              <p className="text-xs text-slate-500 mt-1">Déposez un fichier PDF, Word ou TXT pour un scan complet passage par passage.</p>
            </div>
            <div className="flex items-center text-xs font-bold text-[#172554] group-hover:text-amber-600 transition-colors mt-auto pt-2">
              Commencer <ChevronRight className="w-3.5 h-3.5 ml-1 group-hover:translate-x-1 transition-transform" />
            </div>
          </button>

          {/* Card 3: AI Detection */}
          <button
            onClick={() => onNavigate('ai-detection')}
            className="rounded-3xl border border-slate-200/80 bg-white p-6 text-left group flex flex-col gap-4 shadow-sm hover:shadow-md hover:border-amber-400/50 transition-all cursor-pointer"
          >
            <div className="w-12 h-12 rounded-2xl bg-slate-100 flex items-center justify-center text-[#172554] group-hover:bg-[#172554] group-hover:text-amber-400 transition-colors">
              <Bot className="w-5 h-5" />
            </div>
            <div>
              <p className="text-base font-bold text-[#172554]">Détecter un texte IA</p>
              <p className="text-xs text-slate-500 mt-1">Évaluez la régularité stylométrique, la burstiness et l'empreinte d'un LLM.</p>
            </div>
            <div className="flex items-center text-xs font-bold text-[#172554] group-hover:text-amber-600 transition-colors mt-auto pt-2">
              Commencer <ChevronRight className="w-3.5 h-3.5 ml-1 group-hover:translate-x-1 transition-transform" />
            </div>
          </button>
        </div>

        {/* How it works */}
        <div className="w-full max-w-3xl">
          <p className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-6">Comment ça marche ?</p>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {[
              { step: '1', title: 'Soumission', desc: 'Collez deux extraits ou déposez votre document.' },
              { step: '2', title: 'Analyse IA', desc: 'Comparaison sémantique S-BERT et métriques stylométriques.' },
              { step: '3', title: 'Verdict', desc: 'Rapport détaillé avec passages similaires surlignés.' },
            ].map((item) => (
              <div key={item.step} className="flex flex-col items-center text-center gap-2.5 p-5 rounded-2xl bg-white border border-slate-200/60 shadow-2xs">
                <div className="w-7 h-7 rounded-full bg-slate-100 text-[#172554] flex items-center justify-center font-bold text-xs border border-slate-200">
                  {item.step}
                </div>
                <p className="font-bold text-xs text-[#172554]">{item.title}</p>
                <p className="text-xs text-slate-500 leading-relaxed">{item.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Trust strip */}
      <div className="border-t border-slate-200/70 bg-white py-5 px-4">
        <div className="max-w-4xl mx-auto flex flex-wrap justify-center gap-6 text-xs text-slate-500">
          <span className="flex items-center gap-1.5"><Lock className="w-3.5 h-3.5 text-slate-400" /> Données non conservées</span>
          <span className="flex items-center gap-1.5"><Sparkles className="w-3.5 h-3.5 text-amber-500" /> Inférence rapide (S-BERT)</span>
          <span className="flex items-center gap-1.5"><Shield className="w-3.5 h-3.5 text-slate-400" /> Formats PDF · DOCX · TXT</span>
          <span className="flex items-center gap-1.5"><Award className="w-3.5 h-3.5 text-amber-500" /> Modèles bilingues FR & EN</span>
        </div>
      </div>
    </div>
  );
}
