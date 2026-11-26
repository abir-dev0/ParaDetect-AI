import React from 'react';
import { ArrowLeftRight, FileText, Home, Bot } from 'lucide-react';

type View = 'home' | 'compare' | 'document' | 'ai-detection';

interface NavbarProps {
  view: View;
  setView: (v: View) => void;
  backendOnline: boolean;
}

const NAV_ITEMS: { id: View; label: string; icon: React.ReactNode }[] = [
  { id: 'home', label: 'Accueil', icon: <Home className="w-4 h-4" /> },
  { id: 'compare', label: 'Comparer des textes', icon: <ArrowLeftRight className="w-4 h-4" /> },
  { id: 'document', label: 'Analyser un document', icon: <FileText className="w-4 h-4" /> },
  { id: 'ai-detection', label: 'Détection IA', icon: <Bot className="w-4 h-4" /> },
];

export function Navbar({ view, setView, backendOnline }: NavbarProps) {
  return (
    <header className="sticky top-0 z-50 bg-white/90 backdrop-blur-md border-b border-slate-200/60">
      <div className="max-w-6xl mx-auto px-4 h-16 flex items-center justify-between gap-6">
        {/* Logo */}
        <button
          onClick={() => setView('home')}
          className="font-extrabold text-lg tracking-tight text-[#172554] hover:opacity-85 transition-opacity flex items-center gap-0.5 cursor-pointer flex-shrink-0"
        >
          <span>PARADETECT AI</span>
          <span className="text-[#EAB308] font-black text-xl leading-none">+</span>
        </button>

        {/* Modern clean links */}
        <nav className="hidden md:flex items-center gap-1">
          {NAV_ITEMS.map((item) => {
            const isActive = view === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setView(item.id)}
                className={`relative flex items-center gap-2 px-3.5 py-2 rounded-xl text-sm font-medium transition-all cursor-pointer ${
                  isActive
                    ? 'text-[#172554] font-semibold bg-slate-100/90 shadow-2xs'
                    : 'text-slate-500 hover:text-slate-900 hover:bg-slate-50'
                }`}
              >
                <span className={`${isActive ? 'text-[#172554]' : 'text-slate-400 group-hover:text-slate-600'}`}>
                  {item.icon}
                </span>
                <span>{item.label}</span>
                {isActive && (
                  <span className="w-1.5 h-1.5 rounded-full bg-[#EAB308]" />
                )}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Mobile nav */}
      <div className="md:hidden flex border-t border-slate-200/60 bg-white/95 px-2 py-1.5 gap-1 overflow-x-auto">
        {NAV_ITEMS.map((item) => {
          const isActive = view === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setView(item.id)}
              className={`flex-1 flex flex-col items-center gap-1 py-1.5 px-2 rounded-xl text-xs font-medium transition-colors ${
                isActive
                  ? 'bg-slate-100 text-[#172554] font-semibold'
                  : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              {item.icon}
              <span className="text-[10px]">{item.label}</span>
            </button>
          );
        })}
      </div>
    </header>
  );
}
