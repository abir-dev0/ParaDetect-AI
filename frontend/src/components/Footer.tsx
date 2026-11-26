import React from 'react';
import { Shield } from 'lucide-react';

export function Footer() {
  return (
    <footer className="border-t border-slate-200 bg-white py-6 px-4 mt-auto">
      <div className="max-w-6xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-slate-500">
        <div className="flex items-center gap-1 font-bold text-[#172554]">
          PARADETECT AI<span className="text-[#EAB308] font-black">+</span>
        </div>
        <div className="flex items-center gap-2">
          <Shield className="w-3.5 h-3.5 text-slate-400" />
          Vos documents ne sont jamais partagés ni stockés de façon permanente.
        </div>
        <p className="text-slate-400">© 2026 ParaDetect AI+</p>
      </div>
    </footer>
  );
}
