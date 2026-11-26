import React, { useState, useEffect } from 'react';
import { Navbar } from './components/Navbar';
import { Footer } from './components/Footer';
import { HomePage } from './components/HomePage';
import { ComparePage } from './components/ComparePage';
import { DocumentPage } from './components/DocumentPage';
import { AIDetectionPage } from './components/AIDetectionPage';
import { checkHealth } from './services/api';

type View = 'home' | 'compare' | 'document' | 'ai-detection';

export function App() {
  const [view, setView] = useState<View>('home');
  const [backendOnline, setBackendOnline] = useState(false);

  useEffect(() => {
    checkHealth()
      .then(() => setBackendOnline(true))
      .catch(() => setBackendOnline(false));
    const interval = setInterval(() => {
      checkHealth()
        .then(() => setBackendOnline(true))
        .catch(() => setBackendOnline(false));
    }, 30000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-[#fafbfc] text-slate-800 font-sans antialiased">
      <Navbar view={view} setView={setView} backendOnline={backendOnline} />

      <main className="flex-1">
        {view === 'home' && <HomePage onNavigate={setView} />}
        {view === 'compare' && <ComparePage />}
        {view === 'document' && <DocumentPage />}
        {view === 'ai-detection' && <AIDetectionPage />}
      </main>

      <Footer />
    </div>
  );
}

export default App;
