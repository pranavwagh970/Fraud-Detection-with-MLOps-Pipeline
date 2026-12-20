import React, { useCallback, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Activity, BarChart3, ChevronRight, CircleDot, Github, LayoutDashboard, Menu,
  Radio, RefreshCw, Workflow, X,
} from 'lucide-react';
import '@fontsource-variable/manrope';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/500.css';
import { BrandMark } from './components.jsx';
import { DriftMonitor, Evaluation, LiveScoring, Overview, Pipeline } from './pages.jsx';
import { evaluation } from './data.js';
import './styles.css';

const navigation = [
  { group: 'WORKSPACE', items: [
    { id: 'overview', title: 'Overview', icon: LayoutDashboard },
    { id: 'score', title: 'Live scoring', icon: Radio },
  ] },
  { group: 'ANALYSIS', items: [
    { id: 'evaluation', title: 'Model evaluation', icon: BarChart3 },
    { id: 'drift', title: 'Drift monitor', icon: Activity },
  ] },
  { group: 'OPERATIONS', items: [
    { id: 'pipeline', title: 'Pipeline', icon: Workflow },
  ] },
];
const items = navigation.flatMap((group) => group.items);
const repository = 'https://github.com/pranavwagh970/Fraud-Detection-with-MLOps-Pipeline';

function currentPage() {
  const hash = window.location.hash.slice(1);
  return items.some((item) => item.id === hash) ? hash : 'overview';
}

function Sidebar({ page, navigate, open, close }) {
  return <>
    {open && <button className="sidebar-backdrop" aria-label="Close navigation" onClick={close} />}
    <aside className={`sidebar ${open ? 'open' : ''}`}>
      <div className="brand"><BrandMark /><div><strong>Triage Studio</strong><span>FRAUD INTELLIGENCE</span></div><button className="close-menu" onClick={close} aria-label="Close navigation"><X size={20} /></button></div>
      <div className="sidebar-divider" />
      <nav aria-label="Main navigation">{navigation.map(({ group, items: links }) => <div className="nav-group" key={group}>
        <div className="nav-label">{group}</div>
        {links.map(({ id, title, icon: Icon }) => <button key={id} type="button" className={`nav-item ${page === id ? 'active' : ''}`} aria-current={page === id ? 'page' : undefined} onClick={() => navigate(id)}>
          <Icon size={19} strokeWidth={1.8} /><span>{title}</span>{page === id && <span className="nav-indicator" />}
        </button>)}
      </div>)}</nav>
      <div className="sidebar-bottom">
        <div className="model-card"><div className="model-card-label"><CircleDot size={14} /> MODEL IN USE</div><strong>Fraud triage <span>v{evaluation.model_version}</span></strong><p>XGBoost · MLflow registry</p></div>
        <div className="sidebar-footer"><span className="footer-mark">TS</span><span>Portfolio workspace</span><span className="footer-version">v1.0</span></div>
      </div>
    </aside>
  </>;
}

function App() {
  const [page, setPage] = useState(currentPage);
  const [menuOpen, setMenuOpen] = useState(false);
  const [health, setHealth] = useState('checking');

  const checkHealth = useCallback(async () => {
    setHealth('checking');
    try {
      const response = await fetch('/api/health', { signal: AbortSignal.timeout(115_000) });
      const data = await response.json();
      setHealth(response.ok && data.status === 'ok' ? 'online' : 'offline');
    } catch {
      setHealth('offline');
    }
  }, []);

  useEffect(() => { checkHealth(); }, [checkHealth]);
  useEffect(() => {
    const onHash = () => { setPage(currentPage()); setMenuOpen(false); window.scrollTo(0, 0); };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  function navigate(id) {
    if (id === page) { setMenuOpen(false); return; }
    window.location.hash = id;
    setPage(id);
    setMenuOpen(false);
    window.scrollTo(0, 0);
  }

  const title = items.find((item) => item.id === page)?.title;
  const pages = {
    overview: <Overview navigate={navigate} />,
    score: <LiveScoring />,
    evaluation: <Evaluation />,
    drift: <DriftMonitor />,
    pipeline: <Pipeline />,
  };

  return <div className="app-shell">
    <Sidebar page={page} navigate={navigate} open={menuOpen} close={() => setMenuOpen(false)} />
    <div className="main-shell">
      <header className="topbar">
        <button className="menu-button" aria-label="Open navigation" onClick={() => setMenuOpen(true)}><Menu size={21} /></button>
        <div className="breadcrumb"><span>Workspace</span><ChevronRight size={15} /><strong>{title}</strong></div>
        <div className="top-actions">
          <button className={`api-status ${health}`} onClick={checkHealth} title="Check API connection" disabled={health === 'checking'}>
            {health === 'checking' ? <RefreshCw size={13} className="spin" /> : <i />}
            {health === 'online' ? 'API connected' : health === 'checking' ? 'Connecting' : 'API offline'}
          </button>
          <a className="repo-link" href={repository} target="_blank" rel="noreferrer"><Github size={17} /><span>Repository</span></a>
        </div>
      </header>
      <main className="content" id="main-content">{pages[page]}</main>
      <footer className="main-footer"><span>Triage Studio</span><span>Fraud detection · Portfolio workspace</span></footer>
    </div>
  </div>;
}

createRoot(document.getElementById('root')).render(<App />);
