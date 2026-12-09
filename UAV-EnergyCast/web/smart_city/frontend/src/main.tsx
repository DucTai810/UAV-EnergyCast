import {StrictMode, useEffect, useMemo, useState} from 'react';
import {createRoot} from 'react-dom/client';
import './style.css';
import {get, mmss, post, useLive} from './api';
import type {Frame} from './api';
import {Icon, Pill} from './ui';
import {FleetPage} from './pages/fleet';
import {ForecastPage} from './pages/forecast';
import {EnergyPage} from './pages/energy';
import {MissionPage} from './pages/mission';
import {ChargingPage} from './pages/charging';
import {AnalyticsPage} from './pages/analytics';
import {PerformancePage} from './pages/performance';
import {MethodologyPage} from './pages/methodology';

export type PageProps = {frame: Frame; selected: string | null; setSelected: (u: string) => void; present: boolean; params: URLSearchParams;
  stats: ReturnType<typeof useLive>['stats']; scen: any; setFrame: (f: Frame) => void};

const PAGES = [
  {id: 'fleet', label: 'Fleet Command Center', icon: 'fleet', C: FleetPage},
  {id: 'forecast', label: 'AI Forecasting Lab', icon: 'forecast', C: ForecastPage},
  {id: 'energy', label: 'Energy & Range Intelligence', icon: 'energy', C: EnergyPage},
  {id: 'mission', label: 'Mission Intelligence', icon: 'mission', C: MissionPage},
  {id: 'charging', label: 'Charging & Return-to-Home', icon: 'charge', C: ChargingPage},
  {id: 'analytics', label: 'Research Analytics', icon: 'analytics', C: AnalyticsPage},
  {id: 'performance', label: 'System Performance', icon: 'perf', C: PerformancePage},
  {id: 'methodology', label: 'Methodology & Provenance', icon: 'method', C: MethodologyPage},
];

function parseHash() {
  const h = location.hash.replace(/^#\/?/, '');
  const [page, q] = h.split('?');
  return {page: PAGES.some(p => p.id === page) ? page : 'fleet', params: new URLSearchParams(q ?? '')};
}

function App() {
  const [route, setRoute] = useState(parseHash());
  useEffect(() => {const f = () => setRoute(parseHash()); window.addEventListener('hashchange', f); return () => window.removeEventListener('hashchange', f);}, []);
  const p0 = route.params;
  const [present, setPresent] = useState(p0.get('present') === '1');
  const [theme, setTheme] = useState<'dark' | 'light'>(p0.get('theme') === 'light' ? 'light' : 'dark');
  const [nav, setNav] = useState(p0.get('nav') !== '0');
  const [playing, setPlaying] = useState(p0.get('play') !== '0');
  const [rate, setRate] = useState(Number(p0.get('rate') ?? 1));
  const [scen, setScen] = useState<any>(null);
  const [session, setSession] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(p0.get('uid'));
  const [cfg, setCfg] = useState<any>(null);
  const [showScen, setShowScen] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const {frame, setFrame, stats} = useLive(session, playing, rate);
  const [now, setNow] = useState(Date.now());
  useEffect(() => {const t = window.setInterval(() => setNow(Date.now()), 500); return () => window.clearInterval(t);}, []);
  useEffect(() => {document.documentElement.dataset.theme = theme;}, [theme]);
  useEffect(() => {document.documentElement.classList.toggle('present', present);}, [present]);
  // optional UI text scale (?fs=12..28 px), e.g. for readable figures at print size; layout and data are unchanged
  useEffect(() => {const fs = Number(p0.get('fs')); if (fs >= 12 && fs <= 28) document.documentElement.style.setProperty('--fs', `${fs}px`);}, []);

  const start = async (c: any) => {
    try {
      const f = await post<Frame>('/api/sc/session', c);
      setFrame(f); setSession(f.session); setErr(null);
    } catch (e) {setErr(String(e));}
  };
  useEffect(() => {
    get('/api/sc/scenarios').then(s => {
      setScen(s);
      const d = s.default;
      const c = {stratum: p0.get('stratum') ?? d.stratum, fleet_size: Number(p0.get('n') ?? d.fleet_size), seed: Number(p0.get('seed') ?? d.seed),
        beta: Number(p0.get('beta') ?? d.beta), t: Number(p0.get('t') ?? 0), ...(p0.get('policy') ? {policy: p0.get('policy')} : {})};
      setCfg(c); start(c);
    }).catch(e => setErr(String(e)));
  }, []);
  useEffect(() => {
    if (!frame || (selected && frame.uavs.some(u => u.uid === selected))) return;
    const u = frame.uavs.find(x => ['EN_ROUTE', 'EXECUTING_MISSION', 'AVAILABLE', 'RETURNING'].includes(x.state)) ?? frame.uavs[0];
    if (u) setSelected(u.uid);
  }, [frame?.session, frame?.t]);

  const page = PAGES.find(p => p.id === route.page)!;
  const age = frame?.server_time_ms ? (now - frame.server_time_ms) / 1000 : null;
  const delayed = playing && age !== null && age > 2.5;
  const go = (id: string) => {location.hash = `#/${id}`;};
  const step = async () => {if (session) setFrame(await post<Frame>(`/api/sc/session/${session}/step`, {n: 1}));};

  return (
    <div className={'shell' + (nav ? '' : ' nav-collapsed')}>
      <a className="skip" href="#main">Skip to content</a>
      <aside className="sidebar" aria-label="Main navigation">
        <div className="brand"><svg width="30" height="30" viewBox="0 0 48 48" aria-hidden><rect width="48" height="48" rx="11" fill="var(--surface-2)"/><path d="M14 14l20 20M14 34l20-20" stroke="var(--series-1)" strokeWidth="4" strokeLinecap="round"/><circle cx="24" cy="24" r="6" fill="var(--text-primary)"/></svg>
          {nav && <div><b>UAV-EnergyCast</b><span>Smart City UAV Intelligence Platform</span></div>}</div>
        <nav>{PAGES.map((p, i) => <a key={p.id} href={`#/${p.id}`} className={p.id === route.page ? 'active' : ''} aria-current={p.id === route.page ? 'page' : undefined} title={p.label}>
          <Icon name={p.icon}/>{nav && <span>{p.label}</span>}{nav && <kbd>{i + 1}</kbd>}</a>)}</nav>
        <button className="collapse" onClick={() => setNav(!nav)} aria-label={nav ? 'Collapse navigation' : 'Expand navigation'}><Icon name={nav ? 'collapse' : 'expand'}/></button>
      </aside>
      <div className="main-col">
        <header className="topbar">
          <h1>{page.label}</h1>
          {frame && <div className="scenario-chip" onClick={() => setShowScen(!showScen)} role="button" tabIndex={0} onKeyDown={e => e.key === 'Enter' && setShowScen(!showScen)}>
            <span>{frame.spec.stratum.replace(/_/g, ' ')}</span><span>{frame.spec.fleet_size} UAVs</span><span>seed {frame.spec.seed}</span><span>β {frame.spec.beta}</span>
            <span className="policy">{frame.policy.label}</span></div>}
          <div className="clock" aria-live="off"><span>Simulated time</span><b>{frame ? mmss(frame.t) : '—'}</b></div>
          <div className="transport">
            <button onClick={() => setPlaying(!playing)} aria-label={playing ? 'Pause' : 'Play'} className="icon-btn"><Icon name={playing ? 'pause' : 'play'}/></button>
            <button onClick={step} aria-label="Step one second" className="icon-btn" disabled={playing}><Icon name="step"/></button>
            <select value={rate} onChange={e => setRate(Number(e.target.value))} aria-label="Simulated seconds per update">
              {[1, 2, 5, 10].map(r => <option key={r} value={r}>{r}× </option>)}</select>
          </div>
          <div className={'freshness' + (delayed ? ' delayed' : '')} title="Browser-side age of the latest server update">
            {stats.connected ? (delayed ? <Pill tone="warning">Delayed · {age?.toFixed(1)} s</Pill> : <Pill tone="good">{playing ? 'Live' : 'Paused'} · {age === null ? '—' : age.toFixed(1) + ' s'}</Pill>) : <Pill tone="muted">Connecting</Pill>}
          </div>
          <button className="icon-btn" onClick={() => setPresent(!present)} aria-pressed={present} title="Research presentation mode"><Icon name="present"/></button>
          <button className="icon-btn" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} title="Theme" aria-label="Toggle theme"><Icon name={theme === 'dark' ? 'sun' : 'moon'}/></button>
        </header>
        {showScen && scen && cfg && <div className="scen-pop" role="dialog" aria-label="Scenario">
          <label>Stratum<select value={cfg.stratum} onChange={e => setCfg({...cfg, stratum: e.target.value})}>{Object.keys(scen.strata).map((s: string) => <option key={s}>{s}</option>)}</select></label>
          <label>Fleet size<select value={cfg.fleet_size} onChange={e => setCfg({...cfg, fleet_size: Number(e.target.value)})}>{[1, ...scen.fleet_sizes].map((n: number) => <option key={n}>{n}</option>)}</select></label>
          <label>Seed<select value={cfg.seed} onChange={e => setCfg({...cfg, seed: Number(e.target.value)})}>{scen.seeds.map((n: number) => <option key={n}>{n}</option>)}</select></label>
          <label>Allowance level β<select value={cfg.beta} onChange={e => setCfg({...cfg, beta: Number(e.target.value)})}>{scen.beta.map((n: number) => <option key={n}>{n}</option>)}</select></label>
          <label>Decision policy<select value={cfg.policy ?? scen.default.policy} onChange={e => setCfg({...cfg, policy: e.target.value})}>
            {Object.entries(scen.policies).map(([k, v]: any) => <option key={k} value={k}>{v.label}{v.status === 'APPLICATION_DEFAULT' ? ' (default)' : v.status.startsWith('EVALUATED') ? ` (${v.status.replace('EVALUATED_', '').toLowerCase()})` : v.status === 'CONTROL' ? '' : ' (research comparison)'}</option>)}</select></label>
          <button className="primary" onClick={() => {start({...cfg, t: 0}); setShowScen(false);}}>Start episode</button>
          <p className="explain">Episodes follow the frozen mission protocol (held-out test recordings, staggered launches, Poisson requests). The default policy is the one selected by the frozen mission-benchmark rule.</p>
        </div>}
        {err && <div className="error" role="alert">{err}</div>}
        <main id="main" key={route.page} className="page">
          {frame ? <page.C frame={frame} selected={selected} setSelected={setSelected} present={present} params={route.params} stats={stats} scen={scen} setFrame={setFrame}/> :
            <div className="loading">Starting the simulation session…</div>}
        </main>
      </div>
      <KeyNav go={go}/>
    </div>
  );
}

function KeyNav({go}: {go: (id: string) => void}) {
  useEffect(() => {
    const f = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input,select,textarea')) return;
      const n = Number(e.key);
      if (n >= 1 && n <= PAGES.length) go(PAGES[n - 1].id);
    };
    window.addEventListener('keydown', f);
    return () => window.removeEventListener('keydown', f);
  }, []);
  return null;
}

createRoot(document.getElementById('root')!).render(<StrictMode><App/></StrictMode>);
