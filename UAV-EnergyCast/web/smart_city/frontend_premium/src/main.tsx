import {StrictMode, useEffect, useMemo, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import './style.css';
import {get, mmss, nice, post, STATE_LABEL, useLive} from './api';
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
  stats: ReturnType<typeof useLive>['stats']; scen: any; setFrame: (f: Frame) => void; playing: boolean; setPlaying: (p: boolean) => void};

/* Route ids are those of the classic interface (#/fleet ... #/methodology), so links, captures and the benchmark keep working.
   Grouping follows directive 4.1: Operations, Forecasting, Research. */
const PAGES = [
  {id: 'fleet', label: 'Fleet Command Center', short: 'Fleet', icon: 'fleet', group: 'Operations', C: FleetPage},
  {id: 'mission', label: 'Mission Intelligence', short: 'Missions', icon: 'mission', group: 'Operations', C: MissionPage},
  {id: 'charging', label: 'Charging & Return-to-Home', short: 'Charging', icon: 'charge', group: 'Operations', C: ChargingPage},
  {id: 'forecast', label: 'AI Forecasting Lab', short: 'Forecasting', icon: 'forecast', group: 'Forecasting', C: ForecastPage},
  {id: 'energy', label: 'Energy & Range Intelligence', short: 'Energy', icon: 'energy', group: 'Forecasting', C: EnergyPage},
  {id: 'analytics', label: 'Research Analytics', short: 'Analytics', icon: 'analytics', group: 'Research', C: AnalyticsPage},
  {id: 'performance', label: 'System Performance', short: 'Performance', icon: 'perf', group: 'Research', C: PerformancePage},
  {id: 'methodology', label: 'Methodology & Provenance', short: 'Provenance', icon: 'method', group: 'Research', C: MethodologyPage},
];
const GROUPS = ['Operations', 'Forecasting', 'Research'];

function parseHash() {
  const h = location.hash.replace(/^#\/?/, '');
  const [page, q] = h.split('?');
  return {page: PAGES.some(p => p.id === page) ? page : 'fleet', params: new URLSearchParams(q ?? '')};
}
const prefersReduced = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches;

function App() {
  const [route, setRoute] = useState(parseHash());
  useEffect(() => {const f = () => setRoute(parseHash()); window.addEventListener('hashchange', f); return () => window.removeEventListener('hashchange', f);}, []);
  const p0 = route.params;
  const [present, setPresent] = useState(p0.get('present') === '1');
  const [theme, setTheme] = useState<'dark' | 'light'>(p0.get('theme') === 'light' ? 'light' : p0.get('theme') === 'dark' ? 'dark' : p0.get('present') === '1' ? 'light' : 'dark');
  const [nav, setNav] = useState(p0.get('nav') !== '0' && !(typeof innerWidth !== 'undefined' && innerWidth < 1100));
  const [mobileNav, setMobileNav] = useState(false);
  const [reduced, setReduced] = useState(p0.get('motion') === '0' || (p0.get('motion') !== '1' && prefersReduced()));
  const [playing, setPlaying] = useState(p0.get('play') !== '0');
  const [rate, setRate] = useState(Number(p0.get('rate') ?? 1));
  const [scen, setScen] = useState<any>(null);
  const [session, setSession] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(p0.get('uid'));
  const [cfg, setCfg] = useState<any>(null);
  const [showScen, setShowScen] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const {frame, setFrame, stats} = useLive(session, playing, rate);
  const [now, setNow] = useState(Date.now());
  useEffect(() => {const t = window.setInterval(() => setNow(Date.now()), 500); return () => window.clearInterval(t);}, []);
  useEffect(() => {document.documentElement.dataset.theme = theme;}, [theme]);
  useEffect(() => {document.documentElement.classList.toggle('present', present);}, [present]);
  useEffect(() => {document.documentElement.classList.toggle('reduced-motion', reduced);}, [reduced]);
  // optional UI text scale (?fs=12..28 px), e.g. for legible figures at print size; layout and data are unchanged
  useEffect(() => {const fs = Number(p0.get('fs')); if (fs >= 12 && fs <= 28) document.documentElement.style.setProperty('--fs', `${fs}px`);}, []);

  const start = async (c: any) => {
    setBusy(true);
    try {
      const f = await post<Frame>('/api/sc/session', c);
      setFrame(f); setSession(f.session); setErr(null);
    } catch (e) {setErr(String(e));} finally {setBusy(false);}
  };
  const boot = () => get('/api/sc/scenarios').then(s => {
    setScen(s);
    const d = s.default;
    const c = {stratum: p0.get('stratum') ?? d.stratum, fleet_size: Number(p0.get('n') ?? d.fleet_size), seed: Number(p0.get('seed') ?? d.seed),
      beta: Number(p0.get('beta') ?? d.beta), t: Number(p0.get('t') ?? 0), ...(p0.get('policy') ? {policy: p0.get('policy')} : {})};
    setCfg(c); start(c);
  }).catch(e => setErr(String(e)));
  useEffect(() => {boot();}, []);
  useEffect(() => {
    if (!frame || (selected && frame.uavs.some(u => u.uid === selected))) return;
    const u = frame.uavs.find(x => ['EN_ROUTE', 'EXECUTING_MISSION', 'AVAILABLE', 'RETURNING'].includes(x.state)) ?? frame.uavs[0];
    if (u) setSelected(u.uid);
  }, [frame?.session, frame?.t]);

  const page = PAGES.find(p => p.id === route.page)!;
  const age = frame?.server_time_ms ? (now - frame.server_time_ms) / 1000 : null;
  const delayed = playing && age !== null && age > 2.5;
  const go = (id: string) => {location.hash = `#/${id}`; setMobileNav(false);};
  const step = async () => {if (session) setFrame(await post<Frame>(`/api/sc/session/${session}/step`, {n: 1}));};
  const seek = async (t: number) => {if (!session) return; setBusy(true); try {setFrame(await post<Frame>(`/api/sc/session/${session}/seek`, {t}));} catch (e) {setErr(String(e));} finally {setBusy(false);}};
  const sel = frame?.uavs.find(u => u.uid === selected) ?? null;
  // end of the replay: the last recording ends at launch + recorded rows (taken from the frame; no extra request)
  const tEnd = useMemo(() => frame ? Math.max(...frame.uavs.map(u => u.launch_s + u.rows)) : 0, [frame?.session]);
  const [scrub, setScrub] = useState<number | null>(null);
  const kbSeek = useRef<number | null>(null);   // keyboard scrubbing: seek once the keys have been released for 450 ms

  return (
    <div className={'shell' + (nav ? '' : ' nav-collapsed') + (mobileNav ? ' nav-open' : '')}>
      <a className="skip" href="#main">Skip to content</a>
      <aside className="sidebar" aria-label="Main navigation">
        <div className="brand">
          <svg width="32" height="32" viewBox="0 0 48 48" aria-hidden><rect width="48" height="48" rx="10" fill="var(--brand-tile)"/><path d="M14 14l20 20M14 34l20-20" stroke="var(--accent)" strokeWidth="4" strokeLinecap="round"/><circle cx="24" cy="24" r="6" fill="var(--teal)"/></svg>
          <div className="brand-text"><b>UAV-EnergyCast</b><span>Smart City UAV Operations Center</span></div>
          <button className="icon-btn mobile-only" onClick={() => setMobileNav(false)} aria-label="Close navigation"><Icon name="close"/></button>
        </div>
        <nav>{GROUPS.map(g => <div className="nav-group" key={g} role="group" aria-label={g}>
          <div className="nav-group-label">{g}</div>
          {PAGES.filter(p => p.group === g).map(p => {const i = PAGES.indexOf(p); return <a key={p.id} href={`#/${p.id}`} className={p.id === route.page ? 'active' : ''}
            aria-current={p.id === route.page ? 'page' : undefined} title={nav ? undefined : p.label} onClick={() => setMobileNav(false)}>
            <Icon name={p.icon}/><span className="nav-label">{p.label}</span><kbd aria-hidden>{i + 1}</kbd></a>;})}
        </div>)}</nav>
        <div className="sidebar-foot">
          <button className="nav-tool" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label={`Switch to ${theme === 'dark' ? 'Light Publication' : 'Dark Operations'} mode`}>
            <Icon name={theme === 'dark' ? 'sun' : 'moon'}/><span className="nav-label">{theme === 'dark' ? 'Light Publication mode' : 'Dark Operations mode'}</span></button>
          <button className="nav-tool" onClick={() => setNav(!nav)} aria-label={nav ? 'Collapse navigation' : 'Expand navigation'} aria-expanded={nav}>
            <Icon name={nav ? 'collapse' : 'expand'}/><span className="nav-label">Collapse</span></button>
        </div>
      </aside>
      {mobileNav && <div className="scrim" onClick={() => setMobileNav(false)} aria-hidden/>}
      <div className="main-col">
        <header className="topbar">
          <button className="icon-btn mobile-only" onClick={() => setMobileNav(true)} aria-label="Open navigation"><Icon name="menu"/></button>
          <div className="title-block"><span className="crumb">{page.group}</span><h1>{page.label}</h1></div>
          <div className="transport" role="group" aria-label="Replay controls">
            <button onClick={() => setPlaying(!playing)} aria-label={playing ? 'Pause replay' : 'Resume replay'} className="icon-btn primary-ghost" title={playing ? 'Pause (Space)' : 'Resume (Space)'}><Icon name={playing ? 'pause' : 'play'}/></button>
            <button onClick={step} aria-label="Step one simulated second" className="icon-btn" disabled={playing} title="Step one second (paused)"><Icon name="step"/></button>
            <label className="rate"><span className="sr">Simulated seconds per update</span>
              <select value={rate} onChange={e => setRate(Number(e.target.value))} aria-label="Simulated seconds per update">{[1, 2, 5, 10].map(r => <option key={r} value={r}>{r}×</option>)}</select></label>
            <button onClick={() => seek(0)} aria-label="Restart the scenario from 0:00" className="icon-btn" title="Restart scenario (deterministic replay)" disabled={busy}><Icon name="reset"/></button>
          </div>
          <div className="clock" title="Simulated clock of the replay"><Icon name="clock" size={15}/><b className="num">{frame ? mmss(frame.t) : '—'}</b>
            {frame && <input type="range" className="timeline" min={0} max={tEnd} step={10} value={scrub ?? frame.t} aria-label="Replay timeline; release to seek"
              onChange={e => setScrub(Number(e.target.value))} onPointerUp={() => {if (scrub !== null) {seek(scrub); setScrub(null);}}}
              onKeyUp={e => {if (scrub !== null && (e.key.startsWith('Arrow') || e.key.startsWith('Page') || e.key === 'Home' || e.key === 'End')) {const v = scrub;
                if (kbSeek.current !== null) window.clearTimeout(kbSeek.current);
                kbSeek.current = window.setTimeout(() => {kbSeek.current = null; seek(v); setScrub(null);}, 450);}}}/>}
          </div>
          <div className="top-tools">
            <button className={'icon-btn' + (present ? ' on' : '')} onClick={() => {const v = !present; setPresent(v); if (v) setTheme('light');}} aria-pressed={present} title="Publication view: light background, larger labels, figure-focused layout" aria-label="Publication view"><Icon name="present"/></button>
            <button className={'icon-btn' + (reduced ? ' on' : '')} onClick={() => setReduced(!reduced)} aria-pressed={reduced} title="Reduced motion" aria-label="Reduced motion"><Icon name="motion"/></button>
            <button className="icon-btn" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} title={theme === 'dark' ? 'Light Publication mode' : 'Dark Operations mode'} aria-label="Toggle theme"><Icon name={theme === 'dark' ? 'sun' : 'moon'}/></button>
          </div>
        </header>
        {/* persistent context: scenario, active policy, selected UAV, replay status and forecast freshness */}
        <div className="contextbar" aria-label="Session context">
          {frame ? <>
            <button className="ctx scen-btn" onClick={() => setShowScen(!showScen)} aria-expanded={showScen} aria-haspopup="dialog" title="Change scenario">
              <span className="ctx-k">Scenario</span><span>{frame.spec.stratum.replace(/_/g, ' ')} · {frame.spec.fleet_size} UAVs · seed {frame.spec.seed} · β {frame.spec.beta}</span><Icon name="chevron" size={14}/></button>
            <span className="ctx"><span className="ctx-k">Policy</span><span>{frame.policy.label}</span>{frame.policy.status === 'APPLICATION_DEFAULT' ? <Pill tone="info">default</Pill> : <Pill tone="warning">experimental comparison</Pill>}</span>
            <span className="ctx"><span className="ctx-k">Selected</span>{sel ? <><b>{sel.uid}</b><span className="muted">{sel.terminal ? 'Offline' : STATE_LABEL[sel.state] ?? sel.state}</span>
              <span className="muted">forecast {sel.forecast?.origin_k === null || !sel.forecast ? 'none' : sel.forecast.age_s ? `${sel.forecast.age_s} s old` : 'fresh'}</span></> : '—'}</span>
            <span className="ctx ctx-status">{busy ? <Pill tone="info">Seeking…</Pill> : frame.finished ? <Pill tone="muted">Replay finished</Pill> : stats.connected ?
              (delayed ? <Pill tone="warning">Delayed · update {age?.toFixed(1)} s old</Pill> : <Pill tone={playing ? 'good' : 'muted'} icon={playing ? 'ok' : 'pause2'}>{playing ? 'Live replay' : 'Paused'} · {age === null ? '—' : age.toFixed(1) + ' s'}</Pill>) :
              <Pill tone="serious">Disconnected</Pill>}</span>
          </> : <span className="ctx muted">{err ? 'No session' : 'Starting the simulation session…'}</span>}
        </div>
        {showScen && scen && cfg && <div className="scen-pop" role="dialog" aria-label="Scenario" onKeyDown={e => e.key === 'Escape' && setShowScen(false)}>
          <div className="form-grid">
            <label className="field">Stratum<select value={cfg.stratum} onChange={e => setCfg({...cfg, stratum: e.target.value})}>{Object.keys(scen.strata).map((s: string) => <option key={s} value={s}>{s.replace(/_/g, ' ')}</option>)}</select></label>
            <label className="field">Fleet size<select value={cfg.fleet_size} onChange={e => setCfg({...cfg, fleet_size: Number(e.target.value)})}>{[1, ...scen.fleet_sizes].map((n: number) => <option key={n}>{n}</option>)}</select></label>
            <label className="field">Seed<select value={cfg.seed} onChange={e => setCfg({...cfg, seed: Number(e.target.value)})}>{scen.seeds.map((n: number) => <option key={n}>{n}</option>)}</select></label>
            <label className="field">Allowance level β<select value={cfg.beta} onChange={e => setCfg({...cfg, beta: Number(e.target.value)})}>{scen.beta.map((n: number) => <option key={n}>{n}</option>)}</select></label>
            <label className="field wide">Decision policy<select value={cfg.policy ?? scen.default.policy} onChange={e => setCfg({...cfg, policy: e.target.value})}>
              {Object.entries(scen.policies).map(([k, v]: any) => <option key={k} value={k}>{v.label}{v.status === 'APPLICATION_DEFAULT' ? ' (application default)' : v.status === 'EVALUATED_FAIL' ? ' (experimental; did not meet the advancement criteria)' : v.status === 'CONTROL' ? ' (control)' : ' (research comparison)'}</option>)}</select></label>
          </div>
          <div className="actions"><button className="btn primary" onClick={() => {start({...cfg, t: 0}); setShowScen(false);}}>Start episode</button><button className="btn ghost" onClick={() => setShowScen(false)}>Cancel</button></div>
          <p className="explain">Episodes follow the frozen mission protocol (held-out test recordings, staggered launches, Poisson requests). Moving Average with the standard energy-screening rule is the application default.</p>
        </div>}
        {err && <div className="banner error" role="alert"><Icon name="crit"/><span>{err}</span><button className="btn secondary sm" onClick={() => {setErr(null); session ? seek(frame?.t ?? 0) : boot();}}>Retry</button></div>}
        <main id="main" key={route.page} className={`page page-${route.page}`} tabIndex={-1}>
          {frame ? <page.C frame={frame} selected={selected} setSelected={setSelected} present={present} params={route.params} stats={stats} scen={scen} setFrame={setFrame}
            playing={playing} setPlaying={setPlaying}/> :
            <div className="boot" role="status"><div className="skeleton tall"/><div className="skeleton"/><p className="muted">{err ? 'The backend did not answer. Check that the server is running, then retry.' : 'Starting the simulation session…'}</p></div>}
        </main>
      </div>
      <KeyNav go={go} toggle={() => setPlaying(p => !p)}/>
    </div>
  );
}

function KeyNav({go, toggle}: {go: (id: string) => void; toggle: () => void}) {
  useEffect(() => {
    const f = (e: KeyboardEvent) => {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      if ((e.target as HTMLElement).closest('input,select,textarea,button,[role=application],[contenteditable]')) return;
      const n = Number(e.key);
      if (n >= 1 && n <= PAGES.length) go(PAGES[n - 1].id);
      if (e.key === ' ') {e.preventDefault(); toggle();}
    };
    window.addEventListener('keydown', f);
    return () => window.removeEventListener('keydown', f);
  }, []);
  return null;
}


createRoot(document.getElementById('root')!).render(<StrictMode><App/></StrictMode>);
