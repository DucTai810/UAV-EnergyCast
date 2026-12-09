import type {ReactNode} from 'react';
import {fmt} from './api';

/* One stroke icon set (24-px grid, 1.8-px stroke). Icons always accompany a text label or an aria-label. */
const P: Record<string, string> = {
  fleet: 'M3 12h4l3-8 4 16 3-8h4', forecast: 'M3 17l5-6 4 3 5-7 4 4M3 21h18', energy: 'M13 2L4 14h7l-1 8 9-12h-7z',
  mission: 'M12 21s-7-6.2-7-11a7 7 0 0114 0c0 4.8-7 11-7 11zm0-8.5a2.5 2.5 0 100-5 2.5 2.5 0 000 5z',
  charge: 'M7 7h8v13H7zM10 4h2v3h-2zM18 10v5M11 10l-2 4h3l-2 4', analytics: 'M4 20V10M10 20V4M16 20v-7M22 20H2', perf: 'M12 13l4-4M21 12a9 9 0 11-18 0 9 9 0 0118 0z',
  method: 'M4 4h16v6H4zM4 14h7v6H4zM15 14h5v6h-5z', play: 'M7 5l12 7-12 7z', pause: 'M7 5h4v14H7zM14 5h4v14h-4z', present: 'M4 4h16v12H4zM8 20h8M12 16v4M8 12l3-3 2 2 3-3',
  sun: 'M12 4V2M12 22v-2M4 12H2M22 12h-2M5.6 5.6L4.2 4.2M19.8 19.8l-1.4-1.4M5.6 18.4l-1.4 1.4M19.8 4.2l-1.4 1.4M12 17a5 5 0 100-10 5 5 0 000 10z',
  moon: 'M20 14.5A8 8 0 019.5 4a8 8 0 1010.5 10.5z', ok: 'M5 12l5 5 9-10', warn: 'M12 3l10 18H2zM12 10v4M12 17v.5', crit: 'M12 3a9 9 0 110 18 9 9 0 010-18zM12 7v6M12 16v.5',
  info: 'M12 3a9 9 0 110 18 9 9 0 010-18zM12 11v6M12 7.5v.5', dot: 'M12 9a3 3 0 110 6 3 3 0 010-6z', collapse: 'M15 6l-6 6 6 6', expand: 'M9 6l6 6-6 6',
  refresh: 'M20 11a8 8 0 10-2.3 5.7M20 5v6h-6', step: 'M6 5v14M10 5l10 7-10 7z', reset: 'M4 4v6h6M4.5 10A8 8 0 1112 20',
  search: 'M11 18a7 7 0 100-14 7 7 0 000 14zM20 20l-4-4', fit: 'M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5', plus: 'M12 5v14M5 12h14', minus: 'M5 12h14',
  layers: 'M12 3l9 5-9 5-9-5zM3 13l9 5 9-5', download: 'M12 4v11M7 10l5 5 5-5M5 20h14', close: 'M6 6l12 12M18 6L6 18', menu: 'M4 7h16M4 12h16M4 17h16',
  clock: 'M12 21a9 9 0 100-18 9 9 0 000 18zM12 7v5l3 2', uav: 'M5 5l14 14M5 19L19 5M12 10a2 2 0 110 4 2 2 0 010-4z', pause2: 'M9 9v6M15 9v6',
  defer: 'M12 21a9 9 0 100-18 9 9 0 000 18zM12 7v5l3 2', reject: 'M12 21a9 9 0 100-18 9 9 0 000 18zM8 8l8 8', censor: 'M4 12h16M12 3a9 9 0 110 18 9 9 0 010-18z',
  chevron: 'M9 6l6 6-6 6', motion: 'M4 12h3l2-5 3 10 2-5h6'};
export const Icon = ({name, size = 18}: {name: string; size?: number}) =>
  <svg className="icon" width={size} height={size} viewBox="0 0 24 24" aria-hidden fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d={P[name] ?? P.dot}/></svg>;

/* Status badges carry an icon shape and a text label as well as a colour, so status never depends on colour alone. */
const TONE_ICON: Record<string, string> = {good: 'ok', warning: 'warn', serious: 'warn', critical: 'crit', info: 'info', accent: 'dot', muted: 'dot'};
export function Pill({tone, children, title, icon}: {tone: string; children: ReactNode; title?: string; icon?: string}) {
  return <span className={`pill tone-${tone}`} title={title}><Icon name={icon ?? TONE_ICON[tone] ?? 'dot'} size={13}/>{children}</span>;
}

/** One compact KPI cell; the band arranges several in a single row. */
export function Kpi({label, value, unit, tone, sub, title}: {label: string; value: ReactNode; unit?: string; tone?: string; sub?: ReactNode; title?: string}) {
  return <div className={'kpi' + (tone ? ' tone-' + tone : '')} title={title}>
    <div className="kpi-label">{tone && <i className="kpi-mark" aria-hidden/>}{label}</div>
    <div className="kpi-value">{value}{unit && <small>{unit}</small>}</div>
    {sub && <div className="kpi-sub">{sub}</div>}
  </div>;
}

export function Card({title, children, actions, className, evidence, id, sub}: {title?: ReactNode; children: ReactNode; actions?: ReactNode; className?: string;
  evidence?: string; id?: string; sub?: ReactNode}) {
  return <section className={'card ' + (className ?? '')} id={id} aria-label={typeof title === 'string' ? title : undefined}>
    {(title || actions) && <header className="card-head">
      <div className="card-titles"><h2>{title}</h2>{sub && <p className="card-sub">{sub}</p>}</div>
      {evidence && <Evidence kind={evidence}/>}
      {actions && <div className="card-actions">{actions}</div>}
    </header>}
    {children}
  </section>;
}

const EVID: Record<string, [string, string, string]> = {
  historical: ['Historical result', 'info', 'Stored result of the completed forecasting studies; nothing is recomputed here'],
  exploratory_new: ['Exploratory simulation', 'warning', 'Trace-driven synthetic simulation on exposed test recordings'],
  independent: ['Independent cohort', 'good', 'External cohort evaluated once with frozen models'],
  live: ['Live measurement', 'accent', 'Measured by this server process and this browser since start'],
  stored: ['Stored benchmark', 'info', 'Measurement files written by the benchmark scripts'],
  simulation: ['Simulation (synthetic)', 'muted', 'Synthetic city and declared energy allowances']};
export const Evidence = ({kind}: {kind: string}) => <Pill tone={EVID[kind]?.[1] ?? 'muted'} title={EVID[kind]?.[2]}>{EVID[kind]?.[0] ?? kind}</Pill>;

/** Simulated allowance bar with the reserve marked (a declared allowance, not a battery state of charge). */
export function EnergyBar({remaining, allowance, reserve, compact, label = 'simulated energy allowance remaining'}: {remaining: number | null; allowance: number;
  reserve: number; compact?: boolean; label?: string}) {
  const f = remaining === null ? 0 : Math.max(0, Math.min(1, remaining / allowance));
  const r = reserve / allowance;
  const tone = remaining === null ? 'muted' : remaining < reserve ? 'critical' : remaining < 2 * reserve ? 'warning' : 'good';
  return <div className={'ebar' + (compact ? ' compact' : '')} role="meter" aria-valuemin={0} aria-valuemax={allowance} aria-valuenow={remaining ?? 0} aria-label={label}>
    <div className="ebar-track"><div className={`ebar-fill tone-bg-${tone}`} style={{width: `${f * 100}%`}}/><div className="ebar-reserve" style={{left: `${r * 100}%`}} title="reserve"/></div>
    {!compact && <div className="ebar-text"><span>{remaining === null ? 'ledger undefined' : `${fmt(remaining, 2)} of ${fmt(allowance, 1)} Wh`}</span><span className="muted">reserve {fmt(reserve, 2)} Wh</span></div>}
  </div>;
}

/* Loading, empty, error and stale states (directive 4.7). The error state's button repeats the real request. */
export const Loading = ({label = 'Loading…', rows = 3}: {label?: string; rows?: number}) =>
  <div className="state loading" role="status" aria-live="polite"><span className="sr">{label}</span>{Array.from({length: rows}, (_, i) => <div key={i} className="skeleton" style={{width: `${92 - i * 14}%`}}/>)}<p className="muted small">{label}</p></div>;
export const Empty = ({children, icon = 'info'}: {children: ReactNode; icon?: string}) => <div className="state empty"><Icon name={icon} size={20}/><div>{children}</div></div>;
export const ErrorState = ({message, onRetry}: {message: string; onRetry?: () => void}) =>
  <div className="state error" role="alert"><Icon name="crit" size={20}/><div><b>Request failed.</b> <span className="mono small">{message.slice(0, 240)}</span></div>
    {onRetry && <button className="btn secondary" onClick={onRetry}><Icon name="refresh" size={15}/>Retry</button>}</div>;

export const Kv = ({k, v, title}: {k: ReactNode; v: ReactNode; title?: string}) => <div className="kv" title={title}><span>{k}</span><b>{v}</b></div>;

/** Single-choice segmented control (a radio group: arrow keys move, the selected option is announced). */
export function Segmented<T extends string | number>({value, options, onChange, label, size}: {value: T; options: {v: T; label: ReactNode; title?: string}[];
  onChange: (v: T) => void; label: string; size?: 'sm'}) {
  return <div className={'seg' + (size ? ' seg-' + size : '')} role="radiogroup" aria-label={label}
    onKeyDown={e => {
      const i = options.findIndex(o => o.v === value);
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {e.preventDefault(); onChange(options[(i + 1) % options.length].v);}
      if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {e.preventDefault(); onChange(options[(i - 1 + options.length) % options.length].v);}
    }}>
    {options.map(o => <button key={String(o.v)} role="radio" aria-checked={o.v === value} tabIndex={o.v === value ? 0 : -1} className={o.v === value ? 'on' : ''}
      title={o.title} onClick={() => onChange(o.v)}>{o.label}</button>)}
  </div>;
}

export const Notice = ({tone = 'info', title, children}: {tone?: string; title?: ReactNode; children: ReactNode}) =>
  <div className={`notice tone-${tone}`} role="note"><Icon name={TONE_ICON[tone] ?? 'info'} size={16}/><div>{title && <b>{title} </b>}{children}</div></div>;

export const DownloadButton = ({onClick, label = 'CSV', title}: {onClick: () => void; label?: string; title?: string}) =>
  <button className="btn ghost sm" onClick={onClick} title={title ?? 'Download the aggregate table as CSV'}><Icon name="download" size={15}/>{label}</button>;
