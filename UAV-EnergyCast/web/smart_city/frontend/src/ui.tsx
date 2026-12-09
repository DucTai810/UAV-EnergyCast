import type {ReactNode} from 'react';
import {fmt} from './api';

const P: Record<string, string> = {
  fleet: 'M3 12h4l3-8 4 16 3-8h4', forecast: 'M3 17l5-6 4 3 5-7 4 4M3 21h18', energy: 'M13 2L4 14h7l-1 8 9-12h-7z', mission: 'M12 21s-7-6.2-7-11a7 7 0 0114 0c0 4.8-7 11-7 11zm0-8.5a2.5 2.5 0 100-5 2.5 2.5 0 000 5z',
  charge: 'M7 7h8v13H7zM10 4h2v3h-2zM18 10v5M11 10l-2 4h3l-2 4', analytics: 'M4 20V10M10 20V4M16 20v-7M22 20H2', perf: 'M12 13l4-4M21 12a9 9 0 11-18 0 9 9 0 0118 0z',
  method: 'M4 4h16v6H4zM4 14h7v6H4zM15 14h5v6h-5z', play: 'M7 5l12 7-12 7z', pause: 'M7 5h4v14H7zM14 5h4v14h-4z', present: 'M3 4h18v12H3zM8 20h8M12 16v4',
  sun: 'M12 4V2M12 22v-2M4 12H2M22 12h-2M5.6 5.6L4.2 4.2M19.8 19.8l-1.4-1.4M5.6 18.4l-1.4 1.4M19.8 4.2l-1.4 1.4M12 17a5 5 0 100-10 5 5 0 000 10z',
  moon: 'M20 14.5A8 8 0 019.5 4a8 8 0 1010.5 10.5z', ok: 'M5 12l5 5 9-10', warn: 'M12 3l10 18H2zM12 10v4M12 17v.5', crit: 'M12 3a9 9 0 110 18 9 9 0 010-18zM12 7v6M12 16v.5',
  info: 'M12 3a9 9 0 110 18 9 9 0 010-18zM12 11v6M12 7.5v.5', dot: 'M12 8a4 4 0 110 8 4 4 0 010-8z', collapse: 'M15 6l-6 6 6 6', expand: 'M9 6l6 6-6 6',
  refresh: 'M20 11a8 8 0 10-2.3 5.7M20 5v6h-6', step: 'M6 5v14M10 5l10 7-10 7z'};
export const Icon = ({name, size = 18}: {name: string; size?: number}) =>
  <svg className="icon" width={size} height={size} viewBox="0 0 24 24" aria-hidden fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d={P[name] ?? P.dot}/></svg>;

const TONE_ICON: Record<string, string> = {good: 'ok', warning: 'warn', serious: 'warn', critical: 'crit', info: 'info', accent: 'dot', muted: 'dot'};
export function Pill({tone, children, title}: {tone: string; children: ReactNode; title?: string}) {
  return <span className={`pill tone-${tone}`} title={title}><Icon name={TONE_ICON[tone] ?? 'dot'} size={13}/>{children}</span>;
}

export function Tile({label, value, unit, tone, sub}: {label: string; value: ReactNode; unit?: string; tone?: string; sub?: ReactNode}) {
  return <div className={`tile ${tone ? 'tone-' + tone : ''}`}><div className="tile-label">{label}</div><div className="tile-value">{value}{unit && <small>{unit}</small>}</div>{sub && <div className="tile-sub">{sub}</div>}</div>;
}

export function Panel({title, children, actions, className, evidence, id}: {title?: ReactNode; children: ReactNode; actions?: ReactNode; className?: string; evidence?: string; id?: string}) {
  return <section className={'panel ' + (className ?? '')} id={id}>
    {(title || actions) && <header className="panel-head"><h2>{title}</h2>{evidence && <Evidence kind={evidence}/>}<div className="panel-actions">{actions}</div></header>}
    {children}
  </section>;
}

const EVID: Record<string, [string, string]> = {historical: ['Historical result', 'info'], exploratory_new: ['New exploratory evaluation', 'warning'],
  independent: ['Independent validation', 'good'], live: ['Live measurement', 'accent'], stored: ['Stored benchmark', 'info'], simulation: ['Simulation (synthetic)', 'muted']};
export const Evidence = ({kind}: {kind: string}) => <Pill tone={EVID[kind]?.[1] ?? 'muted'}>{EVID[kind]?.[0] ?? kind}</Pill>;

/** Simulated allowance bar with the reserve marked (a declared allowance, not a battery state of charge). */
export function EnergyBar({remaining, allowance, reserve, compact}: {remaining: number | null; allowance: number; reserve: number; compact?: boolean}) {
  const f = remaining === null ? 0 : Math.max(0, Math.min(1, remaining / allowance));
  const r = reserve / allowance;
  const tone = remaining === null ? 'muted' : remaining < reserve ? 'critical' : remaining < 2 * reserve ? 'warning' : 'good';
  return <div className={'ebar' + (compact ? ' compact' : '')} role="meter" aria-valuemin={0} aria-valuemax={allowance} aria-valuenow={remaining ?? 0} aria-label="simulated energy allowance remaining">
    <div className="ebar-track"><div className={`ebar-fill tone-bg-${tone}`} style={{width: `${f * 100}%`}}/><div className="ebar-reserve" style={{left: `${r * 100}%`}} title="reserve"/></div>
    {!compact && <div className="ebar-text">{remaining === null ? 'ledger undefined' : `${fmt(remaining, 2)} / ${fmt(allowance, 1)} Wh`}</div>}
  </div>;
}

export const Empty = ({children}: {children: ReactNode}) => <div className="empty">{children}</div>;
export const Kv = ({k, v}: {k: ReactNode; v: ReactNode}) => <div className="kv"><span>{k}</span><b>{v}</b></div>;
