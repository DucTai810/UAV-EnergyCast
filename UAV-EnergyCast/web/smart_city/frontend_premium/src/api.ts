// Data access shared with the classic interface (web/smart_city/frontend/src/api.ts): same endpoints, same live stream and the same
// window.__scLive measurement log used by the end-to-end benchmark. Only the helpers at the end of this file are new.
import {useEffect, useRef, useState} from 'react';

export type Forecast = {origin_k: number | null; age_s: number | null; fresh: boolean; issued_t?: number; method?: string; mean_power_w?: number; mean_speed_mps?: number;
  regime?: string; flag_unsupported_regime?: boolean; flag_disagreement_power?: boolean; flag_disagreement_speed?: boolean} | null;
export type Mission = {id: string; kind: string; leg: string; progress_m: number; go_m: number; back_m: number; waypoints: number[][]; start_xy: number[];
  station_id: string; station_xy: number[]; assigned_s: number; service_left: number; planned_total_s: number | null; planned_margin_wh: number | null};
export type UAV = {uid: string; flight_id: string; state: string; terminal: string | null; xy: number[]; k: number; rows: number; launch_s: number;
  remaining_wh: number | null; allowance_wh: number; reserve_wh: number; cycle: number; mission: Mission | null;
  rth: {station_id: string; station_xy: number[]; progress_m: number; length_m: number; reason: string} | null;
  charging: {station_id: string; queued: boolean; progress: number; until_s?: number} | null; forecast: Forecast; alerts: string[];
  advisory: {station_id: string; predicted_return_wh: number; threshold_wh: number} | null};
export type Station = {id: string; xy: number[]; capacity: number; charge_s: number; slots: string[]; queue: string[]};
export type Frame = {t: number; session: string; seq?: number; server_time_ms?: number; spec: Record<string, any>; direction: string; fleet_dataset: string; finished: boolean;
  counts: Record<string, number>; uavs: UAV[]; stations: Station[];
  pending: {id: string; kind: string; priority: number; waypoints: number[][]; arrival_s: number; waiting_s: number; attempts: number; last_reason: string | null; max_wait_s: number}[];
  recent_decisions: {id: string; kind: string; arrival_s: number; outcome: string; uid: string | null; reason_code: string | null; explanation: string | null; attempts: number}[];
  alerts: {uid: string; code: string; severity: string}[]; totals: Record<string, any>; events: Record<string, any>[]; trails: Record<string, number[][]>;
  policy: {name: string; label: string; method: string; status: string}; version: string; extent?: number[]};

export async function get<T = any>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}
export async function post<T = any>(url: string, body: any): Promise<T> {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}

export type ClientStats = {received: number; dropped: number; update_rate_hz: number | null; freshness_ms_p50: number | null; freshness_ms_p95: number | null;
  render_fps: number | null; connected: boolean; last_ms: number | null};

/** One server-paced update stream; measures browser-side freshness, update rate and sequence gaps (dropped updates). */
export function useLive(session: string | null, playing: boolean, rate: number) {
  const [frame, setFrame] = useState<Frame | null>(null);
  const [stats, setStats] = useState<ClientStats>({received: 0, dropped: 0, update_rate_hz: null, freshness_ms_p50: null, freshness_ms_p95: null, render_fps: null, connected: false, last_ms: null});
  const ws = useRef<WebSocket | null>(null);
  const acc = useRef({received: 0, dropped: 0, lastSeq: 0, fresh: [] as number[], arrivals: [] as number[],
    // measurement log for the end-to-end benchmark (EXP84): bounded; exposed read-only as window.__scLive
    log: {recv: [] as number[], render: [] as number[], renderSeq: [] as number[], arrive: [] as number[], seq: [] as number[], t: [] as number[], finished: false}});
  useEffect(() => {
    if (!session) return;
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const sock = new WebSocket(`${proto}://${location.host}/ws/sc/live`);
    ws.current = sock;
    sock.onopen = () => {sock.send(JSON.stringify({session, playing, rate})); setStats(s => ({...s, connected: true}));};
    sock.onclose = () => setStats(s => ({...s, connected: false}));
    sock.onmessage = ev => {
      const f: Frame = JSON.parse(ev.data);
      const a = acc.current;
      const now = Date.now();
      a.received += 1;
      if (f.seq && a.lastSeq && f.seq > a.lastSeq + 1) a.dropped += f.seq - a.lastSeq - 1;
      if (f.seq) a.lastSeq = f.seq;
      if (f.server_time_ms) a.fresh.push(now - f.server_time_ms);
      a.arrivals.push(now);
      if (a.fresh.length > 300) a.fresh.shift();
      if (a.arrivals.length > 60) a.arrivals.shift();
      const L = a.log;
      if (L.recv.length < 7200 && f.server_time_ms) {L.recv.push(now - f.server_time_ms); L.arrive.push(now); L.seq.push(f.seq ?? 0); L.t.push(f.t);}
      L.finished = !!f.finished;
      setFrame(f);
    };
    const timer = window.setInterval(() => {
      const a = acc.current;
      const fs = [...a.fresh].sort((x, y) => x - y);
      const q = (p: number) => fs.length ? fs[Math.min(fs.length - 1, Math.floor(p * fs.length))] : null;
      const arr = a.arrivals;
      const rateHz = arr.length > 2 ? (arr.length - 1) / ((arr[arr.length - 1] - arr[0]) / 1000) : null;
      const st = {received: a.received, dropped: a.dropped, update_rate_hz: rateHz, freshness_ms_p50: q(0.5), freshness_ms_p95: q(0.95),
        render_fps: null, connected: sock.readyState === 1, last_ms: a.fresh.length ? a.fresh[a.fresh.length - 1] : null};
      setStats(st);
      if (sock.readyState === 1) sock.send(JSON.stringify({client: st}));
    }, 5000);
    return () => {window.clearInterval(timer); sock.close();};
  }, [session]);
  useEffect(() => {
    if (ws.current && ws.current.readyState === 1) ws.current.send(JSON.stringify({playing, rate}));
  }, [playing, rate]);
  // browser freshness: server send time -> the frame committed to the DOM and the next animation frame (painted)
  useEffect(() => {
    if (!frame?.server_time_ms) return;
    const sent = frame.server_time_ms, seq = frame.seq ?? 0, L = acc.current.log;
    requestAnimationFrame(() => {if (L.render.length < 7200) {L.render.push(Date.now() - sent); L.renderSeq.push(seq);}});
    (window as any).__scLive = acc.current;
  }, [frame]);
  return {frame, setFrame, stats};
}

/** Fetch on demand when the key changes, at most once per `minMs`. */
export function useFetch<T = any>(url: string | null, key: any, minMs = 900) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const last = useRef(0);
  const pending = useRef<number | null>(null);
  useEffect(() => {
    if (!url) {setData(null); return;}
    const run = () => {last.current = Date.now(); get<T>(url).then(d => {setData(d); setError(null);}).catch(e => setError(String(e)));};
    const wait = minMs - (Date.now() - last.current);
    if (wait <= 0) run(); else {if (pending.current) window.clearTimeout(pending.current); pending.current = window.setTimeout(run, wait);}
    return () => {if (pending.current) window.clearTimeout(pending.current);};
  }, [url, key]);
  return {data, error};
}

export const STATE_LABEL: Record<string, string> = {
  OFFLINE: 'Offline', INSUFFICIENT_HISTORY: 'Warm-up', AVAILABLE: 'Available', RESERVED: 'Reserved', EN_ROUTE: 'En route', EXECUTING_MISSION: 'On task',
  RETURNING: 'Returning', CHARGING: 'Charging', COMPLETED: 'Completed', MISSION_INTERRUPTED: 'Interrupted', TELEMETRY_UNAVAILABLE: 'Telemetry gap'};
export const STATE_TONE: Record<string, string> = {
  OFFLINE: 'muted', INSUFFICIENT_HISTORY: 'info', AVAILABLE: 'good', RESERVED: 'accent', EN_ROUTE: 'accent', EXECUTING_MISSION: 'accent',
  RETURNING: 'serious', CHARGING: 'warning', COMPLETED: 'good', MISSION_INTERRUPTED: 'critical', TELEMETRY_UNAVAILABLE: 'serious'};
export const OUTCOME_TONE: Record<string, string> = {
  ASSIGN: 'good', RECOMMENDED: 'good', FEASIBLE: 'info', DEFER: 'warning', NO_FEASIBLE_CANDIDATE: 'critical', ABSTAIN: 'warning', INSUFFICIENT_TELEMETRY: 'serious',
  EXTRAPOLATION_REQUIRED: 'warning', NO_AVAILABLE_UAV: 'serious', INSUFFICIENT_ENERGY: 'critical', LOCAL_BUDGET_CRITICAL: 'critical', NO_FORECAST: 'serious',
  UNAVAILABLE: 'muted', MOTION_FORECAST_TOO_LOW: 'warning', RELIABILITY_FLAG: 'warning'};
export const ALERT_LABEL: Record<string, string> = {
  BELOW_RESERVE: 'Below reserve', STALE_FORECAST: 'Stale forecast', UNSUPPORTED_REGIME: 'Unsupported regime', TELEMETRY_UNAVAILABLE: 'Telemetry gap',
  RECHARGE_ADVISED: 'Recharge advised', WARM_UP: 'Warm-up', NOT_LAUNCHED: 'Not launched'};
export const alertLabel = (c: string) => ALERT_LABEL[c] ?? c.replace(/^RETURNING_/, 'Returning: ').replace(/^OFFLINE_/, 'Offline: ').replace(/_/g, ' ').toLowerCase().replace(/^./, x => x.toUpperCase());
export const nice = (s: string | null | undefined) => (s ?? '').replace(/_/g, ' ').toLowerCase().replace(/^./, x => x.toUpperCase());

/** Fixed method colours (colour follows the entity, never its rank); reference palette slot order, validated with the dataviz validator. */
export const METHOD_SLOT: Record<string, number> = {MovingAverage: 1, Power_CS: 2, ACEM_Net: 3, CEM_Net: 4, Independent_EM: 5, Independent_TCNs: 6, Reliability_Selected: 7, Residual_TCN: 8};
export const methodVar = (m: string) => METHOD_SLOT[m] ? `var(--series-${METHOD_SLOT[m]})` : 'var(--text-secondary)';
export const fmt = (x: number | null | undefined, d = 1) => x === null || x === undefined || !isFinite(x) ? '—' : x.toFixed(d);
export const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.max(0, s % 60)).padStart(2, '0')}`;

/* ---------------------------------------------------------------- helpers added for the redesigned interface */

/** Download rows as CSV. Values are written exactly as received from the API (no rounding), so the file is an aggregate-table export. */
export function downloadCsv(name: string, rows: Record<string, any>[], columns?: string[]) {
  if (!rows.length) return;
  const cols = columns ?? Object.keys(rows[0]);
  const esc = (v: any) => {
    if (v === null || v === undefined) return '';
    const s = typeof v === 'object' ? JSON.stringify(v) : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const text = [cols.join(','), ...rows.map(r => cols.map(c => esc(r[c])).join(','))].join('\n') + '\n';
  const url = URL.createObjectURL(new Blob([text], {type: 'text/csv;charset=utf-8'}));
  const a = document.createElement('a');
  a.href = url; a.download = name.endsWith('.csv') ? name : name + '.csv';
  document.body.appendChild(a); a.click(); a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Threshold status of one method of the local energy-allowance analysis (directive 4.4 wording), from the backend fields only. */
export type BudgetStatus = 'reached' | 'truncated' | 'unavailable';
export const BUDGET_STATUS_TEXT: Record<BudgetStatus, string> = {
  reached: 'Threshold reached within 60 s', truncated: 'Threshold not reached — 60 s truncated path length', unavailable: 'Unavailable'};
export const EXTRAPOLATION_TEXT = 'Extrapolation (not validated)';
export function budgetStatus(M: any): BudgetStatus {
  if (!M || M.distance_m === null || M.distance_m === undefined) return 'unavailable';
  return M.crossed ? 'reached' : 'truncated';
}

/** Display labels for the methods of the comparison table; the backend label is used when present. */
export const METHOD_SHORT: Record<string, string> = {MovingAverage: 'Moving Average', Power_CS: 'Power-CS', Independent_EM: 'Independent energy–motion',
  Independent_TCNs: 'Independent TCNs', CEM_Net: 'CEM-Net', ACEM_Net: 'ACEM-Net', Reliability_Selected: 'Reliability-selected', Residual_TCN: 'Residual TCN'};
