import {useLayoutEffect, useMemo, useRef, useState} from 'react';
import type {Frame, UAV} from './api';
import {STATE_LABEL, STATE_TONE} from './api';
import {Icon} from './ui';

/* Synthetic-city fleet map (schematic metre coordinates; no map tiles, no real place). Positions are the simulator's replayed positions;
   the marker glide between two updates is a CSS transition for presentation only and never enters a calculation. */

const TONE_COLOR: Record<string, string> = {good: 'var(--status-good)', accent: 'var(--accent)', warning: 'var(--status-warning)', serious: 'var(--status-serious)',
  critical: 'var(--status-critical)', info: 'var(--text-secondary)', muted: 'var(--text-muted)'};
export const stateColor = (s: string) => TONE_COLOR[STATE_TONE[s] ?? 'muted'];

type View = [number, number, number, number];
export type Layers = {trails: boolean; routes: boolean; requests: boolean; labels: boolean};
const DEFAULT_LAYERS: Layers = {trails: true, routes: true, requests: true, labels: true};

function cityBlocks(ext: View) {
  const [x0, y0, x1, y1] = ext;
  const step = 140, road = 26;
  const blocks: {x: number; y: number; w: number; h: number; park: boolean}[] = [];
  for (let x = Math.floor(x0 / step) * step; x < x1; x += step) for (let y = Math.floor(y0 / step) * step; y < y1; y += step) {
    const h = Math.abs(Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1;
    if (h < 0.06) continue;
    blocks.push({x: x + road / 2, y: y + road / 2, w: step - road, h: step - road, park: h > 0.9});
  }
  return blocks;
}

const notLaunched = (u: UAV, t: number) => u.state === 'OFFLINE' && !u.terminal && t < u.launch_s;

/** Bounding box of what is in use: stations, launched UAVs, active routes and waiting requests, with room for labels. */
function fleetBox(frame: Frame, W: number, H: number, fs: number, extra: number[][] = []): View | null {
  const live = frame.uavs.filter(u => !notLaunched(u, frame.t) && !u.terminal);
  const pts: number[][] = [...frame.stations.map(s => s.xy), ...live.map(u => u.xy), ...frame.pending.map(r => r.waypoints[0]),
    ...live.filter(u => u.mission).flatMap(u => [u.mission!.start_xy, ...u.mission!.waypoints]), ...extra];
  if (!pts.length) return null;
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  let [x0, y0, x1, y1] = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
  const minSpan = 200;
  if (x1 - x0 < minSpan) {const c = (x0 + x1) / 2; x0 = c - minSpan / 2; x1 = c + minSpan / 2;}
  if (y1 - y0 < minSpan) {const c = (y0 + y1) / 2; y0 = c - minSpan / 2; y1 = c + minSpan / 2;}
  const rowLen = Math.max(0, ...frame.stations.map(s => frame.uavs.filter(u => !u.terminal && Math.hypot(u.xy[0] - s.xy[0], u.xy[1] - s.xy[1]) < 1).length));
  const padL = 8 * fs, padR = 30 + rowLen * Math.max(34, 2.45 * fs) + 1.5 * fs, padT = 3 * fs, padB = 4.5 * fs;
  const mpp = Math.max((x1 - x0) / Math.max(60, W - padL - padR), (y1 - y0) / Math.max(60, H - padT - padB));
  return [x0 - padL * mpp, y0 - padB * mpp, x1 + padR * mpp, y1 + padT * mpp];
}

export function CityMap({frame, selected, onSelect, height = 620, compact, pick, onPick, focus, showTrails = true, visible, controls = true, legend = true,
  initialFit = false, ariaLabel = 'Synthetic city fleet map'}: {frame: Frame; selected?: string | null; onSelect?: (uid: string) => void; height?: number | string;
  compact?: boolean; pick?: number[] | null; onPick?: (xy: number[]) => void; focus?: string[] | null; showTrails?: boolean; visible?: Set<string> | null;
  controls?: boolean; legend?: boolean; initialFit?: boolean; ariaLabel?: string}) {
  const ref = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(900);
  const [Hm, setHm] = useState(typeof height === 'number' ? height : 600);
  useLayoutEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(e => {setW(Math.max(280, Math.floor(e[0].contentRect.width))); if (typeof height !== 'number') setHm(Math.max(280, Math.floor(e[0].contentRect.height)));});
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, [height]);
  const H = typeof height === 'number' ? height : Hm;
  const fs = typeof document !== 'undefined' ? parseFloat(getComputedStyle(document.documentElement).fontSize) || 14 : 14;
  const base = useMemo<View>(() => {
    const e = frame.extent;
    if (e) return [e[0], e[1], e[2], e[3]];
    const pts = [...frame.stations.map(s => s.xy), ...frame.uavs.map(u => u.xy)];
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    return [Math.min(...xs) - 400, Math.min(...ys) - 400, Math.max(...xs) + 400, Math.max(...ys) + 400];
  }, [frame.session, frame.extent?.join(',')]);
  const [view, setView] = useState<View | null>(null);
  const [fitOnce] = useState(initialFit);
  const fitted = useMemo(() => fitOnce ? fleetBox(frame, W, H, fs, pick ? [pick] : []) : null, [frame.session, fitOnce, W, H, pick?.[0], pick?.[1]]);
  const [layers, setLayers] = useState<Layers>({...DEFAULT_LAYERS, trails: showTrails});
  const [layerMenu, setLayerMenu] = useState(false);
  const v = view ?? fitted ?? base;
  const fit = useMemo<View>(() => {
    const [x0, y0, x1, y1] = v;
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    const mpp = Math.max((x1 - x0) / W, (y1 - y0) / H);
    return [cx - mpp * W / 2, cy - mpp * H / 2, cx + mpp * W / 2, cy + mpp * H / 2];
  }, [v, W, H]);
  const mpp = (fit[2] - fit[0]) / W;
  const X = (x: number) => (x - fit[0]) / mpp;
  const Y = (y: number) => H - (y - fit[1]) / mpp;
  const blocks = useMemo(() => cityBlocks([base[0] - 600, base[1] - 600, base[2] + 600, base[3] + 600]), [base]);
  const drag = useRef<{x: number; y: number; v: View; moved: boolean} | null>(null);
  const zoomAt = (mx: number, my: number, kz: number) => setView([mx - (mx - fit[0]) * kz, my - (my - fit[1]) * kz, mx + (fit[2] - mx) * kz, my + (fit[3] - my) * kz]);
  const zoom = (kz: number) => zoomAt((fit[0] + fit[2]) / 2, (fit[1] + fit[3]) / 2, kz);
  const pan = (dx: number, dy: number) => setView([fit[0] + dx * mpp, fit[1] + dy * mpp, fit[2] + dx * mpp, fit[3] + dy * mpp]);
  const fitFleet = () => {const b = fleetBox(frame, W, H, fs, pick ? [pick] : []); if (b) setView(b);};
  const onWheel = (e: React.WheelEvent) => {
    const r = (e.currentTarget as SVGElement).getBoundingClientRect();
    zoomAt(fit[0] + (e.clientX - r.left) * mpp, fit[1] + (H - (e.clientY - r.top)) * mpp, e.deltaY > 0 ? 1.15 : 1 / 1.15);
  };
  const toMetres = (e: React.PointerEvent) => {
    const r = (e.currentTarget as SVGElement).getBoundingClientRect();
    return [fit[0] + (e.clientX - r.left) * mpp, fit[1] + (H - (e.clientY - r.top)) * mpp];
  };
  const scale = (() => {const target = 110 * mpp; return [50, 100, 200, 250, 500, 1000, 2000, 5000].find(o => o >= target) ?? 5000;})();
  const focusSet = focus ? new Set(focus) : null;
  const ground: Record<string, [number, number]> = {};
  const gap = Math.max(34, 2.45 * fs);
  for (const s of frame.stations) {
    const here = frame.uavs.filter(u => !u.terminal && Math.hypot(u.xy[0] - s.xy[0], u.xy[1] - s.xy[1]) < 1 && !notLaunched(u, frame.t));
    here.forEach((u, i) => {ground[u.uid] = [30 + i * (W < 600 ? 26 : gap), 0];});
  }
  const L = layers;
  return (
    <div className={'citymap' + (compact ? ' compact' : '')} ref={ref} style={{height: typeof height === 'number' ? height : '100%'}}>
      <svg width={W} height={H} onWheel={onWheel} role="application" aria-label={ariaLabel + '. Arrow keys pan, plus and minus zoom, F fits the fleet.'} tabIndex={0}
        onKeyDown={e => {
          const s = 60;
          if (e.key === '+' || e.key === '=') zoom(1 / 1.25); else if (e.key === '-') zoom(1.25); else if (e.key === 'f' || e.key === 'F') fitFleet();
          else if (e.key === 'ArrowLeft') pan(-s, 0); else if (e.key === 'ArrowRight') pan(s, 0); else if (e.key === 'ArrowUp') pan(0, s); else if (e.key === 'ArrowDown') pan(0, -s);
          else return;
          e.preventDefault();
        }}
        onPointerDown={e => {drag.current = {x: e.clientX, y: e.clientY, v: fit, moved: false};}}
        onPointerMove={e => {const d = drag.current; if (!d) return; const dx = (e.clientX - d.x) * mpp, dy = (e.clientY - d.y) * mpp;
          if (Math.abs(e.clientX - d.x) + Math.abs(e.clientY - d.y) > 3) {d.moved = true; setView([d.v[0] - dx, d.v[1] + dy, d.v[2] - dx, d.v[3] + dy]);}}}
        onPointerUp={e => {const d = drag.current; drag.current = null; if (d && !d.moved && onPick) onPick(toMetres(e));}}
        onPointerLeave={() => {drag.current = null;}}>
        <rect width={W} height={H} className="map-bg"/>
        <g className="map-city">{blocks.map((b, i) => <rect key={i} x={X(b.x)} y={Y(b.y + b.h)} width={b.w / mpp} height={b.h / mpp} rx={3} className={b.park ? 'park' : 'block'}/>)}</g>
        {L.trails && !compact && Object.entries(frame.trails ?? {}).map(([uid, pts]) => pts.length > 1 && (!visible || visible.has(uid)) &&
          <polyline key={'t' + uid} points={pts.map(p => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(' ')} className={'trail' + (uid === selected ? ' sel' : '')}/>)}
        {L.requests && frame.pending.map(r => {
          const w = r.waypoints[0];
          return <g key={'p' + r.id} className="pending" transform={`translate(${X(w[0])},${Y(w[1])})`}>
            <path d="M0,-9L9,0L0,9L-9,0Z"/>{!compact && L.labels && <text x={13} y={4}>{r.id} · waits {r.max_wait_s - r.waiting_s} s</text>}</g>;
        })}
        {L.routes && frame.uavs.filter(u => u.mission && (!visible || visible.has(u.uid))).map(u => {
          const m = u.mission!;
          const out = [m.start_xy, ...m.waypoints];
          const last = m.waypoints[m.waypoints.length - 1];
          const dim = focusSet && !focusSet.has(u.uid);
          return <g key={'m' + u.uid} className={'mission-route' + (u.uid === selected ? ' sel' : '') + (dim ? ' dim' : '')}>
            <polyline points={out.map(p => `${X(p[0])},${Y(p[1])}`).join(' ')} className="out"/>
            <line x1={X(last[0])} y1={Y(last[1])} x2={X(m.station_xy[0])} y2={Y(m.station_xy[1])} className="back"/>
            <g transform={`translate(${X(last[0])},${Y(last[1])})`}><path d="M0,-8L8,0L0,8L-8,0Z" className="dest"/>{!compact && L.labels && <text x={11} y={-8} className="dest-label">{m.id}</text>}</g>
          </g>;
        })}
        {L.routes && frame.uavs.filter(u => u.rth && (!visible || visible.has(u.uid))).map(u => <line key={'r' + u.uid} x1={X(u.xy[0])} y1={Y(u.xy[1])} x2={X(u.rth!.station_xy[0])} y2={Y(u.rth!.station_xy[1])} className="rth"/>)}
        {frame.stations.map(s => <g key={s.id} transform={`translate(${X(s.xy[0])},${Y(s.xy[1])})`} className="station">
          <rect x={-13} y={-13} width={26} height={26} rx={6}/><path d="M-3,-7L-7,1h5l-2,7 8-10h-5l2-5z" className="bolt"/>
          {L.labels && <text x={-19} y={4} className="st-label" textAnchor="end">{s.id.replace('S-', '')}</text>}
          {!compact && L.labels && <text x={-19} y={4} dy="1.35em" className="st-sub" textAnchor="end">{s.slots.length}/{s.capacity} charging{s.queue.length ? ` · ${s.queue.length} queued` : ''}</text>}
        </g>)}
        {frame.uavs.filter(u => !notLaunched(u, frame.t)).map(u => {
          const c = stateColor(u.state);
          const frac = u.remaining_wh === null ? 0 : Math.max(0, Math.min(1, u.remaining_wh / u.allowance_wh));
          const R = compact ? 8 : 10;
          const a = frac * 2 * Math.PI;
          const arc = frac >= 0.999 ? `M0,${-R - 4}A${R + 4},${R + 4} 0 1 1 -0.01,${-R - 4}` :
            `M0,${-R - 4}A${R + 4},${R + 4} 0 ${a > Math.PI ? 1 : 0} 1 ${((R + 4) * Math.sin(a)).toFixed(2)},${(-(R + 4) * Math.cos(a)).toFixed(2)}`;
          const dim = (focusSet && !focusSet.has(u.uid)) || (visible && !visible.has(u.uid));
          const off = ground[u.uid];
          return <g key={u.uid} className={'uav' + (u.uid === selected ? ' sel' : '') + (u.terminal ? ' gone' : '') + (dim ? ' dim' : '')}
            style={{transform: `translate(${X(u.xy[0]) + (off?.[0] ?? 0)}px,${Y(u.xy[1]) + (off?.[1] ?? 0)}px)`}} onClick={e => {e.stopPropagation(); onSelect?.(u.uid);}}
            onPointerUp={e => e.stopPropagation()} onPointerDown={e => e.stopPropagation()} tabIndex={0} role="button" aria-label={`${u.uid}, ${STATE_LABEL[u.state] ?? u.state}`} aria-pressed={u.uid === selected}
            onKeyDown={e => {if (e.key === 'Enter' || e.key === ' ') {e.preventDefault(); onSelect?.(u.uid);}}}>
            {u.uid === selected && <circle r={R + 10} className="sel-ring"/>}
            <circle r={R + 4} className="ring-bg"/>
            {frac > 0 && <path d={arc} className="ring" stroke={frac < u.reserve_wh / u.allowance_wh ? 'var(--status-critical)' : 'var(--text-primary)'}/>}
            <circle r={R} fill={c} className="body"/>
            <path d={`M${-R * 0.45},${-R * 0.45}L${R * 0.45},${R * 0.45}M${-R * 0.45},${R * 0.45}L${R * 0.45},${-R * 0.45}`} className="glyph"/>
            {u.alerts.some(x => x === 'BELOW_RESERVE' || x.startsWith('RETURNING_ABORT')) && <circle r={4} cx={R} cy={-R} className="alert-dot"/>}
            {L.labels && (off ? <text x={0} y={R + 17} className="uav-label" textAnchor="middle">{u.uid}</text> : <text x={R + 9} y={4} className="uav-label">{u.uid}</text>)}
          </g>;
        })}
        {pick && <g transform={`translate(${X(pick[0])},${Y(pick[1])})`} className="pick"><circle r={13}/><path d="M-6,0H6M0,-6V6"/><text x={17} y={4}>planned waypoint (hypothetical)</text></g>}
        <g transform={`translate(${W - 16 - scale / mpp},${H - 18})`} className="scalebar"><line x1={0} x2={scale / mpp} y1={0} y2={0}/><line x1={0} x2={0} y1={-5} y2={5}/>
          <line x1={scale / mpp} x2={scale / mpp} y1={-5} y2={5}/><text x={scale / mpp / 2} y={-8} textAnchor="middle">{scale} m</text></g>
      </svg>
      {controls && <div className="map-controls" role="toolbar" aria-label="Map view">
        <button className="map-btn" onClick={() => zoom(1 / 1.3)} aria-label="Zoom in" title="Zoom in (+)"><Icon name="plus" size={16}/></button>
        <button className="map-btn" onClick={() => zoom(1.3)} aria-label="Zoom out" title="Zoom out (−)"><Icon name="minus" size={16}/></button>
        <button className="map-btn" onClick={fitFleet} aria-label="Fit to fleet" title="Fit to fleet (F)"><Icon name="fit" size={16}/></button>
        <button className="map-btn" onClick={() => setView(null)} aria-label="Reset map view" title="Reset view" disabled={!view}><Icon name="reset" size={16}/></button>
        {!compact && <div className="layer-wrap"><button className="map-btn" onClick={() => setLayerMenu(!layerMenu)} aria-expanded={layerMenu} aria-label="Map layers" title="Layers"><Icon name="layers" size={16}/></button>
          {layerMenu && <div className="layer-menu" role="group" aria-label="Map layers">
            {([['trails', 'Recorded trails'], ['routes', 'Mission and return routes'], ['requests', 'Waiting requests'], ['labels', 'Labels']] as [keyof Layers, string][]).map(([key, lab]) =>
              <label key={key} className="check"><input type="checkbox" checked={layers[key]} onChange={e => setLayers({...layers, [key]: e.target.checked})}/>{lab}</label>)}
          </div>}</div>}
      </div>}
      {legend && !compact && <div className="map-legend" aria-label="Map legend">
        {['AVAILABLE', 'EN_ROUTE', 'RETURNING', 'CHARGING', 'INSUFFICIENT_HISTORY', 'TELEMETRY_UNAVAILABLE'].map(s => <span key={s}><i style={{background: stateColor(s)}}/>{STATE_LABEL[s]}</span>)}
        <span><svg width="22" height="8" aria-hidden><line x1="0" x2="22" y1="4" y2="4" stroke="var(--text-muted)" strokeWidth="2"/></svg>Replayed trail</span>
        <span><svg width="22" height="8" aria-hidden><line x1="0" x2="22" y1="4" y2="4" stroke="var(--accent)" strokeWidth="2" strokeDasharray="6 4"/></svg>Planned route (hypothetical)</span>
        <span><svg width="14" height="14" aria-hidden><path d="M7,1L13,7L7,13L1,7Z" fill="none" stroke="var(--status-warning)" strokeWidth="1.6"/></svg>Waiting request</span>
        <span><svg width="14" height="14" aria-hidden><circle cx="7" cy="7" r="5.5" fill="none" stroke="var(--text-primary)" strokeWidth="2"/></svg>Ring = simulated allowance left</span>
      </div>}
    </div>
  );
}
