import {useLayoutEffect, useMemo, useRef, useState} from 'react';
import type {Frame} from './api';
import {STATE_LABEL, STATE_TONE} from './api';

const TONE_COLOR: Record<string, string> = {good: 'var(--status-good)', accent: 'var(--series-1)', warning: 'var(--status-warning)', serious: 'var(--status-serious)',
  critical: 'var(--status-critical)', info: 'var(--text-secondary)', muted: 'var(--text-muted)'};
export const stateColor = (s: string) => TONE_COLOR[STATE_TONE[s] ?? 'muted'];

type View = [number, number, number, number];

/** Deterministic synthetic city backdrop in metre coordinates (schematic; not a real place). */
function cityBlocks(ext: View) {
  const [x0, y0, x1, y1] = ext;
  const step = 140, road = 26;
  const blocks: {x: number; y: number; w: number; h: number; park: boolean}[] = [];
  let i = 0;
  for (let x = Math.floor(x0 / step) * step; x < x1; x += step) for (let y = Math.floor(y0 / step) * step; y < y1; y += step) {
    i++;
    const h = Math.abs(Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1;
    if (h < 0.06) continue;
    blocks.push({x: x + road / 2, y: y + road / 2, w: step - road, h: step - road, park: h > 0.9});
  }
  return blocks;
}

export function CityMap({frame, selected, onSelect, height = 620, compact, pick, onPick, focus, showTrails = true}: {frame: Frame; selected?: string | null;
  onSelect?: (uid: string) => void; height?: number; compact?: boolean; pick?: number[] | null; onPick?: (xy: number[]) => void; focus?: string[] | null; showTrails?: boolean}) {
  const ref = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(900);
  useLayoutEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(e => setW(Math.max(300, e[0].contentRect.width)));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  const H = height;
  const base = useMemo<View>(() => {
    const e = frame.extent;
    if (e) return [e[0], e[1], e[2], e[3]];
    const pts = [...frame.stations.map(s => s.xy), ...frame.uavs.map(u => u.xy)];
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    return [Math.min(...xs) - 400, Math.min(...ys) - 400, Math.max(...xs) + 400, Math.max(...ys) + 400];
  }, [frame.session, frame.extent?.join(',')]);
  const [view, setView] = useState<View | null>(null);
  // presentation mode: start from the area in use (stations, launched UAVs, active routes, waiting requests) instead of the whole
  // synthetic city, with room for station labels (left), grounded-UAV rows (right) and the legend (bottom); positions are unchanged
  const presentMode = typeof document !== 'undefined' && document.documentElement.classList.contains('present');
  const fs0 = typeof document !== 'undefined' ? parseFloat(getComputedStyle(document.documentElement).fontSize) || 14 : 14;
  const fitted = useMemo<View | null>(() => {
    if (!presentMode || compact) return null;
    const live = frame.uavs.filter(u => !(u.state === 'OFFLINE' && !u.terminal && frame.t < u.launch_s) && !u.terminal);
    const pts: [number, number][] = [...frame.stations.map(s => s.xy), ...live.map(u => u.xy), ...frame.pending.map(r => r.waypoints[0]),
      ...live.filter(u => u.mission).flatMap(u => [u.mission!.start_xy, ...u.mission!.waypoints])] as [number, number][];
    if (!pts.length) return null;
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    let [x0, y0, x1, y1] = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
    const minSpan = 160;
    if (x1 - x0 < minSpan) {const c = (x0 + x1) / 2; x0 = c - minSpan / 2; x1 = c + minSpan / 2;}
    if (y1 - y0 < minSpan) {const c = (y0 + y1) / 2; y0 = c - minSpan / 2; y1 = c + minSpan / 2;}
    const rowLen = Math.max(0, ...frame.stations.map(s => frame.uavs.filter(u => !u.terminal && Math.hypot(u.xy[0] - s.xy[0], u.xy[1] - s.xy[1]) < 1).length));
    const padL = 9 * fs0, padR = 30 + rowLen * Math.max(34, 2.45 * fs0) + 1.5 * fs0, padT = 2.5 * fs0, padB = 7 * fs0;
    const mppF = Math.max((x1 - x0) / Math.max(50, W - padL - padR), (y1 - y0) / Math.max(50, H - padT - padB));
    return [x0 - padL * mppF, y0 - padB * mppF, x1 + padR * mppF, y1 + padT * mppF];
  }, [frame.session, presentMode, compact, W, H]);
  const v = view ?? fitted ?? base;
  // keep the aspect ratio of the container (metres per pixel identical on both axes)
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
  const drag = useRef<{x: number; y: number; v: View} | null>(null);
  const onWheel = (e: React.WheelEvent) => {
    const r = (e.currentTarget as SVGElement).getBoundingClientRect();
    const mx = fit[0] + (e.clientX - r.left) * mpp, my = fit[1] + (H - (e.clientY - r.top)) * mpp;
    const k = e.deltaY > 0 ? 1.15 : 1 / 1.15;
    setView([mx - (mx - fit[0]) * k, my - (my - fit[1]) * k, mx + (fit[2] - mx) * k, my + (fit[3] - my) * k]);
  };
  const toMetres = (e: React.MouseEvent) => {
    const r = (e.currentTarget as SVGElement).getBoundingClientRect();
    return [fit[0] + (e.clientX - r.left) * mpp, fit[1] + (H - (e.clientY - r.top)) * mpp];
  };
  const scale = (() => {
    const target = 120 * mpp;
    const opts = [50, 100, 200, 250, 500, 1000, 2000];
    return opts.find(o => o >= target) ?? 2000;
  })();
  const focusSet = focus ? new Set(focus) : null;
  // UAVs on the ground at a station are drawn in a row beside it (display offset in pixels only; documented in the map note)
  const ground: Record<string, [number, number]> = {};
  const fsPx = parseFloat(getComputedStyle(document.documentElement).fontSize) || 14;
  const gap = Math.max(34, 2.45 * fsPx);   // label spacing grows with the UI text size
  for (const s of frame.stations) {
    const here = frame.uavs.filter(u => !u.terminal && Math.hypot(u.xy[0] - s.xy[0], u.xy[1] - s.xy[1]) < 1 && !(u.state === 'OFFLINE' && frame.t < u.launch_s));
    here.forEach((u, i) => {ground[u.uid] = [30 + i * (W < 600 ? 26 : gap), 0];});
  }
  return (
    <div className="citymap" ref={ref} style={{height: H}}>
      <svg width={W} height={H} onWheel={onWheel} role="application" aria-label="Synthetic city fleet map"
        onMouseDown={e => {drag.current = {x: e.clientX, y: e.clientY, v: fit};}}
        onMouseMove={e => {if (!drag.current) return; const d = drag.current; const dx = (e.clientX - d.x) * mpp, dy = (e.clientY - d.y) * mpp;
          if (Math.abs(e.clientX - d.x) + Math.abs(e.clientY - d.y) > 3) setView([d.v[0] - dx, d.v[1] + dy, d.v[2] - dx, d.v[3] + dy]);}}
        onMouseUp={e => {const d = drag.current; drag.current = null; if (d && Math.abs(e.clientX - d.x) + Math.abs(e.clientY - d.y) <= 3 && onPick) onPick(toMetres(e));}}
        onMouseLeave={() => {drag.current = null;}}>
        <rect width={W} height={H} className="map-bg"/>
        <g className="map-city">{blocks.map((b, i) => <rect key={i} x={X(b.x)} y={Y(b.y + b.h)} width={b.w / mpp} height={b.h / mpp} rx={3} className={b.park ? 'park' : 'block'}/>)}</g>
        {showTrails && !compact && Object.entries(frame.trails ?? {}).map(([uid, pts]) => pts.length > 1 &&
          <polyline key={'t' + uid} points={pts.map(p => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(' ')} className={'trail' + (uid === selected ? ' sel' : '')}/>)}
        {frame.pending.map(r => {
          const w = r.waypoints[0];
          return <g key={'p' + r.id} className="pending" transform={`translate(${X(w[0])},${Y(w[1])})`}>
            <path d="M0,-9L9,0L0,9L-9,0Z"/>{!compact && <text x={12} y={4}>{r.id} · {r.max_wait_s - r.waiting_s}s</text>}</g>;
        })}
        {frame.uavs.filter(u => u.mission).map(u => {
          const m = u.mission!;
          const out = [m.start_xy, ...m.waypoints];
          const last = m.waypoints[m.waypoints.length - 1];
          const dim = focusSet && !focusSet.has(u.uid);
          return <g key={'m' + u.uid} className={'mission-route' + (u.uid === selected ? ' sel' : '') + (dim ? ' dim' : '')}>
            <polyline points={out.map(p => `${X(p[0])},${Y(p[1])}`).join(' ')} className="out"/>
            <line x1={X(last[0])} y1={Y(last[1])} x2={X(m.station_xy[0])} y2={Y(m.station_xy[1])} className="back"/>
            <g transform={`translate(${X(last[0])},${Y(last[1])})`}><path d="M0,-8L8,0L0,8L-8,0Z" className="dest"/>{!compact && <text x={11} y={-8} className="dest-label">{m.id}</text>}</g>
          </g>;
        })}
        {frame.uavs.filter(u => u.rth).map(u => <line key={'r' + u.uid} x1={X(u.xy[0])} y1={Y(u.xy[1])} x2={X(u.rth!.station_xy[0])} y2={Y(u.rth!.station_xy[1])} className="rth"/>)}
        {frame.stations.map(s => <g key={s.id} transform={`translate(${X(s.xy[0])},${Y(s.xy[1])})`} className="station">
          <rect x={-13} y={-13} width={26} height={26} rx={6}/><path d="M-3,-7L-7,1h5l-2,7 8-10h-5l2-5z" className="bolt"/>
          <text x={-19} y={4} className="st-label" textAnchor="end">{s.id.replace('S-', '')}</text>
          {/* charging occupancy under the station name, on the side away from the row of grounded UAVs (which extends to the right) */}
          {!compact && <text x={-19} y={4} dy="1.35em" className="st-sub" textAnchor="end">{s.slots.length}/{s.capacity} charging{s.queue.length ? ` · ${s.queue.length} queued` : ''}</text>}
        </g>)}
        {frame.uavs.filter(u => !(u.state === 'OFFLINE' && !u.terminal && frame.t < u.launch_s)).map(u => {
          const c = stateColor(u.state);
          const frac = u.remaining_wh === null ? 0 : Math.max(0, Math.min(1, u.remaining_wh / u.allowance_wh));
          const R = compact ? 8 : 11;
          const a = frac * 2 * Math.PI;
          const arc = frac >= 0.999 ? `M0,${-R - 4}A${R + 4},${R + 4} 0 1 1 -0.01,${-R - 4}` :
            `M0,${-R - 4}A${R + 4},${R + 4} 0 ${a > Math.PI ? 1 : 0} 1 ${((R + 4) * Math.sin(a)).toFixed(2)},${(-(R + 4) * Math.cos(a)).toFixed(2)}`;
          const dim = focusSet && !focusSet.has(u.uid);
          const off = ground[u.uid];
          return <g key={u.uid} className={'uav' + (u.uid === selected ? ' sel' : '') + (u.terminal ? ' gone' : '') + (dim ? ' dim' : '')}
            style={{transform: `translate(${X(u.xy[0]) + (off?.[0] ?? 0)}px,${Y(u.xy[1]) + (off?.[1] ?? 0)}px)`}} onClick={e => {e.stopPropagation(); onSelect?.(u.uid);}}
            onMouseUp={e => e.stopPropagation()} tabIndex={0} role="button" aria-label={`${u.uid} ${STATE_LABEL[u.state] ?? u.state}`}
            onKeyDown={e => {if (e.key === 'Enter') onSelect?.(u.uid);}}>
            {u.uid === selected && <circle r={R + 10} className="sel-ring"/>}
            <circle r={R + 4} className="ring-bg"/>
            {frac > 0 && <path d={arc} className="ring" stroke={frac < u.reserve_wh / u.allowance_wh ? 'var(--status-critical)' : 'var(--text-primary)'}/>}
            <circle r={R} fill={c} className="body"/>
            {u.alerts.some(x => x === 'BELOW_RESERVE' || x.startsWith('RETURNING_ABORT')) && <circle r={4} cx={R} cy={-R} className="alert-dot"/>}
            {off ? <text x={0} y={R + 17} className="uav-label" textAnchor="middle">{u.uid}</text> : <text x={R + 9} y={4} className="uav-label">{u.uid}</text>}
          </g>;
        })}
        {pick && <g transform={`translate(${X(pick[0])},${Y(pick[1])})`} className="pick"><circle r={13}/><path d="M-6,0H6M0,-6V6"/><text x={16} y={4}>planned waypoint</text></g>}
        <g transform={`translate(${W - 16 - scale / mpp},${H - 18})`} className="scalebar"><line x1={0} x2={scale / mpp} y1={0} y2={0}/><line x1={0} x2={0} y1={-5} y2={5}/>
          <line x1={scale / mpp} x2={scale / mpp} y1={-5} y2={5}/><text x={scale / mpp / 2} y={-8} textAnchor="middle">{scale} m</text></g>
      </svg>
      {!compact && !presentMode && <div className="map-note">Synthetic city layout · schematic coordinates (m) · positions simulated each second from recorded ground speed; marker motion animated between updates; UAVs on the ground are drawn beside their station</div>}
      {!compact && <div className="map-legend">
        {['AVAILABLE', 'EN_ROUTE', 'RETURNING', 'CHARGING', 'INSUFFICIENT_HISTORY', 'TELEMETRY_UNAVAILABLE'].map(s => <span key={s}><i style={{background: stateColor(s)}}/>{STATE_LABEL[s]}</span>)}
        <span><svg width="14" height="14"><path d="M7,1L13,7L7,13L1,7Z" fill="none" stroke="var(--text-secondary)" strokeWidth="1.6"/></svg>Waiting request</span>
        <span><svg width="22" height="8"><line x1="0" x2="22" y1="4" y2="4" stroke="var(--text-secondary)" strokeWidth="1.6" strokeDasharray="4 3"/></svg>Return route</span>
        <span><svg width="14" height="14"><circle cx="7" cy="7" r="6" fill="none" stroke="var(--text-primary)" strokeWidth="2"/></svg>Ring = allowance left</span>
      </div>}
      {view && <button className="map-reset" onClick={() => setView(null)}>Reset view</button>}
    </div>
  );
}
