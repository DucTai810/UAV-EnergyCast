import {useLayoutEffect, useMemo, useRef, useState} from 'react';
import type {ReactNode} from 'react';

/* Charts of the redesigned interface. One y-axis per chart; identity is carried by a legend (and direct labels for at most four series);
   observed history, forecasts and matured truth differ in mark type (solid neutral line / coloured lines / hollow dots), not only in colour. */

export type Pt = [number, number | null];
export type Series = {id: string; label: string; color: string; points: Pt[]; dash?: string; width?: number; dots?: boolean; muted?: boolean; nolabel?: boolean};
export type Band = {lower: Pt[]; upper: Pt[]; color: string; label: string};

export function niceTicks(lo: number, hi: number, n = 5): number[] {
  if (!isFinite(lo) || !isFinite(hi)) return [];
  if (hi - lo < 1e-12) {hi = lo + 1;}
  const raw = (hi - lo) / n;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(s => s * mag).find(s => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}
const axisFmt = (ticks: number[]) => {
  const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : 1;
  let dec = 0;
  while (dec < 4 && Math.abs(step * 10 ** dec - Math.round(step * 10 ** dec)) > 1e-6 * 10 ** dec) dec++;
  return (v: number) => Math.abs(v) >= 1000 && step >= 100 ? `${+(v / 1000).toFixed(1)}k` : v.toFixed(dec);
};
export const fmtVal = (v: number) => Math.abs(v) >= 1000 ? v.toFixed(0) : Math.abs(v) >= 100 ? v.toFixed(1) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toPrecision(3);

export function useWidth(min = 220) {
  const ref = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(600);
  useLayoutEffect(() => {
    if (!ref.current) return;
    // never wider than the container (narrow phones): the minimum applies only down to 200 px
    const ro = new ResizeObserver(e => setW(Math.max(Math.min(min, 200), Math.floor(e[0].contentRect.width))));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

const rootFont = () => typeof document !== 'undefined' ? parseFloat(getComputedStyle(document.documentElement).fontSize) || 14 : 14;

/** Line chart with an optional history/forecast boundary, interval band, reference lines, crossing marks, direct labels and a crosshair.
 *  Pass hoverX/onHoverX to link the crosshair across several charts (AI Forecasting Lab, Energy & Range Intelligence). */
export function LineChart(props: {series: Series[]; band?: Band | null; height?: number; xLabel: string; yLabel: string; unit?: string;
  vlines?: {x: number; label: string; tone?: string; at?: 'top' | 'bottom'}[]; hlines?: {y: number; label: string; place?: 'left-above' | 'right-below'}[]; marks?: {x: number; y: number; color: string; label?: string; shape?: 'circle' | 'diamond'; labelPos?: 'above' | 'below-right' | 'above-left'}[];
  xDomain?: [number, number]; yDomain?: [number, number]; directLabels?: boolean; shadeFrom?: number; title?: string; note?: ReactNode;
  hoverX?: number | null; onHoverX?: (x: number | null) => void; focusX?: number | null; regionLabels?: [string, string]; xStep?: number; ariaLabel?: string}) {
  const [ref, width] = useWidth();
  const fsPx = rootFont();
  const k = fsPx / 14;
  const labelPx = fsPx * 0.8;
  const W = width;
  const labelled = props.series.filter(s => !s.muted && !s.nolabel && !s.dots);
  const needR = Math.max(0, ...labelled.map(s => s.label.length)) * 0.56 * labelPx + 16 * k;
  const direct = props.directLabels !== false && labelled.length > 0 && labelled.length <= 4 && needR <= 0.3 * W;
  const H = props.height ?? 250;
  const m = {l: Math.round(56 * k), r: direct ? Math.round(needR) : Math.round(16 * k), t: Math.round((props.regionLabels ? 24 : 12) * k), b: Math.round(44 * k)};
  const [localHover, setLocalHover] = useState<number | null>(null);
  const linked = props.onHoverX !== undefined;
  const hover = linked ? props.hoverX ?? null : localHover;
  const setHover = (x: number | null) => linked ? props.onHoverX!(x) : setLocalHover(x);
  const all = useMemo(() => {
    const xs: number[] = [], ys: number[] = [];
    for (const s of props.series) for (const [x, y] of s.points) {xs.push(x); if (y !== null && isFinite(y)) ys.push(y);}
    if (props.band) for (const [, y] of [...props.band.lower, ...props.band.upper]) if (y !== null && isFinite(y)) ys.push(y);
    for (const h of props.hlines ?? []) if (isFinite(h.y)) ys.push(h.y);
    return {xs, ys};
  }, [props.series, props.band, props.hlines]);
  const x0 = props.xDomain?.[0] ?? Math.min(...all.xs), x1 = props.xDomain?.[1] ?? Math.max(...all.xs);
  let y0 = props.yDomain?.[0] ?? Math.min(0, ...all.ys), y1 = props.yDomain?.[1] ?? Math.max(...all.ys);
  if (!isFinite(y0)) y0 = 0;
  if (!isFinite(y1) || y1 <= y0) y1 = y0 + 1;
  if (!props.yDomain) {const pad = (y1 - y0) * 0.06; y1 += pad; if (y0 < 0) y0 -= pad;}
  const sx = (x: number) => m.l + (x - x0) / (x1 - x0 || 1) * (W - m.l - m.r);
  const sy = (y: number) => H - m.b - (y - y0) / (y1 - y0) * (H - m.t - m.b);
  const path = (pts: Pt[]) => {
    let d = '', pen = false;
    for (const [x, y] of pts) {
      if (y === null || !isFinite(y)) {pen = false; continue;}
      d += `${pen ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`;
      pen = true;
    }
    return d;
  };
  const xt = niceTicks(x0, x1, Math.max(3, Math.floor((W - m.l - m.r) / (90 * k))));
  const yt = niceTicks(y0, y1, Math.max(3, Math.floor(H / 64)));
  const xf = axisFmt(xt), yf = axisFmt(yt);
  const xLabelW = props.xLabel.length * 0.52 * fsPx * 0.85;
  const xLabelX = Math.min(Math.max((m.l + W - m.r) / 2, xLabelW / 2 + 2), W - xLabelW / 2 - 2);
  const bandPath = props.band ? (() => {
    const up = props.band.upper.filter(p => p[1] !== null), lo = props.band.lower.filter(p => p[1] !== null).slice().reverse();
    if (!up.length) return '';
    return 'M' + up.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y as number).toFixed(1)}`).join('L') + 'L' + lo.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y as number).toFixed(1)}`).join('L') + 'Z';
  })() : '';
  const labels = !direct ? [] : (() => {
    const L = labelled.map(s => {
      const last = [...s.points].reverse().find(p => p[1] !== null && isFinite(p[1] as number));
      return last ? {id: s.id, label: s.label, color: s.color, y: sy(last[1] as number), x: sx(last[0])} : null;
    }).filter(Boolean) as {id: string; label: string; color: string; y: number; x: number}[];
    L.sort((a, b) => a.y - b.y);
    const step = 1.2 * labelPx;
    for (let i = 1; i < L.length; i++) if (L[i].y - L[i - 1].y < step) L[i].y = L[i - 1].y + step;
    const over = L.length ? L[L.length - 1].y - (H - m.b) : 0;
    if (over > 0) for (const l of L) l.y -= over;
    return L;
  })();
  const step = props.xStep ?? 1;
  const onMove = (e: React.PointerEvent<SVGRectElement>) => {
    const r = (e.target as SVGRectElement).getBoundingClientRect();
    const x = x0 + (e.clientX - r.left) / r.width * (x1 - x0);
    setHover(Math.round(x / step) * step);
  };
  const hoverRows = hover === null ? [] : props.series.map(s => {
    let best: Pt | null = null;
    for (const p of s.points) if (p[1] !== null && (best === null || Math.abs(p[0] - hover) < Math.abs(best[0] - hover))) best = p;
    return best && Math.abs(best[0] - hover) <= step * 1.01 ? {s, v: best[1] as number} : null;
  }).filter(Boolean) as {s: Series; v: number}[];
  const tipLeft = hover === null ? 0 : sx(hover) + 14 + 200 > W ? Math.max(0, sx(hover) - 214) : sx(hover) + 14;
  return (
    <figure className="chart" ref={ref}>
      {props.title && <figcaption className="chart-title">{props.title}</figcaption>}
      <svg width={W} height={H} role="img" aria-label={props.ariaLabel ?? `${props.title ?? props.yLabel} chart`}>
        {props.shadeFrom !== undefined && <rect x={sx(props.shadeFrom)} y={m.t} width={Math.max(0, W - m.r - sx(props.shadeFrom))} height={H - m.t - m.b} className="forecast-shade"/>}
        {props.regionLabels && props.shadeFrom !== undefined && <>
          {sx(props.shadeFrom) - m.l > 60 && <text x={sx(props.shadeFrom) - 6} y={m.t - 8} className="region-label" textAnchor="end">{props.regionLabels[0]}</text>}
          <text x={sx(props.shadeFrom) + 6} y={m.t - 8} className="region-label">{props.regionLabels[1]}</text></>}
        {yt.map(v => <g key={'y' + v}><line x1={m.l} x2={W - m.r} y1={sy(v)} y2={sy(v)} className="grid"/><text x={m.l - Math.round(8 * k)} y={sy(v) + 4 * k} className="tick" textAnchor="end">{yf(v)}</text></g>)}
        {xt.map(v => <g key={'x' + v}><line x1={sx(v)} x2={sx(v)} y1={H - m.b} y2={H - m.b + 5} className="axis"/><text x={sx(v)} y={H - m.b + Math.round(18 * k)} className="tick" textAnchor="middle">{xf(v)}</text></g>)}
        <line x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} className="axis"/>
        <text x={xLabelX} y={H - 6} className="axis-label" textAnchor="middle">{props.xLabel}</text>
        <text transform={`translate(${Math.round(14 * k)},${(m.t + H - m.b) / 2}) rotate(-90)`} className="axis-label" textAnchor="middle">{props.yLabel}</text>
        {props.focusX !== undefined && props.focusX !== null && props.focusX >= x0 && props.focusX <= x1 &&
          <g><line x1={sx(props.focusX)} x2={sx(props.focusX)} y1={m.t} y2={H - m.b} className="focus-line"/><text x={sx(props.focusX) - 4} y={H - m.b - 6} className="ref-label" textAnchor="end">{props.focusX} s</text></g>}
        {bandPath && <path d={bandPath} fill={props.band!.color} className="band"/>}
        {(props.hlines ?? []).map(h => <g key={'h' + h.label}><line x1={m.l} x2={W - m.r} y1={sy(h.y)} y2={sy(h.y)} className="ref-line"/>{h.place === 'right-below' ? <text x={W - m.r - 6} y={sy(h.y) + Math.round(18 * k)} className="ref-label strong" textAnchor="end">{h.label}</text> :
          <text x={m.l + 6} y={sy(h.y) - 6} className="ref-label strong">{h.label}</text>}</g>)}
        {(props.vlines ?? []).map(v => <g key={'v' + v.label}><line x1={sx(v.x)} x2={sx(v.x)} y1={m.t} y2={H - m.b} className={'vline ' + (v.tone ?? '')}/>{v.label && <text x={sx(v.x) + 5} y={v.at === 'bottom' ? H - m.b - 6 : m.t + 12 * k} className="ref-label">{v.label}</text>}</g>)}
        {props.series.map(s => s.dots ?
          <g key={s.id} className="series-dots">{s.points.filter(p => p[1] !== null).map(([x, y]) => <circle key={x} cx={sx(x)} cy={sy(y as number)} r={3} stroke={s.color} className="truth-dot"/>)}</g> :
          <path key={s.id} d={path(s.points)} fill="none" stroke={s.color} strokeWidth={s.width ?? 2} strokeDasharray={s.dash} strokeLinejoin="round" strokeLinecap="round" opacity={s.muted ? 0.45 : 1} className="series"/>)}
        {(props.marks ?? []).map((mk, i) => <g key={'k' + i} transform={`translate(${sx(mk.x)},${sy(mk.y)})`} className="mark">
          {mk.shape === 'diamond' ? <path d="M0,-7L7,0L0,7L-7,0Z" fill="var(--surface-1)" stroke={mk.color} strokeWidth={2.2}/> : <circle r={5.5} fill="var(--surface-1)" stroke={mk.color} strokeWidth={2.4}/>}
          {mk.label && (mk.labelPos === 'below-right' ? <text x={Math.round(10 * k)} y={Math.round(20 * k)} className="mark-label" textAnchor="start">{mk.label}</text> :
            mk.labelPos === 'above-left' ? <text x={-Math.round(10 * k)} y={-Math.round(10 * k)} className="mark-label" textAnchor="end">{mk.label}</text> :
            <text y={-11} className="mark-label" textAnchor="middle">{mk.label}</text>)}</g>)}
        {labels.map(l => <g key={'l' + l.id}><line x1={l.x + 3} x2={W - m.r + 6} y1={l.y} y2={l.y} stroke={l.color} strokeWidth={1} opacity={0.5}/><circle cx={W - m.r + 9} cy={l.y} r={3} fill={l.color}/><text x={W - m.r + 16} y={l.y + 4 * k} className="direct-label">{l.label}</text></g>)}
        {hover !== null && hover >= x0 && hover <= x1 && <>
          <line x1={sx(hover)} x2={sx(hover)} y1={m.t} y2={H - m.b} className="crosshair"/>
          {hoverRows.map(r => <circle key={'hc' + r.s.id} cx={sx(hover)} cy={sy(r.v)} r={3.5} fill={r.s.color} stroke="var(--surface-1)" strokeWidth={2}/>)}</>}
        <rect x={m.l} y={m.t} width={Math.max(0, W - m.l - m.r)} height={H - m.t - m.b} fill="transparent" onPointerMove={onMove} onPointerLeave={() => setHover(null)}/>
      </svg>
      {hover !== null && hoverRows.length > 0 && <div className="tooltip" style={{left: tipLeft}} role="tooltip">
        <b>{props.xLabel.split(' (')[0]}: {hover}{/\(s\)/.test(props.xLabel) ? ' s' : ''}</b>
        {hoverRows.map(r => <div key={r.s.id}><i style={{background: r.s.color}} className={r.s.dots ? 'hollow' : ''}/>{r.s.label}<span>{fmtVal(r.v)}{props.unit ? ' ' + props.unit : ''}</span></div>)}
      </div>}
      {props.note && <p className="chart-note">{props.note}</p>}
    </figure>
  );
}

export type LegendItem = {label: string; color: string; dash?: boolean; dots?: boolean; band?: boolean; line?: 'thin'};
export function Legend({items, label = 'Legend'}: {items: LegendItem[]; label?: string}) {
  return <div className="legend" role="list" aria-label={label}>{items.map(i => <span key={i.label} role="listitem">
    <svg width="28" height="12" aria-hidden>{i.band ? <rect x="0" y="2" width="28" height="8" fill={i.color} opacity=".22"/> : i.dots ?
      <g fill="none" stroke={i.color} strokeWidth="1.6"><circle cx="5" cy="6" r="2.8"/><circle cx="14" cy="6" r="2.8"/><circle cx="23" cy="6" r="2.8"/></g> :
      <line x1="0" x2="28" y1="6" y2="6" stroke={i.color} strokeWidth={i.line === 'thin' ? 1.6 : 2.4} strokeDasharray={i.dash ? '5 4' : undefined}/>}</svg>{i.label}</span>)}</div>;
}

/** Horizontal bars on one axis (one measure per chart). */
export function DotBars(props: {rows: {label: string; value: number | null; color?: string; note?: string; highlight?: boolean}[]; unit: string; max?: number; title: string; digits?: number}) {
  const vals = props.rows.map(r => r.value ?? 0);
  const mx = props.max ?? Math.max(1e-9, ...vals) * 1.08;
  return <figure className="dotbars"><figcaption className="chart-title">{props.title}</figcaption>
    {props.rows.map(r => <div className={'dotbar' + (r.highlight ? ' hl' : '')} key={r.label}>
      <span className="dl">{r.label}</span>
      <span className="track"><span className="fill" style={{width: `${Math.max(0, (r.value ?? 0) / mx * 100)}%`, background: r.color ?? 'var(--series-1)'}}/></span>
      <span className="dv">{r.value === null ? '—' : r.value.toFixed(props.digits ?? 3)}{props.unit}</span>
    </div>)}
  </figure>;
}

/** Paired differences with 95% confidence intervals per fold; zero marked; negative favours the candidate. */
export function ForestPlot({rows, unit, title, xLabel, note}: {rows: {label: string; group?: string; d: number; lo: number; hi: number; n?: number; color?: string}[];
  unit: string; title: string; xLabel: string; note?: ReactNode}) {
  const [ref, W] = useWidth(280);
  const fsPx = rootFont();
  const k = fsPx / 14;
  const rowH = Math.round(30 * k);
  const left = Math.round(Math.min(220 * k, W * 0.36)), right = Math.round(16 * k), top = Math.round(8 * k), bot = Math.round(46 * k);
  const H = top + rows.length * rowH + bot;
  const lo = Math.min(0, ...rows.map(r => r.lo)), hi = Math.max(0, ...rows.map(r => r.hi));
  const pad = (hi - lo) * 0.06;
  const ticks = niceTicks(lo - pad, hi + pad, Math.max(3, Math.floor((W - left - right) / (80 * k))));
  const x0 = Math.min(lo - pad, ticks[0]), x1 = Math.max(hi + pad, ticks[ticks.length - 1]);
  const sx = (x: number) => left + (x - x0) / (x1 - x0) * (W - left - right);
  const [hover, setHover] = useState<number | null>(null);
  return <figure className="chart forest" ref={ref}>
    <figcaption className="chart-title">{title}</figcaption>
    <svg width={W} height={H} role="img" aria-label={title}>
      {ticks.map(t => <g key={t}><line x1={sx(t)} x2={sx(t)} y1={top} y2={H - bot} className="grid"/><text x={sx(t)} y={H - bot + 18 * k} className="tick" textAnchor="middle">{t}</text></g>)}
      <line x1={sx(0)} x2={sx(0)} y1={top} y2={H - bot} className="zero-line"/>
      <text x={(left + W - right) / 2} y={H - 6} className="axis-label" textAnchor="middle">{xLabel}</text>
      {rows.map((r, i) => {
        const y = top + i * rowH + rowH / 2;
        const newGroup = r.group && (i === 0 || rows[i - 1].group !== r.group);
        return <g key={r.label} onPointerEnter={() => setHover(i)} onPointerLeave={() => setHover(null)} className={hover === i ? 'hov' : ''}>
          {newGroup && i > 0 && <line x1={8} x2={W - right} y1={y - rowH / 2} y2={y - rowH / 2} className="axis"/>}
          <rect x={0} y={y - rowH / 2} width={W} height={rowH} fill="transparent"/>
          <text x={left - 10} y={y + 4 * k} className="forest-label" textAnchor="end">{r.label}</text>
          <line x1={sx(r.lo)} x2={sx(r.hi)} y1={y} y2={y} stroke={r.color ?? 'var(--series-1)'} strokeWidth={2.4} strokeLinecap="round"/>
          <line x1={sx(r.lo)} x2={sx(r.lo)} y1={y - 5} y2={y + 5} stroke={r.color ?? 'var(--series-1)'} strokeWidth={2}/>
          <line x1={sx(r.hi)} x2={sx(r.hi)} y1={y - 5} y2={y + 5} stroke={r.color ?? 'var(--series-1)'} strokeWidth={2}/>
          <rect x={sx(r.d) - 5} y={y - 5} width={10} height={10} rx={2} fill={r.color ?? 'var(--series-1)'} stroke="var(--surface-1)" strokeWidth={1.5}/>
        </g>;
      })}
    </svg>
    {hover !== null && <div className="tooltip" style={{left: Math.min(W - 230, Math.max(0, sx(rows[hover].d) + 12)), top: top + hover * rowH + rowH}} role="tooltip">
      <b>{rows[hover].label}</b><div>Difference<span>{rows[hover].d.toFixed(1)} {unit}</span></div><div>95% CI<span>[{rows[hover].lo.toFixed(1)}, {rows[hover].hi.toFixed(1)}]</span></div>
      {rows[hover].n !== undefined && <div>Test flights<span>{rows[hover].n}</span></div>}</div>}
    {note && <p className="chart-note">{note}</p>}
  </figure>;
}

export function Sparkline({values, height = 48, color = 'var(--series-1)', limit, label}: {values: number[]; height?: number; color?: string; limit?: number; label?: string}) {
  const [ref, w] = useWidth(120);
  const mx = Math.max(limit ?? 0, ...values, 1e-9);
  const d = values.map((v, i) => `${i ? 'L' : 'M'}${(i / Math.max(1, values.length - 1) * (w - 4) + 2).toFixed(1)},${(height - 3 - v / mx * (height - 8)).toFixed(1)}`).join('');
  return <div ref={ref} className="spark"><svg width={w} height={height} role="img" aria-label={label ?? 'sparkline'}>{limit !== undefined && <line x1="0" x2={w} y1={height - 3 - limit / mx * (height - 8)} y2={height - 3 - limit / mx * (height - 8)} className="ref-line"/>}<path d={d} fill="none" stroke={color} strokeWidth="2"/></svg></div>;
}
