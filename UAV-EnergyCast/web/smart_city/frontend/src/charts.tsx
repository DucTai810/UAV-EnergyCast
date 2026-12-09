import {useLayoutEffect, useMemo, useRef, useState} from 'react';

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
  const dec = Math.min(4, Math.max(0, Math.ceil(-Math.log10(step) - 1e-9)));
  return (v: number) => Math.abs(v) >= 1000 && step >= 100 ? `${+(v / 1000).toFixed(1)}k` : v.toFixed(dec);
};
const fmtTick = (v: number) => Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(v % 1000 === 0 ? 0 : 1)}k` : Math.abs(v) < 0.1 && v !== 0 ? v.toPrecision(2) : `${+v.toFixed(2)}`;

function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(600);
  useLayoutEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(e => setW(Math.max(220, e[0].contentRect.width)));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

/** Line chart with one y-axis, a history/forecast boundary, optional interval band, reference lines, direct labels and a hover crosshair. */
export function LineChart(props: {series: Series[]; band?: Band | null; height?: number; xLabel: string; yLabel: string; unit?: string;
  vlines?: {x: number; label: string; tone?: string}[]; hlines?: {y: number; label: string}[]; marks?: {x: number; y: number; color: string; label?: string}[];
  xDomain?: [number, number]; yDomain?: [number, number]; directLabels?: boolean; shadeFrom?: number; title?: string; note?: string}) {
  const [ref, width] = useWidth();
  // margins and label room scale with the UI text size (presentation mode and ?fs= enlarge the text, not the data)
  const root = typeof document !== 'undefined' ? document.documentElement : null;
  const fsPx = root ? parseFloat(getComputedStyle(root).fontSize) || 14 : 14;
  const k = fsPx / 14;
  const present = !!root?.classList.contains('present');
  const labelPx = fsPx * (present ? 0.84 : 0.76);
  const W = width;
  // direct labels only for at most four labelled series and only if they fit in 30% of the width; the legend always carries identity
  const labelled = props.series.filter(s => !s.muted && !s.nolabel && !s.dots);
  const needR = Math.max(0, ...labelled.map(s => s.label.length)) * 0.56 * labelPx + 14 * k;
  const direct = props.directLabels !== false && labelled.length > 0 && labelled.length <= 4 && needR <= 0.3 * W;
  const H = props.height ?? 250;
  const m = {l: Math.round(58 * k), r: direct ? Math.round(needR) : Math.round(16 * k), t: Math.round(14 * k), b: Math.round(42 * k)};
  const [hover, setHover] = useState<number | null>(null);
  const all = useMemo(() => {
    const xs: number[] = [], ys: number[] = [];
    for (const s of props.series) for (const [x, y] of s.points) {xs.push(x); if (y !== null && isFinite(y)) ys.push(y);}
    if (props.band) for (const [, y] of [...props.band.lower, ...props.band.upper]) if (y !== null) ys.push(y);
    for (const h of props.hlines ?? []) ys.push(h.y);
    return {xs, ys};
  }, [props.series, props.band, props.hlines]);
  const x0 = props.xDomain?.[0] ?? Math.min(...all.xs), x1 = props.xDomain?.[1] ?? Math.max(...all.xs);
  let y0 = props.yDomain?.[0] ?? Math.min(0, ...all.ys), y1 = props.yDomain?.[1] ?? Math.max(...all.ys);
  if (!isFinite(y0)) y0 = 0;
  if (!isFinite(y1) || y1 <= y0) y1 = y0 + 1;
  const pad = (y1 - y0) * 0.06;
  if (!props.yDomain) {y1 += pad; if (y0 < 0) y0 -= pad;}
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
  // x-axis title centred on the plot, shifted only as far as needed to stay inside the chart
  const xLabelW = props.xLabel.length * 0.52 * fsPx * 0.8;
  const xLabelX = Math.min(Math.max((m.l + W - m.r) / 2, xLabelW / 2 + 2), W - xLabelW / 2 - 2);
  const yt = niceTicks(y0, y1, Math.max(3, Math.floor(H / 60)));
  const xf = axisFmt(xt), yf = axisFmt(yt);
  const bandPath = props.band ? (() => {
    const up = props.band.upper.filter(p => p[1] !== null), lo = props.band.lower.filter(p => p[1] !== null).slice().reverse();
    if (!up.length) return '';
    return 'M' + up.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y as number).toFixed(1)}`).join('L') + 'L' + lo.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y as number).toFixed(1)}`).join('L') + 'Z';
  })() : '';
  // direct labels at the last finite point, de-collided vertically
  const labels = !direct ? [] : (() => {
    const L = props.series.filter(s => !s.muted && !s.nolabel && !s.dots).map(s => {
      const last = [...s.points].reverse().find(p => p[1] !== null && isFinite(p[1] as number));
      return last ? {id: s.id, label: s.label, color: s.color, y: sy(last[1] as number), x: sx(last[0])} : null;
    }).filter(Boolean) as {id: string; label: string; color: string; y: number; x: number}[];
    L.sort((a, b) => a.y - b.y);
    const step = 1.15 * labelPx;
    for (let i = 1; i < L.length; i++) if (L[i].y - L[i - 1].y < step) L[i].y = L[i - 1].y + step;
    return L;
  })();
  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const r = (e.target as SVGRectElement).getBoundingClientRect();
    const x = x0 + (e.clientX - r.left) / r.width * (x1 - x0);
    setHover(Math.round(x));
  };
  const hoverRows = hover === null ? [] : props.series.map(s => {
    let best: Pt | null = null;
    for (const p of s.points) if (p[1] !== null && (best === null || Math.abs(p[0] - hover) < Math.abs(best[0] - hover))) best = p;
    return best && Math.abs(best[0] - hover) <= 1.01 ? {s, v: best[1] as number} : null;
  }).filter(Boolean) as {s: Series; v: number}[];
  return (
    <figure className="chart" ref={ref}>
      {props.title && <figcaption className="chart-title">{props.title}</figcaption>}
      <svg width={W} height={H} role="img" aria-label={`${props.title ?? props.yLabel} chart`}>
        {props.shadeFrom !== undefined && <rect x={sx(props.shadeFrom)} y={m.t} width={Math.max(0, W - m.r - sx(props.shadeFrom))} height={H - m.t - m.b} className="forecast-shade"/>}
        {yt.map(v => <g key={'y' + v}><line x1={m.l} x2={W - m.r} y1={sy(v)} y2={sy(v)} className="grid"/><text x={m.l - Math.round(8 * k)} y={sy(v) + 4 * k} className="tick" textAnchor="end">{yf(v)}</text></g>)}
        {xt.map(v => <g key={'x' + v}><line x1={sx(v)} x2={sx(v)} y1={H - m.b} y2={H - m.b + 5} className="axis"/><text x={sx(v)} y={H - m.b + Math.round(18 * k)} className="tick" textAnchor="middle">{xf(v)}</text></g>)}
        <line x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} className="axis"/>
        <text x={xLabelX} y={H - 6} className="axis-label" textAnchor="middle">{props.xLabel}</text>
        <text transform={`translate(${Math.round(14 * k)},${(m.t + H - m.b) / 2}) rotate(-90)`} className="axis-label" textAnchor="middle">{props.yLabel}</text>
        {bandPath && <path d={bandPath} fill={props.band!.color} className="band"/>}
        {(props.hlines ?? []).map(h => <g key={'h' + h.label}><line x1={m.l} x2={W - m.r} y1={sy(h.y)} y2={sy(h.y)} className="ref-line"/><text x={m.l + 6} y={sy(h.y) - 5} className="ref-label">{h.label}</text></g>)}
        {(props.vlines ?? []).map(v => <g key={'v' + v.label}><line x1={sx(v.x)} x2={sx(v.x)} y1={m.t} y2={H - m.b} className={'vline ' + (v.tone ?? '')}/><text x={sx(v.x) + 5} y={m.t + 11 * k} className="ref-label">{v.label}</text></g>)}
        {props.series.map(s => s.dots ?
          <g key={s.id}>{s.points.filter(p => p[1] !== null).map(([x, y]) => <circle key={x} cx={sx(x)} cy={sy(y as number)} r={2.6} fill={s.color} className="dot"/>)}</g> :
          <path key={s.id} d={path(s.points)} fill="none" stroke={s.color} strokeWidth={s.width ?? 2} strokeDasharray={s.dash} strokeLinejoin="round" strokeLinecap="round" opacity={s.muted ? 0.45 : 1} className="series"/>)}
        {(props.marks ?? []).map((k, i) => <g key={'k' + i}><circle cx={sx(k.x)} cy={sy(k.y)} r={5.5} fill="var(--surface-1)" stroke={k.color} strokeWidth={2.4}/>{k.label && <text x={sx(k.x)} y={sy(k.y) - 10} className="mark-label" textAnchor="middle">{k.label}</text>}</g>)}
        {labels.map(l => <g key={'l' + l.id}><line x1={l.x + 3} x2={W - m.r + 6} y1={l.y} y2={l.y} stroke={l.color} strokeWidth={1} opacity={0.5}/><text x={W - m.r + 9} y={l.y + 4 * k} className="direct-label">{l.label}</text></g>)}
        {hover !== null && hover >= x0 && hover <= x1 && <line x1={sx(hover)} x2={sx(hover)} y1={m.t} y2={H - m.b} className="crosshair"/>}
        <rect x={m.l} y={m.t} width={Math.max(0, W - m.l - m.r)} height={H - m.t - m.b} fill="transparent" onMouseMove={onMove} onMouseLeave={() => setHover(null)}/>
      </svg>
      {hover !== null && hoverRows.length > 0 && <div className="tooltip" style={{left: Math.min(W - 190, sx(hover) + 12)}}>
        <b>{props.xLabel.split(' (')[0]} {hover}</b>
        {hoverRows.map(r => <div key={r.s.id}><i style={{background: r.s.color}}/>{r.s.label}: {fmtTick(+r.v.toFixed(3))}{props.unit ? ' ' + props.unit : ''}</div>)}
      </div>}
      {props.note && <p className="chart-note">{props.note}</p>}
    </figure>
  );
}

export function Legend({items}: {items: {label: string; color: string; dash?: boolean; dots?: boolean; band?: boolean}[]}) {
  return <div className="legend" role="list">{items.map(i => <span key={i.label} role="listitem">
    <svg width="26" height="10" aria-hidden>{i.band ? <rect x="0" y="1" width="26" height="8" fill={i.color} opacity=".25"/> : i.dots ?
      <g fill={i.color}><circle cx="5" cy="5" r="2.6"/><circle cx="13" cy="5" r="2.6"/><circle cx="21" cy="5" r="2.6"/></g> :
      <line x1="0" x2="26" y1="5" y2="5" stroke={i.color} strokeWidth="2.4" strokeDasharray={i.dash ? '5 4' : undefined}/>}</svg>{i.label}</span>)}</div>;
}

/** Horizontal dot/bar comparison on one axis (one measure per chart). */
export function DotBars(props: {rows: {label: string; value: number | null; color?: string; note?: string; highlight?: boolean}[]; unit: string; max?: number; title: string; digits?: number}) {
  const vals = props.rows.map(r => r.value ?? 0);
  const mx = props.max ?? Math.max(1e-9, ...vals) * 1.08;
  return <figure className="dotbars"><figcaption className="chart-title">{props.title}</figcaption>
    {props.rows.map(r => <div className={'dotbar' + (r.highlight ? ' hl' : '')} key={r.label}>
      <span className="dl">{r.label}</span>
      <span className="track"><span className="fill" style={{width: `${Math.max(0, (r.value ?? 0) / mx * 100)}%`, background: r.color ?? 'var(--series-1)'}}/></span>
      <span className="dv">{r.value === null ? '—' : (r.value).toFixed(props.digits ?? 3)}{props.unit}</span>
    </div>)}
  </figure>;
}

export function Sparkline({values, height = 48, color = 'var(--series-1)', limit}: {values: number[]; height?: number; color?: string; limit?: number}) {
  const [ref, w] = useWidth();
  const mx = Math.max(limit ?? 0, ...values, 1e-9);
  const d = values.map((v, i) => `${i ? 'L' : 'M'}${(i / Math.max(1, values.length - 1) * (w - 4) + 2).toFixed(1)},${(height - 3 - v / mx * (height - 8)).toFixed(1)}`).join('');
  return <div ref={ref} className="spark"><svg width={w} height={height} aria-hidden>{limit !== undefined && <line x1="0" x2={w} y1={height - 3 - limit / mx * (height - 8)} y2={height - 3 - limit / mx * (height - 8)} className="ref-line"/>}<path d={d} fill="none" stroke={color} strokeWidth="2"/></svg></div>;
}
