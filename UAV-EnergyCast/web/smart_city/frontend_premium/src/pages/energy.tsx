import {useEffect, useState} from 'react';
import type {PageProps} from '../main';
import {BUDGET_STATUS_TEXT, budgetStatus, downloadCsv, EXTRAPOLATION_TEXT, fmt, methodVar, mmss, STATE_LABEL, useFetch} from '../api';
import {Legend, LineChart} from '../charts';
import type {Pt, Series} from '../charts';
import {Card, DownloadButton, Empty, EnergyBar, ErrorState, Icon, Kv, Loading, Notice, Pill} from '../ui';

const STATUS_TONE = {reached: 'good', truncated: 'warning', unavailable: 'muted'} as const;
const STATUS_ICON = {reached: 'ok', truncated: 'warn', unavailable: 'dot'} as const;
const ivText = (iv: any) => iv.tau_earliest_s === null && iv.tau_latest_s === null ? '> 60 s (neither bound reached)' : `${iv.tau_earliest_s === null ? '> 60' : fmt(iv.tau_earliest_s, 1)} – ${iv.tau_latest_s === null ? '> 60' : fmt(iv.tau_latest_s, 1)} s`;
const SCOPE: Record<string, string> = {MovingAverage: 'application default; baseline', Power_CS: 'interval available (energy only)', Independent_EM: 'separate power and speed models',
  CEM_Net: 'coupled energy–motion model', ACEM_Net: 'adaptive coupled model', Reliability_Selected: 'per-origin selection by reliability rule'};

export function EnergyPage({frame, selected, setSelected, present, params}: PageProps) {
  const u = frame.uavs.find(x => x.uid === selected);
  const [budget, setBudget] = useState<number | null>(params.get('budget') ? Number(params.get('budget')) : null);
  const [draft, setDraft] = useState<string>(params.get('budget') ?? '');
  const [focus, setFocus] = useState<string>(params.get('focus') ?? 'MovingAverage');
  const [hover, setHover] = useState<number | null>(null);
  const [retry, setRetry] = useState(0);
  const ch = present ? Number(params.get('ch')) : 0;
  const chartH = ch >= 160 && ch <= 400 ? ch : present ? 320 : 300;
  useEffect(() => {if (!params.get('budget')) {setBudget(null); setDraft('');}}, [selected]);
  const {data: d, error} = useFetch<any>(selected ? `/api/sc/session/${frame.session}/budget?uid=${selected}${budget !== null ? `&budget_wh=${budget}` : ''}` : null, `${selected}:${frame.t}:${budget}:${retry}`, 800);
  const ms: string[] = d?.methods ? Object.keys(d.methods) : [];
  const b: number | null = d?.budget_wh ?? null;
  const shownA = budget ?? d?.default_budget_wh ?? null;
  const net = u && u.remaining_wh !== null ? Math.max(0, u.remaining_wh - u.reserve_wh) : null;
  const allowanceMax = Math.max(1, Math.ceil(u?.allowance_wh ?? 10));
  const commit = (v: number) => {if (isFinite(v) && v > 0 && v <= 1000) {setBudget(Math.round(v * 100) / 100); setDraft(String(Math.round(v * 100) / 100));}};
  const F = d?.methods?.[focus] ?? (ms.length ? d.methods[ms[0]] : null);
  const fKey = d?.methods?.[focus] ? focus : ms[0];
  const fStatus = budgetStatus(F);
  const cum = (key: 'cum_energy_wh' | 'cum_distance_m'): Series[] => ms.map(m => ({id: m, label: d.methods[m].label, color: methodVar(m),
    points: d.methods[m][key].map((y: number, i: number) => [i + 1, y] as Pt), width: m === fKey ? 3 : 1.8}));
  const marks = (key: 'energy' | 'distance') => ms.filter(m => d.methods[m].crossed).map(m => ({x: d.methods[m].tau_s, y: key === 'energy' ? (b as number) : d.methods[m].distance_m, color: methodVar(m),
    label: m === fKey ? (key === 'energy' ? `${fmt(d.methods[m].tau_s, 1)} s` : `${fmt(d.methods[m].distance_m, 0)} m`) : undefined, labelPos: key === 'energy' ? 'above-left' as const : 'below-right' as const}));
  const truncMarks = ms.filter(m => d?.methods[m].truncated).map(m => ({x: 60, y: d.methods[m].distance_m, color: methodVar(m), shape: 'diamond' as const}));
  const band = d?.interval ? {color: methodVar('Power_CS'), label: 'Power-CS 90% interval', lower: [[0, 0] as Pt, ...d.interval.horizons_s.map((h: number, i: number) => [h, d.interval.lower_wh[i]] as Pt)],
    upper: [[0, 0] as Pt, ...d.interval.horizons_s.map((h: number, i: number) => [h, d.interval.upper_wh[i]] as Pt)]} : null;
  const exportRows = () => downloadCsv(`local_allowance_${selected}_origin${d.origin_k}_${b}Wh`, ms.map(m => {const M = d.methods[m]; return {uid: selected, origin_k: d.origin_k, forecast_age_s: d.forecast_age_s,
    allowance_wh: b, remaining_wh: d.remaining_wh, reserve_wh: d.reserve_wh, method: m, status: BUDGET_STATUS_TEXT[budgetStatus(M)], tau_s: M.tau_s, crossed: M.crossed, truncated: M.truncated,
    conditional_path_length_m: M.distance_m, mean_power_w: M.mean_power_w, mean_speed_mps: M.mean_speed_mps, extrapolated_tau_s_not_validated: M.extrapolated_tau_s};}));

  return (
    <div className="energy-layout">
      <Card className="e-available" title="Simulated energy available" sub="Declared allowance ledger of the selected UAV, not a battery state of charge">
        <label className="field inline">UAV<select value={selected ?? ''} onChange={e => setSelected(e.target.value)}>
          {frame.uavs.map(x => <option key={x.uid} value={x.uid}>{x.uid} · {x.terminal ? 'offline' : STATE_LABEL[x.state]}</option>)}</select></label>
        {u && <>
          <div className="energy-figures">
            <div><span>Remaining (gross)</span><b className="num">{u.remaining_wh === null ? '—' : fmt(u.remaining_wh, 2)}<small>Wh</small></b></div>
            <div><span>Reserve</span><b className="num">{fmt(u.reserve_wh, 2)}<small>Wh</small></b></div>
            <div><span>Above reserve (net)</span><b className="num">{net === null ? '—' : fmt(net, 2)}<small>Wh</small></b></div>
          </div>
          <EnergyBar remaining={u.remaining_wh} allowance={u.allowance_wh} reserve={u.reserve_wh}/>
          <p className="explain">Net = remaining − reserve. The local allowance on the right is a separate hypothetical input; the reserve is not subtracted from it again.</p>
        </>}
      </Card>
      <Card className="e-allowance" title="Local energy allowance" sub="Hypothetical energy to spend from the selected forecast origin">
        <div className="allowance-label" aria-live="polite"><Icon name="energy" size={18}/>Local energy allowance: <b className="num">{shownA === null ? '—' : fmt(shownA, 2)} Wh</b> <span>(hypothetical, net of reserve)</span></div>
        <div className="allowance-control">
          <input type="range" min={0.05} max={allowanceMax} step={0.05} value={shownA ?? 0.05} onChange={e => {setDraft(e.target.value); commit(Number(e.target.value));}}
            aria-label="Local energy allowance in Wh (hypothetical, net of reserve)" className="big-range"/>
          <label className="num-input"><span className="sr">Local energy allowance (Wh)</span>
            <input type="number" min={0.05} max={1000} step={0.05} inputMode="decimal" value={draft !== '' ? draft : shownA !== null ? String(shownA) : ''}
              onChange={e => setDraft(e.target.value)} onBlur={() => commit(Number(draft))} onKeyDown={e => {if (e.key === 'Enter') commit(Number(draft));}} aria-label="Local energy allowance, Wh"/>
            <span>Wh</span></label>
        </div>
        <div className="chips">{[0.5, 1, 2, 5].map(v => <button key={v} className={'chip' + (budget === v ? ' on' : '')} aria-pressed={budget === v} onClick={() => commit(v)}>{v.toFixed(2)} Wh</button>)}
          <button className={'chip' + (budget === null ? ' on' : '')} aria-pressed={budget === null} onClick={() => {setBudget(null); setDraft('');}}>All above reserve{net !== null ? ` (${fmt(net, 2)} Wh)` : ''}</button></div>
        {budget !== null && net !== null && budget > net && <Notice tone="warning">The allowance exceeds this UAV's simulated energy above the reserve ({fmt(net, 2)} Wh). It is analysed as a hypothetical input only.</Notice>}
      </Card>
      <Card className="e-result" title="Threshold crossing and conditional path length" sub={F ? `Focus method: ${F.label}` : undefined}>
        {error && !d ? <ErrorState message={error} onRetry={() => setRetry(retry + 1)}/> : !d ? <Loading/> : !d.available ? <div className="status-big tone-muted"><Pill tone="muted">{BUDGET_STATUS_TEXT.unavailable}</Pill><p>{d.reason}</p></div> : F && <>
          <div className={`status-big tone-${STATUS_TONE[fStatus]}`}><Pill tone={STATUS_TONE[fStatus]} icon={STATUS_ICON[fStatus]}>{BUDGET_STATUS_TEXT[fStatus]}</Pill>
            {fStatus === 'truncated' && F.extrapolated_tau_s !== null && <Pill tone="serious" icon="warn">{EXTRAPOLATION_TEXT}</Pill>}</div>
          <div className="energy-figures">
            <div><span>Predicted crossing time</span><b className="num">{F.crossed ? fmt(F.tau_s, 1) : '> 60'}<small>s</small></b></div>
            <div><span>{F.crossed ? 'Conditional path length' : '60-s truncated path length'}</span><b className="num">{fmt(F.distance_m, 0)}<small>m</small></b></div>
            <div><span>{F.crossed ? 'Mean power / speed' : 'Extrapolated crossing (not validated)'}</span><b className="num small-b">{F.crossed ? `${fmt(F.mean_power_w, 0)} W · ${fmt(F.mean_speed_mps, 2)} m/s` : F.extrapolated_tau_s !== null ? `≈ ${fmt(F.extrapolated_tau_s, 0)} s` : '—'}</b></div>
          </div>
          <div className="kv-grid compact">
            <Kv k="Computed for" v={`${fmt(b, 2)} Wh`}/><Kv k="Forecast origin" v={`row ${d.origin_k} · age ${d.forecast_age_s} s`}/>
            {d.interval && <Kv k="Power-CS 90% interval of crossing" v={ivText(d.interval)} title="From the upper and lower bounds of the Power-CS energy interval; energy only, not speed or distance"/>}
          </div>
          <p className="explain">Path length is conditional on the forecast speed until the allowance is used. It is not a reachable radius and not a safety indicator.</p>
        </>}
      </Card>
      {d?.available && <>
        <div className="energy-charts">
          <p className="chart-context"><b>{selected}</b> · forecast origin row {d.origin_k} · age {d.forecast_age_s} s · allowance {fmt(b, 2)} Wh (hypothetical, net of reserve) · simulated energy above reserve {fmt(Math.max(0, d.remaining_wh - d.reserve_wh), 2)} Wh (separate quantity) · simulated time {mmss(frame.t)}</p>
          <Legend items={[...ms.map(m => ({label: d.methods[m].label, color: methodVar(m)})), ...(band ? [{label: 'Power-CS 90% energy interval', color: methodVar('Power_CS'), band: true}] : [])]}/>
          <div className="chart-grid two">
            <div className="card chart-card"><LineChart title="Cumulative forecast energy and the allowance" series={cum('cum_energy_wh')} xLabel="Seconds after the forecast origin (s)" yLabel="Energy (Wh)" unit="Wh"
              hlines={[{y: b as number, label: `allowance ${fmt(b, 2)} Wh`, place: 'right-below'}]} marks={marks('energy')} height={chartH} xDomain={[0, 60]} band={band} hoverX={hover} onHoverX={setHover} directLabels={false}/></div>
            <div className="card chart-card"><LineChart title="Cumulative forecast path length" series={cum('cum_distance_m')} xLabel="Seconds after the forecast origin (s)" yLabel="Path length (m)" unit="m"
              marks={[...marks('distance'), ...truncMarks]} height={chartH} xDomain={[0, 60]} hoverX={hover} onHoverX={setHover} directLabels={false}
              note="Circles: crossing within 60 s. Diamonds at 60 s: allowance not reached, 60-s truncated path length."/></div>
          </div>
        </div>
        <Card className="e-table" title="Method comparison" sub="Same origin, same allowance; every value comes from the backend calculation. No method is ranked."
          actions={<DownloadButton onClick={exportRows}/>}>
          <div className="table-scroll"><table className="data selectable">
            <thead><tr><th>Method</th><th className="num">Mean power</th><th className="num">Mean speed</th><th className="num">Threshold time</th><th className="num">Path length</th><th>Status</th><th>Interval</th><th>Scope</th></tr></thead>
            <tbody>{ms.map(m => {const M = d.methods[m]; const s = budgetStatus(M); return <tr key={m} className={m === fKey ? 'focus' : ''} onClick={() => setFocus(m)} tabIndex={0}
              onKeyDown={e => {if (e.key === 'Enter' || e.key === ' ') {e.preventDefault(); setFocus(m);}}} aria-selected={m === fKey}>
              <td><i className="swatch" style={{background: methodVar(m)}}/>{M.label}</td><td className="num">{fmt(M.mean_power_w, 0)} W</td><td className="num">{fmt(M.mean_speed_mps, 2)} m/s</td>
              <td className="num">{M.crossed ? `${fmt(M.tau_s, 1)} s` : '> 60 s'}</td><td className="num">{fmt(M.distance_m, 0)} m</td>
              <td><Pill tone={STATUS_TONE[s]} icon={STATUS_ICON[s]}>{BUDGET_STATUS_TEXT[s]}</Pill>{s === 'truncated' && M.extrapolated_tau_s !== null && <div className="sub-line"><Pill tone="serious" icon="warn">{EXTRAPOLATION_TEXT}</Pill> ≈ {fmt(M.extrapolated_tau_s, 0)} s</div>}</td>
              <td className="small">{m === 'Power_CS' && d.interval ? `crossing ${ivText(d.interval)}` : <span className="muted">not calibrated</span>}</td>
              <td className="small muted">{SCOPE[m] ?? '—'}</td></tr>;})}</tbody>
          </table></div>
          <p className="explain">Select a row to make it the focus method. Extrapolated times assume the 60-s mean power continues; they are outside the validated 1–60 s horizon.</p>
        </Card>
        {d.empirical_error && <Card className="e-ref" title="Stored threshold-distance error (source calibration)" evidence="historical"
          actions={<DownloadButton onClick={() => downloadCsv('threshold_distance_error_source_calibration', d.empirical_error.rows)}/>}>
          <div className="table-scroll"><table className="data"><thead><tr><th>Direction</th><th>Method</th><th className="num">Flights</th><th className="num">Threshold-distance MAE</th><th className="num">Optimistic error</th><th className="num">60-s distance MAE</th></tr></thead>
            <tbody>{d.empirical_error.rows.map((r: any) => <tr key={r.direction + r.method}><td>{r.direction.replace(/_/g, ' ')}</td><td><i className="swatch" style={{background: methodVar(r.method)}}/>{r.method.replace(/_/g, ' ')}</td>
              <td className="num">{r.flights}</td><td className="num">{fmt(r.thr_mae_m, 1)} m</td><td className="num">{fmt(r.thr_optimistic_m, 1)} m</td><td className="num">{fmt(r.d60_mae_m, 1)} m</td></tr>)}</tbody></table></div>
          <p className="explain">{d.empirical_error.source}. Optimistic error is the mean overestimate of the threshold distance.</p>
        </Card>}
      </>}
      {d && !d.available && <Empty icon="warn">{BUDGET_STATUS_TEXT.unavailable}: {d.reason}. Select a UAV with a complete 30-s causal window.</Empty>}
    </div>
  );
}
