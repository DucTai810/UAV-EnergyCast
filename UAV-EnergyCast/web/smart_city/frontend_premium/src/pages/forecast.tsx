import {useState} from 'react';
import type {PageProps} from '../main';
import {downloadCsv, fmt, get, methodVar, mmss, nice, STATE_LABEL, useFetch} from '../api';
import {Legend, LineChart} from '../charts';
import type {Pt, Series} from '../charts';
import {Card, DownloadButton, Empty, ErrorState, Kv, Loading, Pill, Segmented} from '../ui';

const ALL = ['MovingAverage', 'Power_CS', 'Independent_EM', 'Independent_TCNs', 'CEM_Net', 'ACEM_Net', 'Reliability_Selected', 'Residual_TCN'];
const HZ = [1, 5, 10, 30, 60];
const Q = {power_w: ['Electrical power', 'Power (W)', 'W', 1], speed_mps: ['Horizontal ground speed', 'Ground speed (m/s)', 'm/s', 2],
  energy_wh: ['Cumulative energy from the origin', 'Energy (Wh)', 'Wh', 3], distance_m: ['Cumulative path length from the origin', 'Path length (m)', 'm', 1]} as const;
type QK = keyof typeof Q;
const QS: QK[] = ['power_w', 'speed_mps', 'energy_wh', 'distance_m'];
const HEAD: Record<QK, string> = {power_w: 'Power', speed_mps: 'Ground speed', energy_wh: 'Energy', distance_m: 'Path length'};

export function ForecastPage({frame, selected, setSelected, present, params}: PageProps) {
  const [methods, setMethods] = useState<string[]>((params.get('methods') ?? 'MovingAverage,Power_CS,ACEM_Net,Reliability_Selected').split(','));
  const [pin, setPin] = useState<number | null>(params.get('origin') ? Number(params.get('origin')) : null);
  const [hz, setHz] = useState<number>(Number(params.get('h') ?? 60));
  const [hover, setHover] = useState<number | null>(null);
  const [check, setCheck] = useState<any>(null);
  const [checking, setChecking] = useState(false);
  const [retry, setRetry] = useState(0);
  const uid = selected;
  const u = frame.uavs.find(x => x.uid === uid);
  const only = params.get('charts')?.split(',') as QK[] | undefined;
  const ch = present ? Number(params.get('ch')) : 0;
  const chartH = ch >= 160 && ch <= 400 ? ch : present ? 300 : 280;
  const {data: d, error} = useFetch<any>(uid ? `/api/sc/session/${frame.session}/forecast?uid=${uid}${pin !== null ? `&origin_k=${pin}` : ''}` : null, `${uid}:${frame.t}:${pin}:${retry}`, 800);
  const toggle = (m: string) => setMethods(methods.includes(m) ? methods.filter(x => x !== m) : methods.length >= 5 ? methods : [...methods, m]);
  const runCheck = async () => {setChecking(true); try {setCheck(await get(`/api/sc/session/${frame.session}/live_check?uid=${uid}${d?.origin_k !== undefined ? `&origin_k=${d.origin_k}` : ''}`));} catch (e) {setCheck({error: String(e)});} finally {setChecking(false);}};
  const shownMethods = d?.available ? methods.filter(m => d.methods[m]) : [];

  const chart = (q: QK) => {
    const hist = q === 'power_w' || q === 'speed_mps';
    const series: Series[] = [];
    if (hist) {
      const h: (number | null)[] = d.history[q];
      const n = h.length;
      series.push({id: 'obs', label: 'Observed (history)', color: 'var(--observed)', points: h.map((y, i) => [i - n + 1, y] as Pt), width: 1.8, nolabel: true});
    }
    for (const m of shownMethods) {
      const M = d.methods[m];
      series.push({id: m, label: M.label, color: methodVar(m), points: M[q].map((y: number, i: number) => [i + 1, y] as Pt), width: 2.2});
    }
    const mat: (number | null)[] = d.matured[q] ?? [];
    if (mat.length) series.push({id: 'truth', label: 'Matured truth', color: 'var(--observed)', points: mat.map((y, i) => [i + 1, y] as Pt), dots: true});
    const band = q === 'energy_wh' && d.intervals && methods.includes('Power_CS') ? {
      color: methodVar('Power_CS'), label: d.intervals.label,
      lower: [[0, 0] as Pt, ...d.intervals.horizons_s.map((h: number, i: number) => [h, d.intervals.lower_wh[i]] as Pt)],
      upper: [[0, 0] as Pt, ...d.intervals.horizons_s.map((h: number, i: number) => [h, d.intervals.upper_wh[i]] as Pt)]} : null;
    const [title, yl, unit] = Q[q];
    return <LineChart key={q} title={title} series={series} band={band} xLabel="Seconds relative to the forecast origin (s)" yLabel={yl} unit={unit}
      note={band ? 'Shaded: Power-CS 90% interval of cumulative energy (source-calibrated; energy only).' : q === 'distance_m' ? 'No calibrated interval is available for path length.' : undefined}
      height={chartH} shadeFrom={0} xDomain={hist ? [-(d.history[q].length - 1), 60] : [0, 60]} regionLabels={hist ? ['Observed', 'Forecast'] : undefined}
      hoverX={hover} onHoverX={setHover} focusX={hz} directLabels={!present}
      vlines={[{x: 0, label: hist ? '' : 'origin', tone: 'origin'}, ...(d.forecast_age_s > 0 && d.forecast_age_s <= 60 ? [{x: d.forecast_age_s, label: 'now', tone: 'now', at: 'bottom' as const}] : [])]}/>;
  };
  const exportRows = () => downloadCsv(`forecast_${uid}_origin${d.origin_k}`, shownMethods.flatMap(m => HZ.map(h => ({uid, flight_id: d.flight_id, origin_k: d.origin_k, method: m, horizon_s: h,
    ...Object.fromEntries(QS.map(q => [q, d.methods[m].horizons[String(h)][q]])), ...Object.fromEntries(QS.map(q => [`matured_abs_error_${q}`, d.methods[m].matured_abs_error[String(h)]?.[q] ?? null]))}))));

  return (
    <div className="lab-layout">
      <div className="toolbar card" role="toolbar" aria-label="Forecast selection">
        <label className="field inline">UAV<select value={uid ?? ''} onChange={e => setSelected(e.target.value)}>
          {frame.uavs.map(x => <option key={x.uid} value={x.uid}>{x.uid} · {x.terminal ? 'offline' : STATE_LABEL[x.state]}</option>)}</select></label>
        <div className="field inline"><span>Horizon</span><Segmented label="Highlighted forecast horizon" value={hz} onChange={setHz} options={HZ.map(h => ({v: h, label: `${h} s`}))}/></div>
        <div className="field inline"><span>Origin</span><Segmented label="Forecast origin" value={pin === null ? 'latest' : 'pinned'} onChange={v => setPin(v === 'latest' ? null : d?.origin_k ?? null)}
          options={[{v: 'latest', label: 'Latest issued'}, {v: 'pinned', label: pin === null ? 'Pin current' : `Pinned · row ${pin}`, title: 'Keep this origin while the replay runs; truth then matures second by second'}]}/></div>
        <div className="field methods"><span>Methods (up to five)</span>
          <div className="chips">{ALL.map(m => <button key={m} className={'chip' + (methods.includes(m) ? ' on' : '')} onClick={() => toggle(m)} aria-pressed={methods.includes(m)}
            disabled={!methods.includes(m) && methods.length >= 5}><i style={{background: methodVar(m)}}/>{d?.methods?.[m]?.label ?? nice(m)}{m === 'MovingAverage' && <small>baseline</small>}</button>)}</div></div>
      </div>
      <Card className="lab-context" title="Forecast context">
        {error && !d ? <ErrorState message={error} onRetry={() => setRetry(retry + 1)}/> : !d ? <Loading/> : !d.available ? <Empty icon="warn"><b>Unavailable.</b> {d.reason}</Empty> : <>
          <div className="kv-grid">
            <Kv k="Origin / latest row" v={`row ${d.origin_k} / ${d.latest_observation_k}`}/>
            <Kv k="Forecast age" v={<Pill tone={d.forecast_age_s ? 'warning' : 'good'}>{d.forecast_age_s ? `stale · ${d.forecast_age_s} s` : 'fresh · 0 s'}</Pill>}/>
            <Kv k="Matured truth" v={`${d.matured.rows} of 60 s observed`}/>
            <Kv k="Data" v={`${d.fleet_dataset} · ${d.flight_id}`}/>
            <Kv k="Models trained on" v={d.applicability.trained_on}/>
            <Kv k="Eligibility" v={<Pill tone={d.within_domain ? 'good' : 'warning'}>{d.within_domain ? 'within source domain' : 'cross-dataset transfer'}</Pill>}/>
            <Kv k="Motion regime" v={d.regime ? nice(d.regime) : '—'}/>
            <Kv k="Reliability flags" v={Object.entries(d.flags).filter(([, v]) => v).map(([k]) => nice(k.replace('flag_', ''))).join(', ') || 'none raised'}/>
            <Kv k="Validated horizon" v="1–60 s"/>
          </div>
          <div className="live-check">
            <button className="btn secondary sm" onClick={runCheck} disabled={checking}>{checking ? 'Running models…' : 'Re-run frozen models live'}</button>
            {check && (check.error ? <Pill tone="critical">{check.error.slice(0, 80)}</Pill> :
              <span className="small">{check.matches ? <Pill tone="good">matches stored forecast</Pill> : <Pill tone="critical">differs</Pill>} max |Δ| {check.max_abs_difference?.toExponential(1)} · {fmt(check.inference_ms, 0)} ms CPU</span>)}
          </div>
        </>}
      </Card>
      <div className="lab-charts">
        {d?.available && <p className="chart-context"><b>{uid}</b> · {d.fleet_dataset} recording {d.flight_id} · forecast origin row {d.origin_k} · age {d.forecast_age_s} s · matured truth {d.matured.rows} of 60 s · simulated time {mmss(frame.t)}</p>}
        {d?.available && <Legend items={[{label: 'Observed (history)', color: 'var(--observed)', line: 'thin'}, ...shownMethods.map(m => ({label: d.methods[m].label, color: methodVar(m)})),
          {label: 'Matured truth (observed after the origin)', color: 'var(--observed)', dots: true}, ...(d.intervals && methods.includes('Power_CS') && (only ?? QS).includes('energy_wh') ? [{label: 'Power-CS 90% energy interval', color: methodVar('Power_CS'), band: true}] : [])]}/>}
        <div className="chart-grid">{(only ?? QS).map(q => <div key={q} className="card chart-card">{d?.available ? chart(q) : <Loading rows={2} label={d && !d.available ? 'No forecast for this UAV' : 'Loading…'}/>}</div>)}</div>
      </div>
      <Card className="lab-table" title={`Forecasts at ${hz} s`} sub="Values from the issued forecasts; errors appear only after the true value has been recorded during replay. No method is ranked here."
        actions={d?.available && <DownloadButton onClick={exportRows} title="Download all five horizons for the shown methods as CSV"/>}>
        {d?.available && <div className="table-scroll"><table className="data">
          <thead><tr><th>Method</th>{QS.map(q => <th key={q} className="num">{HEAD[q]} ({Q[q][2]})</th>)}
            {QS.map(q => <th key={'e' + q} className="num">|error| {Q[q][2]}</th>)}</tr></thead>
          <tbody>{shownMethods.map(m => {
            const M = d.methods[m];
            const err = M.matured_abs_error[String(hz)];
            return <tr key={m}><td><i className="swatch" style={{background: methodVar(m)}}/>{M.label}</td>
              {QS.map(q => <td key={q} className="num">{fmt(M.horizons[String(hz)][q], Q[q][3])}</td>)}
              {QS.map(q => <td key={'e' + q} className="num muted">{err ? fmt(err[q], Q[q][3]) : '—'}</td>)}</tr>;
          })}</tbody>
        </table></div>}
        <p className="explain">{d?.available && !d.methods[shownMethods[0]]?.matured_abs_error[String(hz)] ? `The ${hz}-s truth is not yet observable at this origin (shown as —). ` : ''}Simulated time {mmss(frame.t)}{u ? `, ${u.uid} replay row ${u.k}` : ''}. Stored comparisons over all test flights are on Research Analytics.</p>
      </Card>
    </div>
  );
}
