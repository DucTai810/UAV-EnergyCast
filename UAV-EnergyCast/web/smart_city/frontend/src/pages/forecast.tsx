import {useState} from 'react';
import type {PageProps} from '../main';
import {fmt, get, methodVar, mmss, nice, STATE_LABEL, useFetch} from '../api';
import {Legend, LineChart} from '../charts';
import type {Pt, Series} from '../charts';
import {Empty, Kv, Panel, Pill} from '../ui';

const ALL = ['MovingAverage', 'Power_CS', 'Independent_EM', 'Independent_TCNs', 'CEM_Net', 'ACEM_Net', 'Reliability_Selected', 'Residual_TCN'];
const HZ = [1, 5, 10, 30, 60];
const Q = {power_w: ['Electrical power', 'Power (W)', 'W'], speed_mps: ['Horizontal ground speed', 'Ground speed (m/s)', 'm/s'],
  energy_wh: ['Cumulative energy from the origin', 'Energy (Wh)', 'Wh'], distance_m: ['Cumulative travelled distance from the origin', 'Path length (m)', 'm']} as const;
type QK = keyof typeof Q;

export function ForecastPage({frame, selected, setSelected, present, params}: PageProps) {
  const [methods, setMethods] = useState<string[]>((params.get('methods') ?? 'MovingAverage,Power_CS,ACEM_Net,Reliability_Selected').split(','));
  const [pin, setPin] = useState<number | null>(params.get('origin') ? Number(params.get('origin')) : null);
  const [table, setTable] = useState<QK>('power_w');
  const [check, setCheck] = useState<any>(null);
  const [checking, setChecking] = useState(false);
  const uid = selected;
  const u = frame.uavs.find(x => x.uid === uid);
  const {data: d, error} = useFetch<any>(uid ? `/api/sc/session/${frame.session}/forecast?uid=${uid}${pin !== null ? `&origin_k=${pin}` : ''}` : null, `${uid}:${frame.t}:${pin}`, 800);
  const toggle = (m: string) => setMethods(methods.includes(m) ? methods.filter(x => x !== m) : methods.length >= 5 ? methods : [...methods, m]);
  const runCheck = async () => {setChecking(true); try {setCheck(await get(`/api/sc/session/${frame.session}/live_check?uid=${uid}${d?.origin_k !== undefined ? `&origin_k=${d.origin_k}` : ''}`));} finally {setChecking(false);}};

  const chart = (q: QK) => {
    if (!d?.available) return null;
    const hist = q === 'power_w' || q === 'speed_mps';
    const series: Series[] = [];
    if (hist) {
      const h: number[] = d.history[q];
      const n = h.length;
      series.push({id: 'obs', label: 'Observed', color: 'var(--text-primary)', points: h.map((y: number | null, i: number) => [i - n + 1, y] as Pt), width: 1.6, nolabel: true});
    }
    for (const m of methods) {
      const M = d.methods[m];
      if (!M) continue;
      series.push({id: m, label: M.label, color: methodVar(m), points: M[q].map((y: number, i: number) => [i + 1, y] as Pt), width: 2.2});
    }
    const mat: (number | null)[] = d.matured[q] ?? [];
    if (mat.length) series.push({id: 'truth', label: 'Matured truth', color: 'var(--text-primary)', points: mat.map((y, i) => [i + 1, y] as Pt), dots: true});
    const band = q === 'energy_wh' && d.intervals && methods.includes('Power_CS') ? {
      color: methodVar('Power_CS'), label: d.intervals.label,
      lower: [[0, 0] as Pt, ...d.intervals.horizons_s.map((h: number, i: number) => [h, d.intervals.lower_wh[i]] as Pt)],
      upper: [[0, 0] as Pt, ...d.intervals.horizons_s.map((h: number, i: number) => [h, d.intervals.upper_wh[i]] as Pt)]} : null;
    const [title, yl, unit] = Q[q];
    return <LineChart key={q} title={title} series={series} band={band} xLabel="Seconds relative to the forecast origin (s)" yLabel={yl} unit={unit}
      note={band ? 'Shaded: Power-CS 90% energy interval (source-calibrated; energy only)' : undefined}
      height={present ? 300 : 340} shadeFrom={0} xDomain={hist ? [-(d.history[q].length - 1), 60] : [0, 60]}
      vlines={[{x: 0, label: 'origin', tone: 'origin'}, ...(d.forecast_age_s > 0 && d.forecast_age_s <= 60 ? [{x: d.forecast_age_s, label: 'now', tone: 'now'}] : [])]}/>;
  };

  return (
    <div className="lab-grid">
      <Panel className="lab-controls" title="Forecast selection">
        <label className="field">UAV<select value={uid ?? ''} onChange={e => setSelected(e.target.value)}>
          {frame.uavs.map(x => <option key={x.uid} value={x.uid}>{x.uid} · {x.terminal ? 'offline' : STATE_LABEL[x.state]}</option>)}</select></label>
        <div className="field"><span>Methods (up to five)</span>
          <div className="chips">{ALL.map(m => <button key={m} className={'chip' + (methods.includes(m) ? ' on' : '')} onClick={() => toggle(m)} aria-pressed={methods.includes(m)}>
            <i style={{background: methodVar(m)}}/>{d?.methods?.[m]?.label ?? m.replace(/_/g, ' ')}</button>)}</div></div>
        <div className="field"><span>Forecast origin</span>
          <div className="seg">
            <button className={pin === null ? 'on' : ''} onClick={() => setPin(null)}>Latest issued</button>
            <button className={pin !== null ? 'on' : ''} disabled={!d?.available} onClick={() => setPin(d?.origin_k ?? null)}>Pin current origin</button>
          </div>
          <p className="explain">Pin an origin and keep the replay running: ground truth appears second by second only after it is observed.</p></div>
      </Panel>
      <Panel className="lab-info" title="Forecast context">
        {!d ? <Empty>{error ?? 'Loading…'}</Empty> : !d.available ? <Empty>{d.reason}</Empty> : <>
          <div className="kv-grid">
            <Kv k="Forecast origin" v={`row ${d.origin_k}`}/>
            <Kv k="Latest observation" v={`row ${d.latest_observation_k}`}/>
            <Kv k="Forecast age" v={<Pill tone={d.forecast_age_s ? 'warning' : 'good'}>{d.forecast_age_s} s</Pill>}/>
            <Kv k="Matured truth" v={`${d.matured.rows} of 60 s`}/>
            <Kv k="Data source" v={`${d.fleet_dataset} recording ${d.flight_id}`}/>
            <Kv k="Model direction" v={`trained on ${d.applicability.trained_on}`}/>
            <Kv k="Applicability" v={<Pill tone={d.within_domain ? 'good' : 'warning'}>{d.within_domain ? 'within source domain' : 'cross-dataset transfer'}</Pill>}/>
            <Kv k="Motion regime" v={d.regime ? nice(d.regime) : '—'}/>
            <Kv k="Reliability flags" v={Object.entries(d.flags).filter(([, v]) => v).map(([k]) => nice(k.replace('flag_', ''))).join(', ') || 'none raised'}/>
            <Kv k="Validated horizon" v="1–60 s"/>
          </div>
          <div className="live-check">
            <button className="secondary" onClick={runCheck} disabled={checking}>{checking ? 'Running models…' : 'Re-run frozen models live'}</button>
            {check && <span>{check.matches ? <Pill tone="good">matches stored forecast</Pill> : <Pill tone="critical">differs</Pill>} max |Δ| {check.max_abs_difference?.toExponential(1)} · {fmt(check.inference_ms, 0)} ms on CPU</span>}
          </div>
        </>}
      </Panel>
      <div className="lab-charts">
        {d?.available && <Legend items={[{label: 'Observed (history)', color: 'var(--text-primary)'}, ...methods.filter(m => d.methods[m]).map(m => ({label: d.methods[m].label, color: methodVar(m)})),
          {label: 'Matured truth (observed after the origin)', color: 'var(--text-primary)', dots: true}]}/>}
        <div className="chart-grid">{(['power_w', 'speed_mps', 'energy_wh', 'distance_m'] as QK[]).map(q => <div key={q} className="panel chart-panel">{chart(q)}</div>)}</div>
      </div>
      <Panel className="lab-table" title="Forecast at the evaluated horizons" actions={<div className="seg">{(Object.keys(Q) as QK[]).map(q =>
        <button key={q} className={table === q ? 'on' : ''} onClick={() => setTable(q)}>{Q[q][0].replace('Cumulative ', '').replace(' from the origin', '').replace('Horizontal ', '')}</button>)}</div>}>
        {d?.available && <table className="data">
          <thead><tr><th>Method</th>{HZ.map(h => <th key={h} className="num">{h} s</th>)}<th className="num">Abs. error at matured horizons</th></tr></thead>
          <tbody>{methods.filter(m => d.methods[m]).map(m => {
            const M = d.methods[m];
            const errs = HZ.filter(h => M.matured_abs_error[String(h)]).map(h => `${h} s: ${fmt(M.matured_abs_error[String(h)][table], table === 'energy_wh' ? 3 : table === 'speed_mps' ? 2 : 1)}`);
            return <tr key={m}><td><i className="swatch" style={{background: methodVar(m)}}/>{M.label}</td>
              {HZ.map(h => <td key={h} className="num">{fmt(M.horizons[String(h)][table], table === 'energy_wh' ? 3 : table === 'speed_mps' ? 2 : 1)}</td>)}
              <td className="num muted">{errs.length ? errs.join(' · ') : 'not yet observable'}</td></tr>;
          })}</tbody>
        </table>}
        <p className="explain">Values in {Q[table][2]}. Errors are shown only after the true value has been recorded during replay. No method is ranked here; stored comparisons are on the Research Analytics page. Simulated time {mmss(frame.t)}{u ? `, ${u.uid} replay row ${u.k}` : ''}.</p>
      </Panel>
    </div>
  );
}
