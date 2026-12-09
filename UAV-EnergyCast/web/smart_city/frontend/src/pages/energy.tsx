import {useEffect, useState} from 'react';
import type {PageProps} from '../main';
import {fmt, methodVar, STATE_LABEL, useFetch} from '../api';
import {Legend, LineChart} from '../charts';
import type {Pt, Series} from '../charts';
import {EnergyBar, Empty, Kv, Panel, Pill} from '../ui';

export function EnergyPage({frame, selected, setSelected, present, params}: PageProps) {
  const u = frame.uavs.find(x => x.uid === selected);
  const [budget, setBudget] = useState<number | null>(params.get('budget') ? Number(params.get('budget')) : null);
  useEffect(() => {if (!params.get('budget')) setBudget(null);}, [selected]);
  const {data: d, error} = useFetch<any>(selected ? `/api/sc/session/${frame.session}/budget?uid=${selected}${budget !== null ? `&budget_wh=${budget}` : ''}` : null, `${selected}:${frame.t}:${budget}`, 800);
  const ms = d?.available ? Object.keys(d.methods) : [];
  const b = d?.budget_wh ?? null;
  const cum = (key: 'cum_energy_wh' | 'cum_distance_m'): Series[] => ms.map(m => ({id: m, label: d.methods[m].label, color: methodVar(m),
    points: d.methods[m][key].map((y: number, i: number) => [i + 1, y] as Pt)}));
  const marks = (key: 'energy' | 'distance') => ms.filter(m => d.methods[m].crossed).map(m => {
    const M = d.methods[m];
    return {x: M.tau_s, y: key === 'energy' ? b : M.distance_m, color: methodVar(m)};
  });
  const anyTrunc = ms.some(m => d.methods[m].truncated);
  const allowance = u?.allowance_wh ?? 10;
  return (
    <div className="energy-grid">
      <Panel title="Energy budget" className="budget-controls">
        <label className="field">UAV<select value={selected ?? ''} onChange={e => setSelected(e.target.value)}>
          {frame.uavs.map(x => <option key={x.uid} value={x.uid}>{x.uid} · {x.terminal ? 'offline' : STATE_LABEL[x.state]}</option>)}</select></label>
        {u && <EnergyBar remaining={u.remaining_wh} allowance={u.allowance_wh} reserve={u.reserve_wh}/>}
        <label className="field"><span>Local energy budget A: <b>{fmt(b, 2)} Wh</b> {budget === null && <span className="muted">(remaining above the reserve)</span>}</span>
          <input type="range" min={0.2} max={Math.max(1, allowance)} step={0.05} value={b ?? 0.2} onChange={e => setBudget(Number(e.target.value))} aria-label="Local energy budget in Wh"/>
        </label>
        <div className="seg"><button className={budget === null ? 'on' : ''} onClick={() => setBudget(null)}>Use remaining above reserve</button>
          {[1, 2, 5].map(v => <button key={v} className={budget === v ? 'on' : ''} onClick={() => setBudget(v)}>{v} Wh</button>)}</div>
        <p className="explain">A is a declared simulated allowance at the forecast origin, not a battery capacity or state of charge. The threshold distance is the forecast path length until A is used, not a reachable radius.</p>
      </Panel>
      <Panel title="Local energy-budget distance" className="budget-cards">
        {!d ? <Empty>{error ?? 'Loading…'}</Empty> : !d.available ? <Empty>{d.reason}</Empty> : <>
          <div className="kv-grid">
            <Kv k="Simulated energy available" v={`${fmt(d.remaining_wh, 2)} Wh (reserve ${fmt(d.reserve_wh, 2)} Wh)`}/>
            <Kv k="Forecast origin / age" v={`row ${d.origin_k} · ${d.forecast_age_s} s`}/>
          </div>
          <table className="data">
            <thead><tr><th>Method</th><th className="num">Mean power</th><th className="num">Mean speed</th><th className="num">Budget reached at</th><th className="num">Threshold distance</th><th>Status</th></tr></thead>
            <tbody>{ms.map(m => {const M = d.methods[m]; return <tr key={m}>
              <td><i className="swatch" style={{background: methodVar(m)}}/>{M.label}</td><td className="num">{fmt(M.mean_power_w, 0)} W</td><td className="num">{fmt(M.mean_speed_mps, 2)} m/s</td>
              <td className="num">{M.crossed ? `${fmt(M.tau_s, 1)} s` : `> 60 s`}</td><td className="num">{fmt(M.distance_m, 0)} m</td>
              <td>{M.crossed ? <Pill tone="good">within 60 s</Pill> : <Pill tone="warning">truncated at 60 s{M.extrapolated_tau_s ? ` · extrapolated ≈ ${fmt(M.extrapolated_tau_s, 0)} s` : ''}</Pill>}</td></tr>;})}</tbody>
          </table>
          {anyTrunc && <div className="notice warning" role="note"><b>Extrapolation notice.</b> For methods marked truncated, the budget is not reached within the validated 60-s forecast horizon. The distance shown is the 60-s path length. The extrapolated time assumes the 60-s mean power continues and is not validated.</div>}
          {d.interval && <div className="notice"><b>Uncertainty.</b> {d.interval.label}: budget reached between {d.interval.tau_earliest_s === null ? '> 60 s' : fmt(d.interval.tau_earliest_s, 1) + ' s'} (upper energy bound) and {d.interval.tau_latest_s === null ? '> 60 s' : fmt(d.interval.tau_latest_s, 1) + ' s'} (lower bound). It covers energy only, not speed or distance.</div>}
        </>}
      </Panel>
      {d?.available && <div className="energy-charts">
        <Legend items={ms.map(m => ({label: d.methods[m].label, color: methodVar(m)}))}/>
        <div className="chart-grid">
          <div className="panel chart-panel"><LineChart title="Cumulative forecast energy and the budget" series={cum('cum_energy_wh')} xLabel="Seconds after the forecast origin (s)" yLabel="Energy (Wh)" unit="Wh"
            hlines={[{y: b, label: `budget A = ${fmt(b, 2)} Wh`}]} marks={marks('energy')} height={present ? 320 : 260} xDomain={[0, 60]}
            band={d.interval ? {color: methodVar('Power_CS'), label: 'Power-CS 90% interval', lower: [[0, 0], ...d.interval.horizons_s.map((h: number, i: number) => [h, d.interval.lower_wh[i]])],
              upper: [[0, 0], ...d.interval.horizons_s.map((h: number, i: number) => [h, d.interval.upper_wh[i]])]} : null}/></div>
          <div className="panel chart-panel"><LineChart title="Cumulative forecast path length (threshold distance marked)" series={cum('cum_distance_m')} xLabel="Seconds after the forecast origin (s)" yLabel="Path length (m)" unit="m"
            marks={marks('distance')} height={present ? 320 : 260} xDomain={[0, 60]}/></div>
          <div className="panel chart-panel"><LineChart title="Forecast power" series={ms.map(m => ({id: m, label: d.methods[m].label, color: methodVar(m), points: d.methods[m].power_w.map((y: number, i: number) => [i + 1, y] as Pt)}))}
            xLabel="Seconds after the forecast origin (s)" yLabel="Power (W)" unit="W" height={present ? 280 : 220} xDomain={[0, 60]}/></div>
          <div className="panel chart-panel"><LineChart title="Forecast ground speed" series={ms.map(m => ({id: m, label: d.methods[m].label, color: methodVar(m), points: d.methods[m].speed_mps.map((y: number, i: number) => [i + 1, y] as Pt)}))}
            xLabel="Seconds after the forecast origin (s)" yLabel="Ground speed (m/s)" unit="m/s" height={present ? 280 : 220} xDomain={[0, 60]}/></div>
        </div>
      </div>}
      {d?.empirical_error && <Panel title="Stored threshold-distance error (source calibration)" evidence="historical" className="budget-ref">
        <table className="data"><thead><tr><th>Direction</th><th>Method</th><th className="num">Flights</th><th className="num">Threshold-distance MAE</th><th className="num">Optimistic error</th><th className="num">60-s distance MAE</th></tr></thead>
          <tbody>{d.empirical_error.rows.map((r: any) => <tr key={r.direction + r.method}><td>{r.direction.replace(/_/g, ' ')}</td><td><i className="swatch" style={{background: methodVar(r.method)}}/>{r.method.replace(/_/g, ' ')}</td>
            <td className="num">{r.flights}</td><td className="num">{fmt(r.thr_mae_m, 1)} m</td><td className="num">{fmt(r.thr_optimistic_m, 1)} m</td><td className="num">{fmt(r.d60_mae_m, 1)} m</td></tr>)}</tbody></table>
        <p className="explain">{d.empirical_error.source}. Optimistic error is the mean overestimate of the threshold distance.</p>
      </Panel>}
    </div>
  );
}
