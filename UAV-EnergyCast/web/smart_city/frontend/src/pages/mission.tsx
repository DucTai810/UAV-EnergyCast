import {useEffect, useState} from 'react';
import type {PageProps} from '../main';
import {fmt, nice, OUTCOME_TONE, post, STATE_LABEL} from '../api';
import {CityMap} from '../map';
import {Empty, Panel, Pill} from '../ui';

const POLICY_STATUS: Record<string, string> = {APPLICATION_DEFAULT: 'the application default', CONTROL: 'a control policy',
  RESEARCH_COMPARISON: 'a research comparison', EVALUATED_FAIL: 'a research policy that did not meet the frozen mission criteria'};
const cap = (s?: string) => s ? s[0].toUpperCase() + s.slice(1) : '';
const TYPES = ['traffic_monitoring', 'bridge_inspection', 'road_inspection', 'environmental_monitoring', 'infrastructure_inspection'];

export function MissionPage({frame, present, params, setFrame}: PageProps) {
  const central = (frame.stations.find(s => s.id === 'S-CENTRAL') ?? frame.stations[0])?.xy ?? [0, 0];
  const [spec, setSpec] = useState<any>(() => ({name: params.get('name') ?? 'Bridge deck inspection', kind: params.get('kind') ?? 'bridge_inspection',
    waypoints: [[Number(params.get('x') ?? central[0] + 160), Number(params.get('y') ?? central[1] + 90)]], priority: Number(params.get('priority') ?? 2),
    service_s: Number(params.get('service') ?? 45), reserve_fraction: Number(params.get('reserve') ?? 0.1), route: params.get('route') ?? 'recorded', max_wait_s: 60}));
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [auto, setAuto] = useState(params.get('auto') === '1');
  const evaluate = async (commit = false) => {
    try {
      const r = await post(`/api/sc/session/${frame.session}/plan`, {...spec, commit});
      setRes(r); setErr(null);
      if (commit) setFrame(await (await fetch(`/api/sc/session/${frame.session}/frame`)).json());
    } catch (e) {setErr(String(e));}
  };
  useEffect(() => {if (auto || params.get('eval') === '1') evaluate();}, [auto ? frame.t : 0]);
  const set = (k: string, v: any) => setSpec({...spec, [k]: v});
  const wp = spec.waypoints[0];
  const preset = (name: string, dx: number, dy: number, kind: string, service: number) => setSpec({...spec, name, kind, service_s: service, waypoints: [[central[0] + dx, central[1] + dy]]});
  const dec = res?.decision;
  const rec = res?.candidates?.find((c: any) => c.outcome === 'RECOMMENDED');
  const avail = res?.candidates?.filter((c: any) => c.available) ?? [];
  const unavail = res?.candidates?.filter((c: any) => !c.available) ?? [];
  return (
    <div className="mission-grid">
      <Panel title="Define a synthetic mission" className="mission-form">
        <div className="form-grid">
          <label className="field">Mission name<input value={spec.name} onChange={e => set('name', e.target.value)}/></label>
          <label className="field">Mission type<select value={spec.kind} onChange={e => set('kind', e.target.value)}>{TYPES.map(t => <option key={t} value={t}>{nice(t)}</option>)}</select></label>
          <label className="field">Waypoint x (m)<input type="number" value={Math.round(wp[0])} onChange={e => set('waypoints', [[Number(e.target.value), wp[1]]])}/></label>
          <label className="field">Waypoint y (m)<input type="number" value={Math.round(wp[1])} onChange={e => set('waypoints', [[wp[0], Number(e.target.value)]])}/></label>
          <label className="field">Priority<select value={spec.priority} onChange={e => set('priority', Number(e.target.value))}>{[1, 2, 3].map(p => <option key={p} value={p}>{p}{p === 3 ? ' (highest)' : ''}</option>)}</select></label>
          <label className="field">Service duration (s)<input type="number" min={0} max={900} value={spec.service_s} onChange={e => set('service_s', Number(e.target.value))}/></label>
          <label className="field">Energy reserve (% of allowance)<input type="number" min={0} max={50} value={Math.round(spec.reserve_fraction * 100)} onChange={e => set('reserve_fraction', Number(e.target.value) / 100)}/></label>
          <label className="field">Route assumption<select value={spec.route} onChange={e => set('route', e.target.value)}>
            <option value="recorded">Issued ground-speed forecast (recorded-trajectory replay)</option><option value="declared">Declared nominal speed (sensitivity)</option></select></label>
          <label className="field">Maximum wait (s)<input type="number" min={0} max={600} value={spec.max_wait_s} onChange={e => set('max_wait_s', Number(e.target.value))}/></label>
        </div>
        <div className="seg presets">
          <button onClick={() => preset('Bridge deck inspection', 160, 90, 'bridge_inspection', 45)}>Nearby bridge</button>
          <button onClick={() => preset('Traffic incident overview', -420, 260, 'traffic_monitoring', 30)}>Traffic incident</button>
          <button onClick={() => preset('Distant corridor survey', 2600, 2100, 'road_inspection', 240)}>Distant corridor (limitation case)</button>
        </div>
        <div className="actions">
          <button className="primary" onClick={() => evaluate(false)}>Evaluate candidates</button>
          <button className="secondary" onClick={() => evaluate(true)} disabled={!res}>Queue in simulation</button>
          <label className="check"><input type="checkbox" checked={auto} onChange={e => setAuto(e.target.checked)}/> Re-evaluate every update</label>
        </div>
        <p className="explain">Click the map to place the waypoint. Evaluation is read-only. Queuing adds a user request to this episode; the decision then follows the same policy and waiting rules as protocol requests.</p>
        {err && <div className="error">{err}</div>}
      </Panel>
      <Panel title="Mission geometry" className="mission-map">
        <CityMap frame={frame} compact height={present ? 470 : 400} pick={wp} onPick={xy => set('waypoints', [xy])} focus={rec ? [rec.uid] : null} showTrails={false}/>
      </Panel>
      <Panel title="Decision" className="decision-panel">
        {!res ? <Empty>Evaluate a mission to see the advisory decision.</Empty> : dec.outcome === 'ASSIGN' ? <div className="decision ok appear">
          <Pill tone="good">Recommended: {dec.uid} via {dec.station_id}</Pill>
          <p><b>Why {dec.uid}:</b> {rec?.reason}. Plan {fmt(rec?.total_s, 0)} s ({fmt(rec?.response_s, 0)} s to the site); required {fmt(rec?.required_wh, 2)} Wh including the {fmt(rec?.reserve_wh, 2)} Wh reserve; remaining {fmt(rec?.remaining_wh, 2)} Wh.
            {rec?.extrapolated ? ' The plan is longer than the validated 60-s forecast horizon: its energy is an extrapolation of the 60-s mean forecast.' : ''}</p>
          <p className="muted small">Policy: {res.policy.label}, {POLICY_STATUS[res.policy.status] ?? nice(res.policy.status)}; forecast input {res.candidates.find((c: any) => c.method_label)?.method_label ?? nice(res.policy.method)}. Advisory decision support on a synthetic mission. An assignment is not a guarantee of safe completion.</p>
        </div> : <div className="decision none appear">
          <Pill tone={OUTCOME_TONE[dec.outcome] ?? 'critical'}>{nice(dec.outcome)}</Pill>
          <p><b>No UAV is recommended.</b> {cap(dec.explanation)}. {avail.length} available UAV{avail.length === 1 ? '' : 's'} evaluated; {unavail.length} unavailable.</p>
          <p className="muted small">The request would wait up to {res.request.max_wait_s} s and be re-evaluated every 10 s. A UAV returning from charging may become feasible.</p>
        </div>}
      </Panel>
      <Panel title="Candidate UAV comparison" className="cand-panel">
        {!res ? <Empty>No evaluation yet.</Empty> : present ? <CandidateList res={res}/> : <div className="table-scroll"><table className="data cand">
          <thead><tr><th>UAV</th><th>Availability</th><th>Forecast input</th><th className="num">Outbound</th><th className="num">Service</th><th className="num">Return</th><th className="num">Risk factor</th>
            <th className="num">Reserve</th><th className="num">Remaining</th><th className="num">Margin</th><th>Forecast reliability</th><th>Outcome</th><th>Reason</th></tr></thead>
          <tbody>{res.candidates.map((c: any) => <tr key={c.uid} className={c.outcome === 'RECOMMENDED' ? 'rec' : c.available ? '' : 'unavail'}>
            <td><b>{c.uid}</b></td><td>{c.available ? 'Available' : (c.terminal ? 'Offline' : STATE_LABEL[c.state] ?? c.state)}</td>
            <td>{c.available ? `${c.method_label}${c.power_w ? ` · ${fmt(c.power_w, 0)} W, ${fmt(c.speed_mps, 2)} m/s` : ''}` : '—'}</td>
            <td className="num">{fmt(c.e_outbound_wh, 2)}</td><td className="num">{fmt(c.e_service_wh, 2)}</td><td className="num">{fmt(c.e_return_wh, 2)}</td>
            <td className="num">{c.available ? fmt(c.risk_factor, 2) : '—'}</td><td className="num">{fmt(c.reserve_wh, 2)}</td><td className="num">{fmt(c.remaining_wh, 2)}</td>
            <td className={'num ' + (c.margin_wh < 0 ? 'neg' : '')}>{fmt(c.margin_wh, 2)}</td>
            <td>{!c.available ? '—' : !c.forecast || c.forecast.origin_k === null ? <Pill tone="serious">no window</Pill> :
              <>{c.forecast.age_s ? <Pill tone="warning">{c.forecast.age_s} s old</Pill> : <Pill tone="good">fresh</Pill>} {c.extrapolated ? <Pill tone="warning">beyond 60 s</Pill> : c.extrapolated === false ? <Pill tone="info">within 60 s</Pill> : null}
                {(c.forecast.flag_unsupported_regime || c.forecast.flag_disagreement_power || c.forecast.flag_disagreement_speed) && <Pill tone="warning">flag raised</Pill>}</>}</td>
            <td><Pill tone={OUTCOME_TONE[c.outcome] ?? 'muted'}>{nice(c.outcome)}</Pill></td><td className="reason">{c.reason}</td></tr>)}</tbody>
        </table></div>}
        <p className="explain">Energies in Wh. Outbound + service + return energy uses the issued 60-s mean power and ground speed. The required energy is that sum times the risk factor, plus the reserve; margin = remaining − required. The application default (Moving Average with the standard energy-screening rule) applies no risk factor (1.00). Risk-aware variants use the factor κ calibrated on source-validation mission probes.</p>
      </Panel>
    </div>
  );
}

/** Presentation mode: the same candidate rows as the table, one compact block per UAV, so the comparison stays legible when
 *  printed at a narrow width. Available UAVs are listed in full; unavailable ones are summarised on one line. */
function CandidateList({res}: {res: any}) {
  const avail = res.candidates.filter((c: any) => c.available);
  const unavail = res.candidates.filter((c: any) => !c.available);
  const req = (c: any) => c.e_outbound_wh === undefined || c.e_outbound_wh === null ? null : (c.e_outbound_wh ?? 0) + (c.e_service_wh ?? 0) + (c.e_return_wh ?? 0);
  const method = avail.find((c: any) => c.method_label)?.method_label;
  const flagged = (c: any) => c.forecast && (c.forecast.flag_unsupported_regime || c.forecast.flag_disagreement_power || c.forecast.flag_disagreement_speed);
  return <div className="cand-list">
    {method && <p className="cand-method">Forecast input: {method}, 60-s means{avail.some((c: any) => c.forecast?.age_s) ? '' : '; all forecasts fresh'}</p>}
    <table className="data cand-compact">
      <thead><tr><th>UAV</th><th>Outcome</th><th className="num">Power (W)</th><th className="num">Speed (m/s)</th><th className="num">Risk factor</th>
        <th className="num">Mission energy (Wh)</th><th className="num">Margin (Wh)</th><th>Plan length</th></tr></thead>
      <tbody>{avail.map((c: any) => <tr key={c.uid} className={c.outcome === 'RECOMMENDED' ? 'rec' : ''}>
        <td><b>{c.uid}</b></td>
        <td><Pill tone={OUTCOME_TONE[c.outcome] ?? 'muted'}>{nice(c.outcome)}</Pill>{c.forecast?.age_s ? <> <Pill tone="warning">{c.forecast.age_s} s old</Pill></> : null}{flagged(c) ? <> <Pill tone="warning">flag</Pill></> : null}</td>
        <td className="num">{fmt(c.power_w, 0)}</td><td className="num">{fmt(c.speed_mps, 2)}</td><td className="num">{fmt(c.risk_factor, 2)}</td>
        <td className="num">{fmt(req(c), 2)}</td>
        <td className={'num ' + (c.margin_wh < 0 ? 'neg' : '')}>{c.margin_wh === undefined || c.margin_wh === null ? '—' : `${c.margin_wh >= 0 ? '+' : ''}${fmt(c.margin_wh, 2)}`}</td>
        <td>{c.extrapolated ? 'beyond 60 s' : c.extrapolated === false ? 'within 60 s' : '—'}</td></tr>)}</tbody>
    </table>
    {unavail.length > 0 && <div className="cand-unavail">Not available: {unavail.map((c: any) => `${c.uid} (${c.terminal ? 'offline' : (STATE_LABEL[c.state] ?? c.state).toLowerCase()})`).join(', ')}</div>}
  </div>;
}
