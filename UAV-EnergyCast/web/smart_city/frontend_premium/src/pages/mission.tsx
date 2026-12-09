import {useEffect, useState} from 'react';
import type {PageProps} from '../main';
import {downloadCsv, fmt, nice, OUTCOME_TONE, post, STATE_LABEL} from '../api';
import {CityMap} from '../map';
import {Card, DownloadButton, Empty, ErrorState, Icon, Kv, Pill, Segmented} from '../ui';

const TYPES = ['bridge_inspection', 'traffic_monitoring', 'infrastructure_inspection', 'road_inspection', 'environmental_monitoring'];
const cap = (s?: string) => s ? s[0].toUpperCase() + s.slice(1) : '';
/* Decision states differ in icon and wording, not only in colour. */
const DECISION: Record<string, [string, string, string]> = {
  ASSIGN: ['Recommended (advisory)', 'good', 'ok'], DEFER: ['Deferred', 'warning', 'defer'], NO_FEASIBLE_CANDIDATE: ['No feasible candidate', 'critical', 'reject'],
  INSUFFICIENT_ENERGY: ['Rejected: insufficient energy', 'critical', 'reject'], LOCAL_BUDGET_CRITICAL: ['Rejected: local allowance critical', 'critical', 'reject'],
  NO_AVAILABLE_UAV: ['No available UAV', 'serious', 'defer'], ABSTAIN: ['Abstained', 'warning', 'warn'], INSUFFICIENT_TELEMETRY: ['Abstained: insufficient telemetry', 'serious', 'warn'],
  NO_FORECAST: ['Abstained: no forecast', 'serious', 'warn'], EXTRAPOLATION_REQUIRED: ['Abstained: extrapolation required', 'warning', 'warn']};
const decisionOf = (o: string): [string, string, string] => DECISION[o] ?? (o.startsWith('CENSORED') ? ['Censored', 'muted', 'censor'] : [nice(o), OUTCOME_TONE[o] ?? 'muted', 'info']);
const CAND_ICON: Record<string, string> = {RECOMMENDED: 'ok', FEASIBLE: 'dot', UNAVAILABLE: 'dot'};
const rank = (c: any) => c.outcome === 'RECOMMENDED' ? 0 : c.outcome === 'FEASIBLE' ? 1 : c.available ? 2 : 3;

export function MissionPage({frame, present, params, setFrame}: PageProps) {
  const central = (frame.stations.find(s => s.id === 'S-CENTRAL') ?? frame.stations[0])?.xy ?? [0, 0];
  const [spec, setSpec] = useState<any>(() => ({name: params.get('name') ?? 'Bridge deck inspection', kind: params.get('kind') ?? 'bridge_inspection',
    waypoints: [[Number(params.get('x') ?? central[0] + 160), Number(params.get('y') ?? central[1] + 90)]], priority: Number(params.get('priority') ?? 2),
    service_s: Number(params.get('service') ?? 45), reserve_fraction: Number(params.get('reserve') ?? 0.1), route: params.get('route') ?? 'recorded', max_wait_s: 60}));
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [queued, setQueued] = useState<string | null>(null);
  const [auto, setAuto] = useState(params.get('auto') === '1');
  const [view, setView] = useState<'cards' | 'table'>(params.get('view') === 'table' ? 'table' : 'cards');
  const evaluate = async (commit = false) => {
    setBusy(true);
    try {
      const r = await post(`/api/sc/session/${frame.session}/plan`, {...spec, commit});
      setRes(r); setErr(null);
      if (commit) {setQueued(r.request?.id ?? 'request'); setFrame(await (await fetch(`/api/sc/session/${frame.session}/frame`)).json());}
    } catch (e) {setErr(String(e));} finally {setBusy(false);}
  };
  useEffect(() => {if (auto || params.get('eval') === '1') evaluate();}, [auto ? frame.t : 0]);
  const set = (k: string, v: any) => {setSpec({...spec, [k]: v}); setQueued(null);};
  const wp = spec.waypoints[0];
  const preset = (name: string, dx: number, dy: number, kind: string, service: number) => {setSpec({...spec, name, kind, service_s: service, waypoints: [[central[0] + dx, central[1] + dy]]}); setRes(null); setQueued(null);};
  const dec = res?.decision;
  const rec = res?.candidates?.find((c: any) => c.outcome === 'RECOMMENDED');
  const cands = res ? [...res.candidates].sort((a: any, b: any) => rank(a) - rank(b) || (a.total_s ?? 1e9) - (b.total_s ?? 1e9) || a.uid.localeCompare(b.uid)) : [];
  const avail = cands.filter((c: any) => c.available), unavail = cands.filter((c: any) => !c.available);
  const stage = !res ? 1 : 3;
  const experimental = res && res.policy.status !== 'APPLICATION_DEFAULT';
  const [dLabel, dTone, dIcon] = dec ? decisionOf(dec.outcome) : ['', 'muted', 'dot'];
  return (
    <div className="mission-layout">
      <ol className="stepper" aria-label="Mission workflow">
        {['Configure synthetic task', 'Review candidates', 'Inspect advisory outcome'].map((s, i) => <li key={s} className={i + 1 < stage ? 'done' : i + 1 === stage ? 'current' : ''} aria-current={i + 1 === stage ? 'step' : undefined}>
          <span className="step-n">{i + 1 < stage ? <Icon name="ok" size={14}/> : i + 1}</span>{s}</li>)}
      </ol>
      <Card title="1 · Configure synthetic task" className="m-config">
        <div className="presets" role="group" aria-label="Example missions">
          <button className="btn ghost sm" onClick={() => preset('Bridge deck inspection', 160, 90, 'bridge_inspection', 45)}>Nearby bridge</button>
          <button className="btn ghost sm" onClick={() => preset('Traffic incident overview', -420, 260, 'traffic_monitoring', 30)}>Traffic incident</button>
          <button className="btn ghost sm" onClick={() => preset('Distant corridor survey', 2600, 2100, 'road_inspection', 240)}>Distant corridor (limitation case)</button>
        </div>
        <div className="form-grid">
          <label className="field wide">Mission name<input value={spec.name} onChange={e => set('name', e.target.value)}/></label>
          <label className="field">Mission type<select value={spec.kind} onChange={e => set('kind', e.target.value)}>{TYPES.map(t => <option key={t} value={t}>{nice(t)}</option>)}</select></label>
          <label className="field">Priority<select value={spec.priority} onChange={e => set('priority', Number(e.target.value))}>{[1, 2, 3].map(p => <option key={p} value={p}>{p}{p === 3 ? ' (highest)' : ''}</option>)}</select></label>
          <label className="field">Waypoint x (m)<input type="number" value={Math.round(wp[0])} onChange={e => set('waypoints', [[Number(e.target.value), wp[1]]])}/></label>
          <label className="field">Waypoint y (m)<input type="number" value={Math.round(wp[1])} onChange={e => set('waypoints', [[wp[0], Number(e.target.value)]])}/></label>
          <label className="field">Service duration (s)<input type="number" min={0} max={900} value={spec.service_s} onChange={e => set('service_s', Number(e.target.value))}/></label>
          <label className="field">Energy reserve (% of allowance)<input type="number" min={0} max={50} value={Math.round(spec.reserve_fraction * 100)} onChange={e => set('reserve_fraction', Number(e.target.value) / 100)}/></label>
          <label className="field wide">Route assumption<select value={spec.route} onChange={e => set('route', e.target.value)}>
            <option value="recorded">Issued ground-speed forecast (recorded-trajectory replay)</option><option value="declared">Declared nominal speed (sensitivity)</option></select></label>
          <label className="field">Maximum wait (s)<input type="number" min={0} max={600} value={spec.max_wait_s} onChange={e => set('max_wait_s', Number(e.target.value))}/></label>
        </div>
        <div className="actions">
          <button className="btn primary" onClick={() => evaluate(false)} disabled={busy}>{busy ? 'Evaluating…' : 'Evaluate candidates'}</button>
          <button className="btn secondary" onClick={() => evaluate(true)} disabled={!res || busy} title="Adds this request to the running episode; the policy then decides under the same waiting rules as protocol requests">Queue in simulation</button>
          <label className="check"><input type="checkbox" checked={auto} onChange={e => setAuto(e.target.checked)}/>Re-evaluate every update</label>
        </div>
        {queued && <p className="small"><Pill tone="info">Queued as {queued}</Pill> Follow it on the Fleet Command Center.</p>}
        {err && <ErrorState message={err} onRetry={() => evaluate(false)}/>}
      </Card>
      <Card title="Mission geometry" className="m-map" sub="Click the map to place the waypoint. Planned routes are hypothetical.">
        <CityMap frame={frame} compact height={present ? 420 : 380} pick={wp} onPick={xy => set('waypoints', [xy])} focus={rec ? [rec.uid] : null} showTrails={false} legend={false} initialFit/>
      </Card>
      <Card title="3 · Advisory outcome" className="m-outcome">
        {!res ? <Empty>Evaluate the mission to see the advisory outcome.</Empty> : <div className={`outcome tone-${dTone} appear`}>
          <div className="outcome-head"><span className={`outcome-badge tone-${dTone}`}><Icon name={dIcon} size={22}/></span>
            <div><b className="outcome-title">{dLabel}{dec.outcome === 'ASSIGN' ? `: ${dec.uid} via ${dec.station_id}` : ''}</b>
              <div className="muted small">Policy: {res.policy.label}{experimental ? ' (experimental, not the default)' : ' (application default)'}</div></div></div>
          {experimental && <div className="notice tone-warning" role="note"><Icon name="warn" size={16}/><div><b>Experimental comparison.</b> This policy did not meet the frozen mission-advancement criteria; Moving Average with the standard energy-screening rule remains the application default.</div></div>}
          {dec.outcome === 'ASSIGN' ? <>
            <p><b>Why {dec.uid}:</b> {rec?.reason}.</p>
            <div className="kv-grid compact">
              <Kv k="Planned duration" v={`${fmt(rec?.total_s, 0)} s (${fmt(rec?.response_s, 0)} s to the site)`}/>
              <Kv k="Required (incl. reserve)" v={`${fmt(rec?.required_wh, 2)} Wh`}/>
              <Kv k="Remaining" v={`${fmt(rec?.remaining_wh, 2)} Wh`}/>
              <Kv k="Margin" v={`${fmt(rec?.margin_wh, 2)} Wh`}/>
            </div>
            {rec?.extrapolated && <p className="small"><Pill tone="warning">beyond 60 s</Pill> The plan is longer than the validated 60-s horizon; its energy extrapolates the 60-s mean forecast.</p>}
          </> : <>
            <p><b>No UAV is recommended.</b> {cap(dec.explanation)}.</p>
            <p className="small">{avail.length} available UAV{avail.length === 1 ? '' : 's'} evaluated, {unavail.length} unavailable. If queued, the request waits up to {res.request.max_wait_s} s and is re-evaluated every 10 s; a UAV returning from charging may become feasible.</p>
          </>}
          <p className="explain">Advisory decision support on a synthetic mission in a trace-driven simulation. An assignment is not a guarantee of safe completion.</p>
        </div>}
      </Card>
      <Card title="2 · Candidate review" className="m-cands" sub={res ? `Forecast input: ${avail.find((c: any) => c.method_label)?.method_label ?? nice(res.policy.method)} (issued 60-s means)` : undefined}
        actions={res && <><Segmented size="sm" label="Candidate view" value={view} onChange={setView} options={[{v: 'cards', label: 'Breakdown'}, {v: 'table', label: 'Table'}]}/>
          <DownloadButton onClick={() => downloadCsv(`mission_candidates_t${frame.t}`, res.candidates.map((c: any) => ({...c, forecast: undefined, forecast_age_s: c.forecast?.age_s ?? null})))}/></>}>
        {!res ? <Empty>No evaluation yet.</Empty> : view === 'cards' ? <ul className="cand-list">
          {avail.map((c: any) => <li key={c.uid} className={'cand' + (c.outcome === 'RECOMMENDED' ? ' rec' : '')}>
            <details open={c.outcome === 'RECOMMENDED' && !present}>
              <summary>
                <b className="uid">{c.uid}</b>
                <Pill tone={OUTCOME_TONE[c.outcome] ?? 'muted'} icon={CAND_ICON[c.outcome] ?? (c.margin_wh < 0 ? 'reject' : 'warn')}>{nice(c.outcome)}</Pill>
                <span className={'margin num' + (c.margin_wh < 0 ? ' neg' : '')} title="Margin = remaining − required">{c.margin_wh === null || c.margin_wh === undefined ? '—' : `${c.margin_wh >= 0 ? '+' : '−'}${fmt(Math.abs(c.margin_wh), 2)} Wh`}</span>
                <span className="cand-meta">{fmt(c.power_w, 0)} W · {fmt(c.speed_mps, 2)} m/s{c.total_s ? ` · ${fmt(c.total_s, 0)} s plan` : ''}</span>
                {c.forecast?.age_s ? <Pill tone="warning">forecast {c.forecast.age_s} s old</Pill> : c.forecast && c.forecast.origin_k !== null ? <Pill tone="good">forecast fresh</Pill> : <Pill tone="serious">no window</Pill>}
                {c.extrapolated && <Pill tone="warning">beyond 60 s</Pill>}
              </summary>
              <div className="breakdown">
                <div className="energy-stack" aria-label="Energy breakdown in Wh">
                  {[['Outbound', c.e_outbound_wh], ['Service', c.e_service_wh], ['Return', c.e_return_wh]].map(([k, v]: any) => <Kv key={k} k={k} v={`${fmt(v, 2)} Wh`}/>)}
                  <Kv k="Risk factor" v={fmt(c.risk_factor, 2)}/><Kv k="Reserve" v={`${fmt(c.reserve_wh, 2)} Wh`}/><Kv k="Required" v={`${fmt(c.required_wh, 2)} Wh`}/>
                  <Kv k="Remaining" v={`${fmt(c.remaining_wh, 2)} Wh`}/><Kv k="Margin" v={`${fmt(c.margin_wh, 2)} Wh`}/>
                </div>
                <p className="small"><b>Reason:</b> {c.reason}</p>
              </div>
            </details>
          </li>)}
          {unavail.length > 0 && <li className="cand-unavail">Not available: {unavail.map((c: any) => `${c.uid} (${c.terminal ? 'offline' : (STATE_LABEL[c.state] ?? c.state).toLowerCase()})`).join(', ')}</li>}
        </ul> : <div className="table-scroll"><table className="data cand">
          <thead><tr><th>UAV</th><th>Outcome</th><th>Forecast input</th><th className="num">Outbound</th><th className="num">Service</th><th className="num">Return</th><th className="num">Risk factor</th>
            <th className="num">Reserve</th><th className="num">Remaining</th><th className="num">Margin</th><th>Forecast validity</th><th>Reason</th></tr></thead>
          <tbody>{cands.map((c: any) => <tr key={c.uid} className={c.outcome === 'RECOMMENDED' ? 'rec' : c.available ? '' : 'unavail'}>
            <td><b>{c.uid}</b></td><td><Pill tone={OUTCOME_TONE[c.outcome] ?? 'muted'}>{nice(c.outcome)}</Pill></td>
            <td>{c.available ? `${c.method_label}${c.power_w ? ` · ${fmt(c.power_w, 0)} W, ${fmt(c.speed_mps, 2)} m/s` : ''}` : (c.terminal ? 'offline' : STATE_LABEL[c.state] ?? c.state)}</td>
            <td className="num">{fmt(c.e_outbound_wh, 2)}</td><td className="num">{fmt(c.e_service_wh, 2)}</td><td className="num">{fmt(c.e_return_wh, 2)}</td>
            <td className="num">{c.available ? fmt(c.risk_factor, 2) : '—'}</td><td className="num">{fmt(c.reserve_wh, 2)}</td><td className="num">{fmt(c.remaining_wh, 2)}</td>
            <td className={'num ' + (c.margin_wh < 0 ? 'neg' : '')}>{fmt(c.margin_wh, 2)}</td>
            <td>{!c.available ? '—' : !c.forecast || c.forecast.origin_k === null ? 'no window' : `${c.forecast.age_s ? `${c.forecast.age_s} s old` : 'fresh'}${c.extrapolated ? ', beyond 60 s' : c.extrapolated === false ? ', within 60 s' : ''}`}</td>
            <td className="reason">{c.reason}</td></tr>)}</tbody>
        </table></div>}
        <p className="explain">Energies in Wh. Required = (outbound + service + return) × risk factor + reserve; margin = remaining − required. The application default applies no risk factor (1.00). Display order: recommended, other feasible candidates by planned duration, infeasible, unavailable.</p>
      </Card>
    </div>
  );
}
