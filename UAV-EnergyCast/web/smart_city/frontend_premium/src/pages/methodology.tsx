import type {PageProps} from '../main';
import {nice, useFetch} from '../api';
import {Card, Kv, Loading, Pill} from '../ui';

const STEPS = [
  ['Recorded telemetry', 'held-out test flights (AMOVFLY, M100D) replayed one row per second'],
  ['Causal 30-s window', 'rows t−29 … t only; incomplete windows are not forecast'],
  ['Frozen forecasters', 'Moving Average, Power-CS, independent TCNs, CEM-Net, ACEM-Net, residual TCN'],
  ['60-s power and ground speed', 'per-second trajectories for t+1 … t+60'],
  ['Energy and path-length integration', 'cumulative energy (Wh) and path length (m)'],
  ['Local energy allowance', 'time and path length until a hypothetical allowance is used'],
  ['Mission screening', 'outbound + service + return energy, reserve and margin'],
  ['Advisory decision', 'assign, defer, reject, abstain or recharge; replayed by the simulator'],
];

export function MethodologyPage({frame, scen}: PageProps) {
  const pl = (x: string) => scen?.labels?.[x] ?? nice(x);
  const {data: p} = useFetch<any>('/api/sc/provenance', 1, 0);
  return (
    <div className="method-layout">
      <Card title="Processing pipeline" className="mt-pipeline">
        <ol className="pipeline">{STEPS.map(([h, d], i) => <li key={h}><span className="n">{i + 1}</span><b>{h}</b><span>{d}</span></li>)}</ol>
      </Card>
      <Card title="Scope and limitations" className="mt-claims">
        <ul className="claims">
          <li><b>Recorded replay.</b> Power and ground speed are recorded telemetry replayed causally. Positions are schematic coordinates of a synthetic city, advanced each second by the recorded ground speed.</li>
          <li><b>Simulated energy.</b> Energy is a declared allowance (β × development median 60-s energy scale), not a battery capacity or state of charge.</li>
          <li><b>Forecast horizon.</b> Forecasts are evaluated for 1–60 s. Plans longer than 60 s extrapolate the 60-s mean forecast and are labelled as such.</li>
          <li><b>Advisory decisions.</b> Trace-driven simulation results on exposed test recordings: not physical-safety guarantees, not measured energy savings, not route-conditioned forecasts.</li>
          <li><b>Model status.</b> No model is labelled superior without stored evidence. The default policy was selected by a rule fixed before scoring.</li>
          <li><b>Ground truth.</b> Shown only after it has been observed during replay. Telemetry gaps are never interpolated.</li>
          <li><b>Animation.</b> Marker glide and chart transitions are presentation only; they never enter a calculation.</li>
        </ul>
      </Card>
      <Card title="Frozen decisions" className="mt-decisions">
        {!p ? <Loading rows={3}/> : <div className="kv-grid">
          <Kv k="Application default policy" v={pl(p.decisions.application_default)}/>
          {Object.entries(p.decisions.candidates).map(([c, v]: any) => <Kv key={c} k={`${pl(c)} (candidate)`} v={<Pill tone={v === 'ADVANCES' ? 'good' : v === 'PARTIAL' ? 'warning' : 'critical'}>{v === 'FAIL' ? 'did not meet the criteria' : v}</Pill>}/>)}
          <Kv k="Automatic reassignment" v={p.decisions.automatic_reassignment ? 'enabled by the frozen rule' : 'not enabled'}/>
          <Kv k="Risk factors κ (lock file)" v={<span className="mono small path">{p.kappa_lock}</span>}/>
          <Kv k="This session" v={`${frame.spec.stratum.replace(/_/g, ' ')} · ${frame.spec.fleet_size} UAVs · seed ${frame.spec.seed} · β ${frame.spec.beta}`}/>
        </div>}
      </Card>
      <Card title="Provenance" className="mt-prov">
        {!p ? <Loading/> : <>
          <div className="kv-grid">
            <Kv k="Application version" v={p.version}/>
            <Kv k="Interface" v={p.frontend === 'premium' ? 'redesigned interface (frontend_premium)' : `${p.frontend ?? 'classic'} interface`}/>
            <Kv k="Git commit" v={<span className="mono">{p.git?.commit?.slice(0, 12) ?? '—'}{p.git?.dirty ? ' (uncommitted changes)' : ''}</span>}/>
            <Kv k="Forecast store" v={<span className="small">{p.forecast_store}</span>}/>
          </div>
          <h3>Experiment registry</h3>
          <div className="table-scroll"><table className="data"><thead><tr><th>ID</th><th>Experiment group</th><th>Folder</th><th>Present</th></tr></thead>
            <tbody>{p.experiments.map((e: any) => <tr key={e.id}><td>{e.id}</td><td>{e.name}</td><td className="mono small">{e.folder}</td><td>{e.exists ? <Pill tone="good">yes</Pill> : <Pill tone="muted">not yet</Pill>}</td></tr>)}</tbody></table></div>
          <h3>Configuration files (SHA-256)</h3>
          <div className="table-scroll"><table className="data"><tbody>{Object.entries(p.configs).map(([k, v]: any) => <tr key={k}><td className="mono small">{k}</td><td className="mono small">{String(v).slice(0, 16)}…</td></tr>)}</tbody></table></div>
        </>}
      </Card>
    </div>
  );
}
