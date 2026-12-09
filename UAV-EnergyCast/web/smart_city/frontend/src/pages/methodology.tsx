import type {PageProps} from '../main';
import {nice, useFetch} from '../api';
import {Empty, Panel, Pill} from '../ui';

const STEPS = [
  ['Recorded telemetry', 'held-out test flights (AMOVFLY, M100D) replayed one row per second'],
  ['Causal 30-s window', 'rows t-29..t only; incomplete windows are not forecast'],
  ['Frozen forecasters', 'Moving Average, Power-CS, independent TCNs, CEM-Net, ACEM-Net, residual TCN'],
  ['60-s power & ground speed', 'per-second trajectories for t+1..t+60'],
  ['Energy & distance integration', 'cumulative energy (Wh) and path length (m)'],
  ['Local energy budget', 'time and path length until a declared allowance is used'],
  ['Mission screening & ranking', 'outbound + service + return energy, reserve, margin'],
  ['Advisory decision', 'assign, defer, reject, abstain or recharge; replayed by the simulator'],
];

export function MethodologyPage({frame, scen}: PageProps) {
  const pl = (x: string) => scen?.labels?.[x] ?? nice(x);
  const {data: p} = useFetch<any>('/api/sc/provenance', 1, 0);
  return (
    <div className="method-grid">
      <Panel title="Processing pipeline" className="pipeline-panel">
        <ol className="pipeline">{STEPS.map(([h, d], i) => <li key={h}><span className="n">{i + 1}</span><b>{h}</b><span>{d}</span></li>)}</ol>
      </Panel>
      <Panel title="What the platform shows, and what it does not" className="claims-panel">
        <ul className="plain">
          <li><b>Recorded replay.</b> Power and ground speed are recorded telemetry replayed causally. Geographic positions are schematic coordinates of a synthetic city, advanced each second by the recorded ground speed.</li>
          <li><b>Simulated energy.</b> Energy is a declared allowance (β × development median 60-s energy scale), not a battery capacity or state of charge.</li>
          <li><b>Forecast horizon.</b> Forecasts are evaluated for 1–60 s. Plans longer than 60 s extrapolate the 60-s mean forecast and are labelled as such.</li>
          <li><b>Decisions are advisory.</b> They are trace-driven simulation results on exposed test recordings. They are not physical-safety guarantees, not measured energy savings, and not route-conditioned forecasts.</li>
          <li><b>Model status.</b> No model is labelled superior without stored evidence. The decision default is the policy selected by a rule fixed before scoring in the mission-completion benchmark.</li>
          <li><b>Ground truth.</b> It appears only after it has been observed during replay. Unavailable telemetry is never interpolated and shown as recorded.</li>
        </ul>
      </Panel>
      <Panel title="Frozen decisions" className="dec-panel">
        {!p ? <Empty>Loading…</Empty> : <div className="kv-grid">
          <div className="kv"><span>Application default policy</span><b>{pl(p.decisions.application_default)}</b></div>
          {Object.entries(p.decisions.candidates).map(([c, v]: any) => <div className="kv" key={c}><span>{pl(c)} (candidate)</span><b><Pill tone={v === 'ADVANCES' ? 'good' : v === 'PARTIAL' ? 'warning' : 'critical'}>{v}</Pill></b></div>)}
          <div className="kv"><span>Automatic reassignment (monitor-abort)</span><b>{p.decisions.automatic_reassignment ? 'enabled by the frozen charging-and-reassignment rule' : 'not enabled'}</b></div>
          <div className="kv wide"><span>Risk factors κ (lock file)</span><b className="mono small path">{p.kappa_lock}</b></div>
          <div className="kv wide"><span>This session</span><b>{frame.spec.stratum} · {frame.spec.fleet_size} UAVs · seed {frame.spec.seed} · β {frame.spec.beta}</b></div>
        </div>}
      </Panel>
      <Panel title="Provenance" className="prov-panel">
        {!p ? <Empty>Loading…</Empty> : <>
          <div className="kv-grid">
            <div className="kv"><span>Application version</span><b>{p.version}</b></div>
            <div className="kv"><span>Git commit</span><b className="mono">{p.git?.commit?.slice(0, 12) ?? '—'}{p.git?.dirty ? ' (uncommitted changes)' : ''}</b></div>
            <div className="kv"><span>Forecast store</span><b className="small">{p.forecast_store}</b></div>
          </div>
          <h3>Experiment registry</h3>
          <table className="data"><thead><tr><th>ID</th><th>Experiment group</th><th>Folder</th><th>Present</th></tr></thead>
            <tbody>{p.experiments.map((e: any) => <tr key={e.id}><td>{e.id}</td><td>{e.name}</td><td className="mono small">{e.folder}</td><td>{e.exists ? <Pill tone="good">yes</Pill> : <Pill tone="muted">not yet</Pill>}</td></tr>)}</tbody></table>
          <h3>Configuration files (SHA-256)</h3>
          <table className="data"><tbody>{Object.entries(p.configs).map(([k, v]: any) => <tr key={k}><td className="mono small">{k}</td><td className="mono small">{String(v).slice(0, 16)}…</td></tr>)}</tbody></table>
        </>}
      </Panel>
    </div>
  );
}
