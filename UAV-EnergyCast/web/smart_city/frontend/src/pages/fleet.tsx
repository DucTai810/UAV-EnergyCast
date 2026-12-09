import type {PageProps} from '../main';
import {alertLabel, fmt, mmss, nice, OUTCOME_TONE, STATE_LABEL, STATE_TONE} from '../api';
import {CityMap} from '../map';
import {EnergyBar, Panel, Pill, Tile} from '../ui';

export function FleetPage({frame, selected, setSelected, present}: PageProps) {
  const c = frame.counts;
  const sel = frame.uavs.find(u => u.uid === selected) ?? null;
  const tot = frame.totals;
  return (
    <div className="fleet-grid">
      <div className="tiles tiles-8" aria-label="Fleet overview">
        <Tile label="Total UAVs" value={c.total}/>
        <Tile label="Available" value={c.available} tone="good"/>
        <Tile label="Busy" value={c.busy} tone="accent"/>
        <Tile label="Charging" value={c.charging} tone="warning"/>
        <Tile label="Insufficient energy" value={c.insufficient_energy} tone={c.insufficient_energy ? 'critical' : undefined} sub="below reserve or recharge advised"/>
        <Tile label="Active missions" value={c.active_missions}/>
        <Tile label="Completed missions" value={c.completed_missions} sub={`${tot.completed_within_reserve} within reserve · ${tot.reserve_violations} violations`}/>
        <Tile label="Warnings" value={c.warnings} tone={c.warnings ? 'warning' : undefined}/>
      </div>
      <Panel className="map-panel" title="City operations map" actions={<span className="muted small">{frame.fleet_dataset} recordings · models trained on {frame.direction.split('_to_')[0]}{frame.direction.split('_to_')[0] === frame.fleet_dataset ? ' (within dataset)' : ' (cross-dataset transfer)'}</span>}>
        <CityMap frame={frame} selected={selected} onSelect={setSelected} height={present ? 760 : 640}/>
      </Panel>
      <div className="side-col">
        <Panel title="Fleet" className="fleet-list">
          <ul className="uav-list">
            {frame.uavs.map(u => {
              const tone = STATE_TONE[u.state] ?? 'muted';
              return <li key={u.uid} className={(u.uid === selected ? 'sel ' : '') + (u.terminal ? 'gone' : '')}>
                <button onClick={() => setSelected(u.uid)} aria-pressed={u.uid === selected}>
                  <span className="uid">{u.uid}</span>
                  <Pill tone={tone}>{u.terminal ? 'Offline' : STATE_LABEL[u.state] ?? u.state}</Pill>
                  <EnergyBar remaining={u.remaining_wh} allowance={u.allowance_wh} reserve={u.reserve_wh} compact/>
                  <span className={'fresh ' + (u.forecast?.age_s ? 'stale' : '')}>{u.forecast?.origin_k === undefined || u.forecast?.origin_k === null ? '' : u.forecast.age_s ? `forecast ${u.forecast.age_s} s old` : 'forecast fresh'}</span>
                  {(u.mission || u.rth || u.charging) && <span className="mission-txt">{u.mission ? `${u.mission.id} · ${nice(u.mission.kind)} · ${nice(u.mission.leg)}` : u.rth ? `returning to ${u.rth.station_id}` : u.charging!.queued ? 'queued for a charging slot' : `charging ${Math.round(100 * u.charging!.progress)}%`}</span>}
                </button>
              </li>;
            })}
          </ul>
        </Panel>
        {sel && <Panel title={`${sel.uid} · ${STATE_LABEL[sel.state] ?? sel.state}`} className="uav-detail">
          <EnergyBar remaining={sel.remaining_wh} allowance={sel.allowance_wh} reserve={sel.reserve_wh}/>
          <div className="kv-grid">
            <div className="kv"><span>Recording</span><b>{sel.flight_id}</b></div>
            <div className="kv"><span>Replay row</span><b>{sel.k < 0 ? `launch at ${mmss(sel.launch_s)}` : `${sel.k} / ${sel.rows}`}</b></div>
            <div className="kv"><span>Reserve</span><b>{fmt(sel.reserve_wh, 2)} Wh</b></div>
            <div className="kv"><span>Forecast</span><b>{sel.forecast?.origin_k === null || !sel.forecast ? 'none' : `${fmt(sel.forecast.mean_power_w, 0)} W · ${fmt(sel.forecast.mean_speed_mps, 2)} m/s`}</b></div>
            <div className="kv"><span>Issued</span><b>{sel.forecast?.issued_t !== undefined ? `t = ${mmss(sel.forecast.issued_t)} (${sel.forecast.age_s} s ago)` : '—'}</b></div>
            <div className="kv"><span>Regime</span><b>{sel.forecast?.regime ? nice(sel.forecast.regime) : '—'}</b></div>
            {sel.mission && <div className="kv"><span>Mission</span><b>{sel.mission.id} ({nice(sel.mission.kind)}), {nice(sel.mission.leg)}</b></div>}
            {sel.mission && <div className="kv"><span>Planned margin</span><b>{fmt(sel.mission.planned_margin_wh, 2)} Wh</b></div>}
          </div>
          {sel.alerts.length > 0 && <div className="pill-row">{sel.alerts.map(a => <Pill key={a} tone={a === 'BELOW_RESERVE' ? 'critical' : a.startsWith('OFFLINE') || a === 'WARM_UP' || a === 'NOT_LAUNCHED' ? 'muted' : 'warning'}>{alertLabel(a)}</Pill>)}</div>}
        </Panel>}
      </div>
      <Panel title="Fleet alerts" className="alerts-panel">
        {frame.alerts.length === 0 ? <p className="muted">No active warnings.</p> :
          <ul className="alert-list">{frame.alerts.map((a, i) => <li key={a.uid + a.code + i} className="appear"><Pill tone={a.severity}>{alertLabel(a.code)}</Pill><button className="link" onClick={() => setSelected(a.uid)}>{a.uid}</button></li>)}</ul>}
      </Panel>
      <Panel title="Mission requests and decisions" className="decisions-panel">
        <div className="two-col">
          <div><h3>Waiting ({frame.pending.length})</h3>
            {frame.pending.length === 0 ? <p className="muted">No request is waiting.</p> : <ul className="req-list">{frame.pending.map(r => <li key={r.id}>
              <b>{r.id}</b> {nice(r.kind)} · priority {r.priority} · waiting {r.waiting_s} s of {r.max_wait_s}{r.last_reason && <> · <Pill tone={OUTCOME_TONE[r.last_reason] ?? 'muted'}>{nice(r.last_reason)}</Pill></>}</li>)}</ul>}
          </div>
          <div><h3>Recent decisions</h3>
            <ul className="req-list">{frame.recent_decisions.slice(0, present ? 6 : 8).map(r => <li key={r.id} className="appear">
              <b>{r.id}</b> <Pill tone={OUTCOME_TONE[r.outcome] ?? 'muted'}>{nice(r.outcome)}</Pill>{r.uid && <> → {r.uid}</>}
              <div className="muted small">{r.explanation}</div></li>)}</ul>
          </div>
        </div>
      </Panel>
    </div>
  );
}
