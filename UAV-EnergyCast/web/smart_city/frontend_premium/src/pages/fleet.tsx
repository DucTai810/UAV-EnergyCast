import {useMemo, useState} from 'react';
import type {PageProps} from '../main';
import type {UAV} from '../api';
import {alertLabel, fmt, mmss, nice, OUTCOME_TONE, STATE_LABEL, STATE_TONE} from '../api';
import {CityMap} from '../map';
import {Card, Empty, EnergyBar, Icon, Kpi, Kv, Pill, Segmented} from '../ui';

const FILTERS: {v: string; label: string; test: (u: UAV) => boolean}[] = [
  {v: 'all', label: 'All', test: () => true},
  {v: 'air', label: 'Airborne', test: u => !u.terminal && ['EN_ROUTE', 'EXECUTING_MISSION', 'RETURNING', 'RESERVED'].includes(u.state)},
  {v: 'avail', label: 'Available', test: u => !u.terminal && u.state === 'AVAILABLE'},
  {v: 'charge', label: 'Charging', test: u => !u.terminal && u.state === 'CHARGING'},
  {v: 'alert', label: 'Alerts', test: u => u.alerts.some(a => !['WARM_UP', 'NOT_LAUNCHED'].includes(a) && !a.startsWith('OFFLINE'))},
  {v: 'off', label: 'Offline', test: u => !!u.terminal || u.state === 'OFFLINE'},
];

export function FleetPage({frame, selected, setSelected, present}: PageProps) {
  const c = frame.counts;
  const tot = frame.totals;
  const [filter, setFilter] = useState('all');
  const [q, setQ] = useState('');
  const f = FILTERS.find(x => x.v === filter)!;
  const shown = frame.uavs.filter(u => f.test(u) && (!q || u.uid.toLowerCase().includes(q.toLowerCase()) || u.flight_id.toLowerCase().includes(q.toLowerCase())));
  const visible = useMemo(() => filter === 'all' && !q ? null : new Set(shown.map(u => u.uid)), [filter, q, frame.t]);
  const sel = frame.uavs.find(u => u.uid === selected) ?? null;
  // fleet simulated energy: gross = sum of remaining allowance; net = sum of the part above each UAV's reserve (launched, defined ledgers only)
  const led = frame.uavs.filter(u => u.remaining_wh !== null && !u.terminal && !(u.state === 'OFFLINE' && frame.t < u.launch_s));
  const gross = led.reduce((s, u) => s + (u.remaining_wh as number), 0);
  const net = led.reduce((s, u) => s + Math.max(0, (u.remaining_wh as number) - u.reserve_wh), 0);
  return (
    <div className="fleet-layout">
      <div className="kpi-band" aria-label="Fleet overview">
        <Kpi label="UAVs" value={c.total} sub={`${c.available} available · ${c.busy} busy`}/>
        <Kpi label="Charging" value={c.charging} tone={c.charging ? 'warning' : undefined}/>
        <Kpi label="Energy below reserve / recharge" value={c.insufficient_energy} tone={c.insufficient_energy ? 'critical' : undefined}/>
        <Kpi label="Missions active" value={c.active_missions} sub={`${frame.pending.length} waiting`}/>
        <Kpi label="Missions completed" value={c.completed_missions} sub={`${tot.completed_within_reserve} within reserve · ${tot.reserve_violations} violations`}/>
        <Kpi label="Simulated energy (gross / above reserve)" value={`${fmt(gross, 1)} / ${fmt(net, 1)}`} unit="Wh" sub={`${led.length} UAVs with a defined ledger`}
          title="Gross = sum of the simulated allowance remaining; above reserve = the part each UAV can use before its reserve. Declared allowances, not battery state of charge."/>
        <Kpi label="Warnings" value={c.warnings} tone={c.warnings ? 'warning' : undefined}/>
      </div>
      <Card className="map-card" title="City operations map" sub={`${frame.fleet_dataset} recordings replayed in a synthetic city · models trained on ${frame.direction.split('_to_')[0]}${frame.direction.split('_to_')[0] === frame.fleet_dataset ? ' (within dataset)' : ' (cross-dataset transfer)'}`}>
        <div className="map-host"><CityMap frame={frame} selected={selected} onSelect={setSelected} height="fill" visible={visible} initialFit/></div>
        {!present && <p className="map-note">Schematic coordinates (m). Positions are replayed each second from recorded ground speed; marker glide between updates is presentation only. Grounded UAVs are drawn beside their station.</p>}
      </Card>
      <aside className="inspector" aria-label="Fleet list and inspector">
        <Card title="Fleet" className="fleet-list-card" actions={<span className="muted small num">{shown.length} of {frame.uavs.length}</span>}>
          <div className="list-tools">
            <label className="search"><Icon name="search" size={15}/><input type="search" placeholder="Search UAV or recording" value={q} onChange={e => setQ(e.target.value)} aria-label="Search UAVs"/></label>
            <Segmented size="sm" label="Filter UAVs by state" value={filter} onChange={setFilter} options={FILTERS.map(x => ({v: x.v, label: x.label}))}/>
          </div>
          {shown.length === 0 ? <Empty>No UAV matches this filter.</Empty> : <ul className="uav-list">
            {shown.map(u => <li key={u.uid} className={(u.uid === selected ? 'sel ' : '') + (u.terminal ? 'gone' : '')}>
              <button onClick={() => setSelected(u.uid)} aria-pressed={u.uid === selected}>
                <span className="uid">{u.uid}</span>
                <Pill tone={u.terminal ? 'muted' : STATE_TONE[u.state] ?? 'muted'}>{u.terminal ? 'Offline' : STATE_LABEL[u.state] ?? u.state}</Pill>
                <EnergyBar remaining={u.remaining_wh} allowance={u.allowance_wh} reserve={u.reserve_wh} compact/>
                <span className="row-sub">{u.mission ? `${u.mission.id} · ${nice(u.mission.leg)}` : u.rth ? `returning to ${u.rth.station_id}` : u.charging ? (u.charging.queued ? 'queued for a slot' : `charging ${Math.round(100 * u.charging.progress)}%`) :
                  u.forecast?.origin_k === null || !u.forecast ? 'no forecast yet' : u.forecast.age_s ? `forecast ${u.forecast.age_s} s old` : 'forecast fresh'}</span>
              </button>
            </li>)}
          </ul>}
        </Card>
        {sel && <Card title={<>{sel.uid} <Pill tone={sel.terminal ? 'muted' : STATE_TONE[sel.state] ?? 'muted'}>{sel.terminal ? 'Offline' : STATE_LABEL[sel.state] ?? sel.state}</Pill></>} className="uav-inspector">
          <EnergyBar remaining={sel.remaining_wh} allowance={sel.allowance_wh} reserve={sel.reserve_wh}/>
          <div className="kv-grid two">
            <Kv k="Simulated energy remaining" v={sel.remaining_wh === null ? 'undefined (gap)' : `${fmt(sel.remaining_wh, 2)} Wh`}/>
            <Kv k="Reserve" v={`${fmt(sel.reserve_wh, 2)} Wh`}/>
            <Kv k="Above reserve" v={sel.remaining_wh === null ? '—' : `${fmt(Math.max(0, sel.remaining_wh - sel.reserve_wh), 2)} Wh`}/>
            <Kv k="Forecast mean power, 60 s" v={sel.forecast?.mean_power_w !== undefined ? `${fmt(sel.forecast.mean_power_w, 0)} W` : '—'} title="Mean of the issued 60-s power forecast (application default method)"/>
            <Kv k="Forecast mean ground speed, 60 s" v={sel.forecast?.mean_speed_mps !== undefined ? `${fmt(sel.forecast.mean_speed_mps, 2)} m/s` : '—'}/>
            <Kv k="Forecast age" v={sel.forecast?.origin_k === null || !sel.forecast ? 'no complete window' : sel.forecast.age_s ? <Pill tone="warning">{sel.forecast.age_s} s</Pill> : <Pill tone="good">fresh</Pill>}/>
            <Kv k="Recording / row" v={sel.k < 0 ? `${sel.flight_id} · launch ${mmss(sel.launch_s)}` : `${sel.flight_id} · ${sel.k} / ${sel.rows}`}/>
            <Kv k="Mission" v={sel.mission ? `${sel.mission.id} (${nice(sel.mission.kind)}), ${nice(sel.mission.leg)}` : 'none'}/>
            {sel.mission && <Kv k="Planned margin" v={`${fmt(sel.mission.planned_margin_wh, 2)} Wh`}/>}
            <Kv k="Advisory" v={sel.advisory ? `return to ${sel.advisory.station_id} (est. ${fmt(sel.advisory.predicted_return_wh, 2)} Wh)` : sel.rth ? `returning: ${nice(sel.rth.reason)}` : 'none'}/>
          </div>
          {sel.alerts.length > 0 && <div className="pill-row">{sel.alerts.map(a => <Pill key={a} tone={a === 'BELOW_RESERVE' ? 'critical' : a.startsWith('OFFLINE') || a === 'WARM_UP' || a === 'NOT_LAUNCHED' ? 'muted' : 'warning'}>{alertLabel(a)}</Pill>)}</div>}
          <div className="actions"><a className="btn ghost sm" href={`#/forecast?uid=${sel.uid}`}>Forecast</a><a className="btn ghost sm" href={`#/energy?uid=${sel.uid}`}>Energy allowance</a></div>
        </Card>}
      </aside>
      <div className="fleet-bottom">
        <Card title="Alerts" className="alerts-card" actions={<span className="muted small num">{frame.alerts.length}</span>}>
          {frame.alerts.length === 0 ? <Empty icon="ok">No active warnings.</Empty> :
            <ul className="alert-list">{frame.alerts.slice(0, present ? 6 : 12).map((a, i) => <li key={a.uid + a.code + i} className="appear"><Pill tone={a.severity}>{alertLabel(a.code)}</Pill><button className="link" onClick={() => setSelected(a.uid)}>{a.uid}</button></li>)}</ul>}
        </Card>
        <Card title="Requests and advisory decisions" className="decisions-card">
          <div className="two-col">
            <div><h3>Waiting ({frame.pending.length})</h3>
              {frame.pending.length === 0 ? <p className="muted small">No request is waiting.</p> : <ul className="req-list">{frame.pending.map(r => <li key={r.id}>
                <b>{r.id}</b> {nice(r.kind)} · priority {r.priority} · waiting {r.waiting_s} of {r.max_wait_s} s{r.last_reason && <> <Pill tone={OUTCOME_TONE[r.last_reason] ?? 'muted'}>{nice(r.last_reason)}</Pill></>}</li>)}</ul>}
            </div>
            <div><h3>Recent decisions</h3>
              {frame.recent_decisions.length === 0 ? <p className="muted small">No decision yet.</p> : <ul className="req-list">{frame.recent_decisions.slice(0, present ? 5 : 8).map(r => <li key={r.id} className="appear">
                <b>{r.id}</b> <Pill tone={OUTCOME_TONE[r.outcome] ?? 'muted'}>{nice(r.outcome)}</Pill>{r.uid && <> → {r.uid}</>}
                {r.explanation && <div className="muted small">{r.explanation}</div>}</li>)}</ul>}
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
}
