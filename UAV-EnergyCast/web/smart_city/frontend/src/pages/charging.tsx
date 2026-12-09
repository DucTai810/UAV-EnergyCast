import type {PageProps} from '../main';
import {fmt, mmss, nice, STATE_LABEL, STATE_TONE, useFetch} from '../api';
import {CityMap} from '../map';
import {Empty, Panel, Pill, Tile} from '../ui';

export function ChargingPage({frame, selected, setSelected, present}: PageProps) {
  const {data: d} = useFetch<any>(`/api/sc/session/${frame.session}/charging`, frame.t, 900);
  const charging = frame.uavs.filter(u => u.charging);
  return (
    <div className="charge-grid">
      <div className="tiles tiles-4">
        <Tile label="Charging now" value={charging.filter(u => !u.charging!.queued).length} tone="warning"/>
        <Tile label="Queued for a slot" value={charging.filter(u => u.charging!.queued).length}/>
        <Tile label="Return recommendations" value={d?.counts.advisories ?? '—'} sub="recharge advisories this episode"/>
        <Tile label="Charge sessions" value={d?.counts.charge_sessions ?? '—'}/>
      </div>
      <Panel title="Stations" className="stations-panel">
        <div className="station-cards">{frame.stations.map(s => <div key={s.id} className="station-card">
          <div className="st-head"><b>{s.id}</b><Pill tone={s.slots.length < s.capacity ? 'good' : 'warning'}>{s.slots.length < s.capacity ? `${s.capacity - s.slots.length} slot free` : 'all slots busy'}</Pill></div>
          <div className="muted small">capacity {s.capacity} · full charge {fmt(s.charge_s, 0)} s · at ({fmt(s.xy[0], 0)}, {fmt(s.xy[1], 0)}) m</div>
          {s.slots.map(uid => {const u = frame.uavs.find(x => x.uid === uid); const p = u?.charging?.progress ?? 0;
            return <div key={uid} className="slot"><button className="link" onClick={() => setSelected(uid)}>{uid}</button><div className="progress"><div style={{width: `${p * 100}%`}}/></div><span>{Math.round(p * 100)}%{u?.charging?.until_s !== undefined ? ` · done ${mmss(u.charging.until_s)}` : ''}</span></div>;})}
          {s.queue.length > 0 && <div className="muted small">Queue: {s.queue.join(', ')}</div>}
          {s.slots.length === 0 && s.queue.length === 0 && <div className="muted small">Idle</div>}
        </div>)}</div>
      </Panel>
      <Panel title="Return routes and stations" className="charge-map"><CityMap frame={frame} compact height={present ? 470 : 380} selected={selected} onSelect={setSelected}
        focus={frame.uavs.filter(u => u.rth || u.charging || u.advisory).map(u => u.uid)} showTrails={false}/></Panel>
      <Panel title="Return energy per UAV" className="return-panel">
        {!d ? <Empty>Loading…</Empty> : <table className="data">
          <thead><tr><th>UAV</th><th>State</th><th className="num">Remaining</th><th>Nearest station</th><th className="num">Distance</th><th className="num">Est. return energy</th><th className="num">Margin after return</th><th>Recharge</th></tr></thead>
          <tbody>{d.uavs.map((r: any) => <tr key={r.uid} className={r.uid === selected ? 'rec' : ''}>
            <td><button className="link" onClick={() => setSelected(r.uid)}>{r.uid}</button></td><td><Pill tone={STATE_TONE[r.state] ?? 'muted'}>{STATE_LABEL[r.state] ?? r.state}</Pill></td>
            <td className="num">{fmt(r.remaining_wh, 2)} Wh</td><td>{r.nearest_station}</td><td className="num">{fmt(r.distance_m, 0)} m</td>
            <td className="num">{fmt(r.predicted_return_wh, 3)} Wh</td><td className={'num ' + (r.margin_after_return_wh !== null && r.margin_after_return_wh < 0 ? 'neg' : '')}>{fmt(r.margin_after_return_wh, 2)} Wh</td>
            <td>{r.needs_recharge ? <Pill tone="warning">advised</Pill> : <span className="muted">—</span>}</td></tr>)}</tbody></table>}
        <p className="explain">Return energy = issued 60-s mean power × distance ÷ issued mean ground speed{d?.assumptions?.recharge_rule?.includes('kappa') ? ' × κ' : ''}. Margin after return = remaining − return − reserve.</p>
      </Panel>
      <Panel title="Active return recommendations" className="adv-panel">
        {!d || d.advisories.length === 0 ? <Empty>No recharge advisory yet.</Empty> : <ul className="req-list">{d.advisories.slice(0, present ? 7 : 10).map((a: any, i: number) => <li key={i} className="appear">
          <b>{mmss(a.t)}</b> {a.uid} → {a.station_id} <Pill tone="warning">{nice(a.kind)}</Pill><div className="muted small">remaining {fmt(a.remaining_wh, 2)} Wh · est. return {fmt(a.predicted_return_wh, 3)} Wh · reserve {fmt(a.reserve_wh, 2)} Wh · {fmt(a.distance_m, 0)} m</div></li>)}</ul>}
      </Panel>
      <Panel title="Interrupted, reassigned or censored missions" className="int-panel">
        {!d || d.interrupted_or_reassigned.length === 0 ? <Empty>None so far in this episode.</Empty> : <table className="data">
          <thead><tr><th>Request</th><th>UAV</th><th>Outcome</th><th className="num">Assigned</th><th className="num">Ended</th><th>Detail</th></tr></thead>
          <tbody>{d.interrupted_or_reassigned.map((m: any, i: number) => <tr key={i}><td>{m.request}</td><td>{m.uid}</td>
            <td><Pill tone={m.outcome === 'INTERRUPTED' ? 'critical' : m.outcome === 'ABORTED_REASSIGNED' ? 'warning' : 'muted'}>{nice(m.outcome)}</Pill></td>
            <td className="num">{mmss(m.assigned_s)}</td><td className="num">{m.ended_s !== null ? mmss(m.ended_s) : '—'}</td>
            <td className="small">{m.abort ? `aborted after ${fmt(m.abort.progress_m, 0)} m: ${nice(m.abort.reason)}; predicted margin ${fmt(m.abort.predicted_margin_wh, 2)} Wh; re-queued` :
              m.outcome.startsWith('CENSORED') ? 'outcome unknown (recording or telemetry ended)' : `remaining at end ${fmt(m.remaining_at_end_wh, 2)} Wh`}</td></tr>)}</tbody></table>}
      </Panel>
      {d && <Panel title="Declared simulation assumptions" className="assump-panel">
        <ul className="plain">{Object.entries(d.assumptions).map(([k, v]: any) => <li key={k}><b>{nice(k)}:</b> {String(v)}</li>)}</ul>
      </Panel>}
    </div>
  );
}
