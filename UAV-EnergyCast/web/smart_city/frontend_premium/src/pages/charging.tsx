import type {PageProps} from '../main';
import {downloadCsv, fmt, mmss, nice, STATE_LABEL, STATE_TONE, useFetch} from '../api';
import {CityMap} from '../map';
import {Card, DownloadButton, Empty, Kpi, Loading, Pill} from '../ui';

export function ChargingPage({frame, selected, setSelected, present}: PageProps) {
  const {data: d, error} = useFetch<any>(`/api/sc/session/${frame.session}/charging`, frame.t, 900);
  const charging = frame.uavs.filter(u => u.charging);
  return (
    <div className="charge-layout">
      <div className="kpi-band" aria-label="Charging overview">
        <Kpi label="Charging now" value={charging.filter(u => !u.charging!.queued).length} tone={charging.length ? 'warning' : undefined}/>
        <Kpi label="Queued for a slot" value={charging.filter(u => u.charging!.queued).length}/>
        <Kpi label="Returning" value={frame.uavs.filter(u => u.rth).length}/>
        <Kpi label="Recharge advisories" value={d?.counts.advisories ?? '—'} sub="this episode"/>
        <Kpi label="Charge sessions" value={d?.counts.charge_sessions ?? '—'} sub="this episode"/>
      </div>
      <Card title="Stations" className="c-stations">
        <div className="station-cards">{frame.stations.map(s => <div key={s.id} className="station-card">
          <div className="st-head"><b>{s.id}</b><Pill tone={s.slots.length < s.capacity ? 'good' : 'warning'}>{s.slots.length < s.capacity ? `${s.capacity - s.slots.length} of ${s.capacity} slots free` : 'all slots busy'}</Pill></div>
          <div className="muted small">full charge {fmt(s.charge_s, 0)} s (declared) · at ({fmt(s.xy[0], 0)}, {fmt(s.xy[1], 0)}) m</div>
          {s.slots.map(uid => {const u = frame.uavs.find(x => x.uid === uid); const p = u?.charging?.progress ?? 0;
            return <div key={uid} className="slot"><button className="link" onClick={() => setSelected(uid)}>{uid}</button>
              <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(p * 100)} aria-label={`${uid} charging progress`}><div style={{width: `${p * 100}%`}}/></div>
              <span className="num small">{Math.round(p * 100)}%{u?.charging?.until_s !== undefined ? ` · done ${mmss(u.charging.until_s)}` : ''}</span></div>;})}
          {s.queue.length > 0 && <div className="small">Queue: {s.queue.join(', ')}</div>}
          {s.slots.length === 0 && s.queue.length === 0 && <div className="muted small">Idle</div>}
        </div>)}</div>
      </Card>
      <Card title="Return routes and stations" className="c-map" sub="Return routes are drawn as dashed lines; schematic coordinates.">
        <CityMap frame={frame} compact height={present ? 420 : 380} selected={selected} onSelect={setSelected} focus={frame.uavs.filter(u => u.rth || u.charging || u.advisory).map(u => u.uid)} showTrails={false} legend={false} initialFit/>
      </Card>
      <Card title="Return energy per UAV" className="c-return" actions={d && <DownloadButton onClick={() => downloadCsv(`return_energy_t${frame.t}`, d.uavs)}/>}>
        {error && !d ? <Empty icon="crit">{error}</Empty> : !d ? <Loading/> : <div className="table-scroll"><table className="data">
          <thead><tr><th>UAV</th><th>State</th><th className="num">Remaining</th><th>Nearest station</th><th className="num">Distance</th><th className="num">Est. return energy</th><th className="num">Margin after return</th><th>Recharge</th></tr></thead>
          <tbody>{d.uavs.map((r: any) => <tr key={r.uid} className={r.uid === selected ? 'focus' : ''}>
            <td><button className="link" onClick={() => setSelected(r.uid)}>{r.uid}</button></td><td><Pill tone={STATE_TONE[r.state] ?? 'muted'}>{STATE_LABEL[r.state] ?? r.state}</Pill></td>
            <td className="num">{fmt(r.remaining_wh, 2)} Wh</td><td>{r.nearest_station}</td><td className="num">{fmt(r.distance_m, 0)} m</td>
            <td className="num">{fmt(r.predicted_return_wh, 3)} Wh</td><td className={'num ' + (r.margin_after_return_wh !== null && r.margin_after_return_wh < 0 ? 'neg' : '')}>{fmt(r.margin_after_return_wh, 2)} Wh</td>
            <td>{r.needs_recharge ? <Pill tone="warning">advised</Pill> : <span className="muted">—</span>}</td></tr>)}</tbody></table></div>}
        <p className="explain">Return energy = issued 60-s mean power × distance ÷ issued mean ground speed{d?.assumptions?.recharge_rule?.includes('kappa') ? ' × κ' : ''}. Margin after return = remaining − return − reserve. No charger efficiency or battery capacity is modelled.</p>
      </Card>
      <Card title="Return recommendations" className="c-adv">
        {!d ? <Loading rows={2}/> : d.advisories.length === 0 ? <Empty icon="ok">No recharge advisory yet.</Empty> : <ul className="req-list">{d.advisories.slice(0, present ? 6 : 10).map((a: any, i: number) => <li key={i} className="appear">
          <b className="num">{mmss(a.t)}</b> {a.uid} → {a.station_id} <Pill tone="warning">{nice(a.kind)}</Pill><div className="muted small">remaining {fmt(a.remaining_wh, 2)} Wh · est. return {fmt(a.predicted_return_wh, 3)} Wh · reserve {fmt(a.reserve_wh, 2)} Wh · {fmt(a.distance_m, 0)} m</div></li>)}</ul>}
      </Card>
      <Card title="Interrupted, reassigned or censored missions" className="c-int">
        {!d ? <Loading rows={2}/> : d.interrupted_or_reassigned.length === 0 ? <Empty icon="ok">None so far in this episode.</Empty> : <div className="table-scroll"><table className="data">
          <thead><tr><th>Request</th><th>UAV</th><th>Outcome</th><th className="num">Assigned</th><th className="num">Ended</th><th>Detail</th></tr></thead>
          <tbody>{d.interrupted_or_reassigned.map((m: any, i: number) => <tr key={i}><td>{m.request}</td><td>{m.uid}</td>
            <td><Pill tone={m.outcome === 'INTERRUPTED' ? 'critical' : m.outcome === 'ABORTED_REASSIGNED' ? 'warning' : 'muted'} icon={m.outcome.startsWith('CENSORED') ? 'censor' : undefined}>{nice(m.outcome)}</Pill></td>
            <td className="num">{mmss(m.assigned_s)}</td><td className="num">{m.ended_s !== null ? mmss(m.ended_s) : '—'}</td>
            <td className="small">{m.abort ? `aborted after ${fmt(m.abort.progress_m, 0)} m: ${nice(m.abort.reason)}; predicted margin ${fmt(m.abort.predicted_margin_wh, 2)} Wh; re-queued` :
              m.outcome.startsWith('CENSORED') ? 'outcome unknown (recording or telemetry ended)' : `remaining at end ${fmt(m.remaining_at_end_wh, 2)} Wh`}</td></tr>)}</tbody></table></div>}
      </Card>
      {d && <Card title="Declared simulation assumptions" className="c-assump">
        <dl className="assumptions">{Object.entries(d.assumptions).map(([k, v]: any) => <div key={k}><dt>{nice(k)}</dt><dd>{String(v)}</dd></div>)}</dl>
      </Card>}
    </div>
  );
}
