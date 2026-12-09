import type {PageProps} from '../main';
import {fmt, useFetch} from '../api';
import {Sparkline} from '../charts';
import {Empty, Panel, Pill, Tile} from '../ui';

export function PerformancePage({frame, stats, present}: PageProps) {
  const {data: p} = useFetch<any>('/api/sc/performance', frame.t, 2000);
  const L = p?.live;
  const fr = frame.uavs.filter(u => u.forecast && u.forecast.origin_k !== null && !u.terminal);
  const fresh = fr.filter(u => u.forecast!.age_s === 0).length;
  const stored = p?.stored;
  return (
    <div className="perf-grid">
      <Panel title="Live measurements (this server and this browser)" evidence="live" className="perf-live">
        {!L ? <Empty>Loading…</Empty> : <>
          <div className="tiles tiles-5">
            <Tile label="Update latency p50" value={fmt(L.p50_ms, 1)} unit="ms" sub="step + frame + serialise + send"/>
            <Tile label="p95 / p99" value={`${fmt(L.p95_ms, 1)} / ${fmt(L.p99_ms, 1)}`} unit="ms"/>
            <Tile label="Maximum" value={fmt(L.max_ms, 1)} unit="ms"/>
            <Tile label="Deadline misses" value={L.deadline_misses} tone={L.deadline_misses ? 'warning' : 'good'} sub={`of ${L.updates} updates (1 s deadline)`}/>
            <Tile label="Dropped updates" value={`${L.dropped_updates} / ${stats.dropped}`} sub="server-skipped / browser sequence gaps" tone={L.dropped_updates || stats.dropped ? 'warning' : 'good'}/>
            <Tile label="Browser freshness p50" value={fmt(stats.freshness_ms_p50, 0)} unit="ms" sub={`p95 ${fmt(stats.freshness_ms_p95, 0)} ms`}/>
            <Tile label="Browser update rate" value={fmt(stats.update_rate_hz, 2)} unit="Hz"/>
            <Tile label="Server CPU" value={fmt(L.cpu_percent, 0)} unit="% of one core" sub={`system ${fmt(L.system_cpu_percent, 0)} %`}/>
            <Tile label="Server memory" value={fmt(L.rss_mb, 0)} unit="MB" sub={`growth ${fmt(L.rss_growth_mb, 1)} MB since start`}/>
            <Tile label="Active virtual UAVs" value={L.active_uavs} sub={`${fresh}/${fr.length} with a fresh forecast`}/>
          </div>
          <div className="two-col">
            <div><h3>Update latency, last {L.recent.length} updates (ms)</h3><Sparkline values={L.recent.map((r: any) => r.update_ms)} height={present ? 90 : 70} limit={1000 * 0.05}/>
              <p className="explain">Reference line at 50 ms. Breakdown p50: simulation step {fmt(L.step_ms_p50, 2)} ms · frame {fmt(L.frame_ms_p50, 2)} ms · JSON {fmt(L.serialize_ms_p50, 2)} ms · payload {fmt(L.payload_kb_p50, 1)} kB.</p></div>
            <div><h3>Forecast freshness</h3><p>{fresh} of {fr.length} replaying UAVs have a forecast issued at the current replay row. Others show the age of their last complete 30-s window. A stale forecast is shown with its age, never hidden.</p>
              <p className="explain">Forecasts come from the causal store written by the frozen models. The AI Forecasting Lab can re-run the models live and compare them with the store.</p></div>
          </div>
        </>}
      </Panel>
      <Panel title="Stored end-to-end benchmark" evidence="stored" className="perf-stored">
        {!stored ? <Empty>Loading…</Empty> : stored.status ? <Empty>{stored.status}</Empty> : <>
          {stored.api_summary && <div className="table-scroll"><table className="data"><thead><tr><th>Virtual UAVs</th><th className="num">Updates</th><th className="num">p50</th><th className="num">p95</th><th className="num">p99</th><th className="num">Max</th>
            <th className="num">Browser freshness p50</th><th className="num">Deadline misses</th><th className="num">Dropped</th><th className="num">CPU (% core)</th><th className="num">Peak RSS</th><th className="num">RSS growth</th></tr></thead>
            <tbody>{stored.api_summary.map((r: any) => <tr key={r.run}><td>{r.uavs}{r.mode ? ` · ${r.mode}` : ''}</td><td className="num">{r.updates}</td><td className="num">{fmt(r.p50_ms, 1)} ms</td><td className="num">{fmt(r.p95_ms, 1)} ms</td>
              <td className="num">{fmt(r.p99_ms, 1)} ms</td><td className="num">{fmt(r.max_ms, 1)} ms</td><td className="num">{fmt(r.browser_freshness_ms_p50, 0)} ms</td><td className="num">{r.deadline_misses}</td><td className="num">{r.dropped}</td>
              <td className="num">{fmt(r.server_cpu_pct_of_one_core, 0)}</td><td className="num">{fmt(r.peak_rss_mb, 0)} MB</td><td className="num">{fmt(r.rss_growth_mb, 1)} MB</td></tr>)}</tbody></table></div>}
          {stored.paced_summary && <><h3>Paced workloads</h3><div className="table-scroll"><table className="data"><thead><tr><th>Run</th><th className="num">Duration</th><th className="num">UAVs</th><th className="num">p50</th><th className="num">p99</th><th className="num">Deadline misses</th><th className="num">Dropped</th><th className="num">RSS growth</th></tr></thead>
            <tbody>{stored.paced_summary.map((r: any) => <tr key={r.run}><td>{r.run}</td><td className="num">{fmt(r.duration_min, 0)} min</td><td className="num">{r.uavs}</td><td className="num">{fmt(r.p50_ms, 1)} ms</td><td className="num">{fmt(r.p99_ms, 1)} ms</td>
              <td className="num">{r.deadline_misses}</td><td className="num">{r.dropped}</td><td className="num">{fmt(r.rss_growth_mb, 1)} MB</td></tr>)}</tbody></table></div></>}
        </>}
        <p className="explain">Stored measurements come from scripts/smart_city/exp84_performance.py on this machine (CPU only). Live values above are this session's own measurements and are not substituted for them.</p>
      </Panel>
      {stored?.previous_application_EXP67 && <Panel title="Previous prototype application, for reference" evidence="stored" className="perf-prev">
        <div className="table-scroll"><table className="data"><thead><tr><th>Run</th><th className="num">Agents</th><th className="num">On time</th><th className="num">Freshness p50</th><th className="num">Freshness p95</th><th className="num">Server p50</th><th className="num">CPU (% core)</th></tr></thead>
          <tbody>{stored.previous_application_EXP67.map((r: any) => <tr key={r.run}><td>{r.run}</td><td className="num">{r.agents}</td><td className="num">{fmt(r.on_time_pct, 1)} %</td><td className="num">{fmt(r.freshness_api_ms_p50, 1)} ms</td>
            <td className="num">{fmt(r.freshness_api_ms_p95, 1)} ms</td><td className="num">{fmt(r.server_processing_ms_p50, 1)} ms</td><td className="num">{fmt(r.server_cpu_pct_of_one_core, 0)}</td></tr>)}</tbody></table></div>
        <p className="explain"><Pill tone="info">Different application</Pill> The previous prototype re-ran model inference for every agent and update. Not directly comparable with the store-backed fleet updates here.</p>
      </Panel>}
    </div>
  );
}
