import type {PageProps} from '../main';
import {downloadCsv, fmt, useFetch} from '../api';
import {Sparkline} from '../charts';
import {Card, DownloadButton, Kpi, Loading, Pill} from '../ui';

export function PerformancePage({frame, stats, present}: PageProps) {
  const {data: p} = useFetch<any>('/api/sc/performance', frame.t, 2000);
  const L = p?.live;
  const fr = frame.uavs.filter(u => u.forecast && u.forecast.origin_k !== null && !u.terminal);
  const fresh = fr.filter(u => u.forecast!.age_s === 0).length;
  const stored = p?.stored;
  return (
    <div className="perf-layout">
      <Card title="Live instrumentation" evidence="live" className="perf-live" sub="This server process and this browser since start; not a benchmark result">
        {!L ? <Loading/> : <>
          <div className="kpi-band">
            <Kpi label="Server update p50" value={fmt(L.p50_ms, 1)} unit="ms" sub="step + frame + serialise + send"/>
            <Kpi label="p95 / p99 / max" value={`${fmt(L.p95_ms, 1)} / ${fmt(L.p99_ms, 1)} / ${fmt(L.max_ms, 1)}`} unit="ms"/>
            <Kpi label="Deadline misses" value={L.deadline_misses} tone={L.deadline_misses ? 'warning' : 'good'} sub={`of ${L.updates} updates (1-s deadline)`}/>
            <Kpi label="Dropped updates" value={`${L.dropped_updates} / ${stats.dropped}`} sub="server-skipped / browser gaps" tone={L.dropped_updates || stats.dropped ? 'warning' : 'good'}/>
            <Kpi label="Browser freshness p50 / p95" value={`${fmt(stats.freshness_ms_p50, 0)} / ${fmt(stats.freshness_ms_p95, 0)}`} unit="ms" sub={`update rate ${fmt(stats.update_rate_hz, 2)} Hz`}/>
            <Kpi label="Server CPU / memory" value={`${fmt(L.cpu_percent, 0)} % · ${fmt(L.rss_mb, 0)} MB`} sub={`growth ${fmt(L.rss_growth_mb, 1)} MB since start`}/>
            <Kpi label="Fleet / fresh forecasts" value={`${L.active_uavs} / ${fresh}`} sub={`${fr.length} replaying UAVs with a window`}/>
          </div>
          <div className="two-col">
            <div><h3>Server update time, last {L.recent.length} updates (ms)</h3><Sparkline values={L.recent.map((r: any) => r.update_ms)} height={present ? 80 : 64} limit={50} label="Server update time sparkline"/>
              <p className="explain">Reference line at 50 ms. p50 breakdown: step {fmt(L.step_ms_p50, 2)} ms · frame {fmt(L.frame_ms_p50, 2)} ms · JSON {fmt(L.serialize_ms_p50, 2)} ms · payload {fmt(L.payload_kb_p50, 1)} kB.</p></div>
            <div><h3>Forecast freshness</h3><p className="small">{fresh} of {fr.length} replaying UAVs have a forecast issued at the current replay row; the others show the age of their last complete 30-s window. A stale forecast is shown with its age, never hidden.</p>
              <p className="explain">Fleet updates read the causal forecast store written by the frozen models; they do not re-run inference. The AI Forecasting Lab re-runs the models live on request.</p></div>
          </div>
        </>}
      </Card>
      <Card title="Stored end-to-end CPU benchmark" evidence="stored" className="perf-stored" sub="scripts/smart_city/exp84_performance.py on this machine, CPU only"
        actions={stored?.api_summary && <DownloadButton onClick={() => downloadCsv('exp84_api_summary', stored.api_summary)}/>}>
        {!stored ? <Loading/> : stored.status ? <p className="muted">{stored.status}</p> : <>
          {stored.api_summary && <div className="table-scroll"><table className="data"><thead><tr><th>Virtual UAVs</th><th className="num">Updates</th><th className="num">p50</th><th className="num">p95</th><th className="num">p99</th><th className="num">Max</th>
            <th className="num">Browser freshness p50</th><th className="num">Deadline misses</th><th className="num">Dropped</th><th className="num">CPU (% core)</th><th className="num">Peak RSS</th><th className="num">RSS growth</th></tr></thead>
            <tbody>{stored.api_summary.map((r: any) => <tr key={r.run}><td>{r.uavs}{r.mode ? ` · ${r.mode}` : ''}</td><td className="num">{r.updates}</td><td className="num">{fmt(r.p50_ms, 1)} ms</td><td className="num">{fmt(r.p95_ms, 1)} ms</td>
              <td className="num">{fmt(r.p99_ms, 1)} ms</td><td className="num">{fmt(r.max_ms, 1)} ms</td><td className="num">{fmt(r.browser_freshness_ms_p50, 0)} ms</td><td className="num">{r.deadline_misses}</td><td className="num">{r.dropped}</td>
              <td className="num">{fmt(r.server_cpu_pct_of_one_core, 0)}</td><td className="num">{fmt(r.peak_rss_mb, 0)} MB</td><td className="num">{fmt(r.rss_growth_mb, 1)} MB</td></tr>)}</tbody></table></div>}
          {stored.paced_summary && <><h3>Paced 20-UAV workloads</h3><div className="table-scroll"><table className="data"><thead><tr><th>Run</th><th className="num">Duration</th><th className="num">UAVs</th><th className="num">p50</th><th className="num">p99</th><th className="num">Deadline misses</th><th className="num">Dropped</th><th className="num">RSS growth</th></tr></thead>
            <tbody>{stored.paced_summary.map((r: any) => <tr key={r.run}><td>{r.run}</td><td className="num">{fmt(r.duration_min, 0)} min</td><td className="num">{r.uavs}</td><td className="num">{fmt(r.p50_ms, 1)} ms</td><td className="num">{fmt(r.p99_ms, 1)} ms</td>
              <td className="num">{r.deadline_misses}</td><td className="num">{r.dropped}</td><td className="num">{fmt(r.rss_growth_mb, 1)} MB</td></tr>)}</tbody></table></div></>}
        </>}
        <p className="explain">Stored values were measured with the interface of that phase. The live values above are this session's own measurements and are never substituted for them.</p>
      </Card>
      {stored?.previous_application_EXP67 && <Card title="Previous prototype application (reference only)" evidence="stored" className="perf-prev">
        <div className="table-scroll"><table className="data"><thead><tr><th>Run</th><th className="num">Agents</th><th className="num">On time</th><th className="num">Freshness p50</th><th className="num">Freshness p95</th><th className="num">Server p50</th><th className="num">CPU (% core)</th></tr></thead>
          <tbody>{stored.previous_application_EXP67.map((r: any) => <tr key={r.run}><td>{r.run}</td><td className="num">{r.agents}</td><td className="num">{fmt(r.on_time_pct, 1)} %</td><td className="num">{fmt(r.freshness_api_ms_p50, 1)} ms</td>
            <td className="num">{fmt(r.freshness_api_ms_p95, 1)} ms</td><td className="num">{fmt(r.server_processing_ms_p50, 1)} ms</td><td className="num">{fmt(r.server_cpu_pct_of_one_core, 0)}</td></tr>)}</tbody></table></div>
        <p className="explain"><Pill tone="info">Different application</Pill> The previous prototype re-ran model inference for every agent and update; not comparable with the store-backed fleet updates.</p>
      </Card>}
    </div>
  );
}
