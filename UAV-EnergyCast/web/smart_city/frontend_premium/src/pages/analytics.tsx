import {useMemo, useState} from 'react';
import type {PageProps} from '../main';
import {downloadCsv, fmt, methodVar, nice, useFetch} from '../api';
import {DotBars, ForestPlot, Legend, LineChart} from '../charts';
import type {Pt} from '../charts';
import {Card, DownloadButton, ErrorState, Loading, Pill, Segmented} from '../ui';

const MODEL_METHOD: Record<string, string> = {'Source-selected MA': 'MovingAverage', 'Power-CS ensemble': 'Power_CS', 'Power-TCN': 'Independent_TCNs', 'Speed-TCN': 'Independent_TCNs',
  'Source-Selected Speed Model': 'Independent_EM', 'CEM-Net (CEM-Integrated)': 'CEM_Net', 'ACEM-Net': 'ACEM_Net', 'Residual TCN (selected MA anchor, local scale)': 'Residual_TCN'};
const SHORT: Record<string, string> = {'CEM-Net (CEM-Integrated)': 'CEM-Net', 'Residual TCN (selected MA anchor, local scale)': 'Residual TCN', 'Source-selected MA': 'Moving Average',
  'Power-CS ensemble': 'Power-CS', 'Source-Selected Speed Model': 'Source-selected speed model'};
const col = (m: string) => MODEL_METHOD[m] ? methodVar(MODEL_METHOD[m]) : 'var(--text-secondary)';
const BUDGET_METHOD: Record<string, string> = {MA: 'MovingAverage', Power_CS: 'Power_CS', Independent_TCNs: 'Independent_TCNs', D_plus_L: 'Independent_EM', ACEM_Net: 'ACEM_Net', RES_local: 'Residual_TCN'};
const SECTIONS = [['forecast', 'Five horizons'], ['folds', 'LOUO / LOSO folds'], ['budget', 'Local allowance'], ['intervals', 'Intervals'], ['missions', 'Completion–risk'],
  ['tradeoff', 'Trade-off curves'], ['charging', 'Charging'], ['independent', 'Independent cohort']] as const;

export function AnalyticsPage({present, params, scen}: PageProps) {
  const pl = (p: string) => scen?.labels?.[p] ?? nice(p);
  const [retry, setRetry] = useState(0);
  const {data: a, error} = useFetch<any>('/api/sc/analytics', retry, 0);
  const [dir, setDir] = useState(params.get('dir') ?? 'AMOVFLY_to_M100D');
  const [cohort, setCohort] = useState(params.get('cohort') ?? 'source_test');
  const [metric, setMetric] = useState<'mae' | 'rmse'>('mae');
  const [stratum, setStratum] = useState(params.get('stratum') ?? 'AMOVFLY_within');
  const section = params.get('section');
  const hz = useMemo(() => a?.horizons?.rows.filter((r: any) => r.direction === dir && r.split === cohort) ?? [], [a, dir, cohort]);
  if (error && !a) return <ErrorState message={error} onRetry={() => setRetry(retry + 1)}/>;
  if (!a) return <Loading label="Loading stored results…" rows={5}/>;
  const show = (s: string) => !section || section === s || section.split(',').includes(s);
  const hzChart = (target: string, key: 'end' | 'cum', title: string, unit: string) => {
    const rows = hz.filter((r: any) => r.target === target);
    const models = [...new Set(rows.map((r: any) => r.model))] as string[];
    const series = models.map(m => ({id: m, label: SHORT[m] ?? m, color: col(m), dash: m === 'Persistence' ? '5 4' : undefined,
      points: rows.filter((r: any) => r.model === m).sort((x: any, y: any) => x.horizon_s - y.horizon_s).map((r: any) => [r.horizon_s, r[`${key}_${metric}`]] as Pt)}));
    return <LineChart title={title} series={series} xLabel="Forecast horizon (s)" yLabel={`${metric.toUpperCase()} (${unit})`} unit={unit} height={present ? 300 : 250} xDomain={[0, 60]} directLabels={false}
      marks={series.flatMap(s => s.points.filter((p: Pt) => p[1] !== null).map((p: Pt) => ({x: p[0], y: p[1] as number, color: s.color})))}/>;
  };
  const powerRows = hz.filter((r: any) => r.target === 'power_w');
  const pm = [...new Set(powerRows.map((r: any) => r.model))] as string[];
  const missions = a.missions?.rows.filter((r: any) => r.stratum === stratum) ?? [];
  const adv = a.missions?.advancement;
  const curves = a.missions?.curves?.filter((r: any) => r.stratum === stratum) ?? [];
  const folds = a.folds;
  const speedFolds = folds ? folds.rows.filter((r: any) => r.candidate_name === 'Speed-TCN' && r.reference_name === 'Constant speed' && r.study.startsWith('EXP57')) : [];
  const louo = speedFolds.filter((r: any) => r.protocol === 'LOUO'), loso = speedFolds.filter((r: any) => r.protocol === 'LOSO');
  const below = (rs: any[]) => rs.filter(r => r.ci95_high < 0).length;
  const cmp = folds ? (() => {
    const keys = [...new Set(folds.rows.map((r: any) => `${r.study}|${r.candidate_name}|${r.reference_name}|${r.metric}`))] as string[];
    return keys.map(k => {const [study, c, rf, metricName] = k.split('|'); const rs = folds.rows.filter((r: any) => r.study === study && r.candidate_name === c && r.reference_name === rf && r.metric === metricName);
      return {study, c, rf, metric: metricName, n: rs.length, favour: rs.filter((r: any) => r.ci95_high < 0).length, against: rs.filter((r: any) => r.ci95_low > 0).length,
        lower: rs.filter((r: any) => r.difference < 0).length};});
  })() : [];
  return (
    <div className="analytics-layout">
      {!section && <nav className="section-nav card" aria-label="Analytics sections">{SECTIONS.map(([id, label]) => <a key={id} href={`#an-${id}`} onClick={e => {e.preventDefault(); document.getElementById(`an-${id}`)?.scrollIntoView({behavior: document.documentElement.classList.contains('reduced-motion') ? 'auto' : 'smooth'});}}>{label}</a>)}</nav>}
      {show('forecast') && <Card id="an-forecast" title="Five-horizon forecasting accuracy" evidence="historical" className="an-forecast"
        sub="Macro-flight errors. Power and speed at the horizon endpoint; energy and path length cumulative from the origin."
        actions={<>
          <select value={dir} onChange={e => setDir(e.target.value)} aria-label="Model direction"><option value="AMOVFLY_to_M100D">Trained on AMOVFLY</option><option value="M100D_to_AMOVFLY">Trained on M100D</option></select>
          <select value={cohort} onChange={e => setCohort(e.target.value)} aria-label="Cohort"><option value="source_test">Source-domain test flights</option><option value="target_test">Cross-dataset target flights</option></select>
          <Segmented size="sm" label="Error metric" value={metric} onChange={setMetric} options={[{v: 'mae', label: 'MAE'}, {v: 'rmse', label: 'RMSE'}]}/>
          <DownloadButton onClick={() => downloadCsv(`five_horizon_${dir}_${cohort}`, hz)}/></>}>
        <p className="explain">{a.horizons.cohorts[cohort]}. Source: {a.horizons.source}.</p>
        <Legend items={[...new Set(hz.map((r: any) => r.model))].map((m: any) => ({label: SHORT[m] ?? m, color: col(m), dash: m === 'Persistence'}))}/>
        <div className="chart-grid">
          <div className="card chart-card">{hzChart('power_w', 'end', 'Electrical power', 'W')}</div>
          <div className="card chart-card">{hzChart('hspeed_mps', 'end', 'Horizontal ground speed', 'm/s')}</div>
          <div className="card chart-card">{hzChart('power_w', 'cum', 'Cumulative energy', 'Wh')}</div>
          <div className="card chart-card">{hzChart('hspeed_mps', 'cum', 'Cumulative path length', 'm')}</div>
        </div>
        <h3>Power MAE / RMSE (W) by horizon</h3>
        <div className="table-scroll"><table className="data"><thead><tr><th>Model</th>{[1, 5, 10, 30, 60].map(h => <th key={h} className="num">{h} s</th>)}<th className="num">Flights</th><th className="num">Origins</th></tr></thead>
          <tbody>{pm.map(m => <tr key={m}><td><i className="swatch" style={{background: col(m)}}/>{SHORT[m] ?? m}</td>{[1, 5, 10, 30, 60].map(h => {const r = powerRows.find((x: any) => x.model === m && x.horizon_s === h);
            return <td key={h} className="num">{r ? `${fmt(r.end_mae, 1)} / ${fmt(r.end_rmse, 1)}` : '—'}</td>;})}<td className="num">{powerRows.find((x: any) => x.model === m)?.flights}</td><td className="num">{powerRows.find((x: any) => x.model === m)?.origins}</td></tr>)}</tbody></table></div>
      </Card>}
      {show('folds') && folds && <Card id="an-folds" title="Leave-one-UAV-out and leave-one-scenario-out folds, 60-s path length" evidence="historical" className="an-folds"
        sub={`Speed-TCN minus constant speed: 95% CI below zero in LOUO ${below(louo)}/${louo.length} and LOSO ${below(loso)}/${loso.length} folds`}
        actions={<DownloadButton onClick={() => downloadCsv('fold_comparisons_60s', folds.rows)}/>}>
        <ForestPlot title="Speed-TCN − constant speed, 60-s path-length MAE (paired flight bootstrap)" unit="m" xLabel="Difference in 60-s path-length MAE (m); negative favours Speed-TCN"
          rows={speedFolds.map((r: any) => ({label: `${r.protocol} · ${r.held_out} (n=${r.n_flights})`, group: r.protocol, d: r.difference, lo: r.ci95_low, hi: r.ci95_high, n: r.n_flights, color: methodVar('Independent_TCNs')}))}
          note={<>{folds.direction}. Each test flight is held out once per protocol. {folds.exposure}.</>}/>
        <h3>All stored fold comparisons</h3>
        <div className="table-scroll"><table className="data"><thead><tr><th>Study</th><th>Candidate</th><th>Reference</th><th>Metric (60 s)</th><th className="num">Folds</th><th className="num">Candidate lower</th><th className="num">CI below 0</th><th className="num">CI above 0</th></tr></thead>
          <tbody>{cmp.map(r => <tr key={r.study + r.c + r.rf + r.metric}><td className="small">{r.study.split(' (')[0]}</td><td>{r.c}</td><td>{r.rf}</td><td className="small">{r.metric.replace('_mae_', ' MAE ').replace('_60s', '').replace('_m', ' (m)').replace('_wh', ' (Wh)')}</td>
            <td className="num">{r.n}</td><td className="num">{r.lower}</td><td className="num">{r.favour}</td><td className={'num' + (r.against ? ' neg' : '')}>{r.against}</td></tr>)}</tbody></table></div>
        <p className="explain"><b>Limits kept visible.</b> {folds.selection_limitation}. Rules fixed before the fold studies: {Object.values(folds.rules ?? {}).join(' · ')}</p>
      </Card>}
      {show('budget') && a.local_budget && <Card id="an-budget" title="Local energy-allowance distance" evidence="historical" className="an-budget"
        actions={<DownloadButton onClick={() => downloadCsv('local_budget_metrics', a.local_budget.rows)}/>}>
        <BudgetTable rows={a.local_budget.rows} dir={dir}/>
        <p className="explain">{a.local_budget.source}; all forecast origins of the source-domain test flights; allowances are quantiles of the development 60-s energy (q0.25, q0.5, q0.75). Optimistic error = mean overestimate of the threshold distance.</p>
      </Card>}
      {show('intervals') && a.intervals && <Card id="an-intervals" title="Interval coverage and width (nominal 90%)" evidence="historical" className="an-int"
        actions={<DownloadButton onClick={() => downloadCsv('interval_metrics', a.intervals.rows)}/>}>
        <IntervalTable rows={a.intervals.rows} dir={dir}/>
        <p className="explain">{a.intervals.source}. Marginal conformal intervals per horizon. Coverage below 0.90 on cross-dataset flights is a calibration limit of the transfer setting.</p>
      </Card>}
      {show('missions') && a.missions && <Card id="an-missions" title="Mission completion and reserve violations" evidence="exploratory_new" className="an-missions"
        actions={<><select value={stratum} onChange={e => setStratum(e.target.value)} aria-label="Stratum">{['AMOVFLY_within', 'M100D_within', 'AMOVFLY_to_M100D_transfer', 'M100D_to_AMOVFLY_transfer'].map(s => <option key={s} value={s}>{s.replace(/_/g, ' ')}</option>)}</select>
          <DownloadButton onClick={() => downloadCsv(`mission_metrics_${stratum}`, missions)}/></>}>
        <p className="explain">{a.missions.source}. Completion = share of all requests completed above the reserve. Violation rate = share of truth-evaluable assignments interrupted or finished below the reserve; censored missions are excluded.</p>
        {adv && <div className="pill-row">{Object.entries(adv.candidates).map(([c, v]: any) => <Pill key={c} tone={v.decision === 'ADVANCES' ? 'good' : v.decision === 'PARTIAL' ? 'warning' : 'critical'}>{pl(c)}: {v.decision === 'FAIL' ? 'did not meet the advancement criteria' : v.decision}</Pill>)}
          <Pill tone="info">Application default: {pl(adv.application_default)}</Pill></div>}
        <div className="two-col">
          <DotBars title="Completion rate (all requests)" unit="" digits={3} max={1} rows={missions.map((r: any) => ({label: pl(r.policy), value: r.completion_rate, color: methodVar(r.policy), highlight: r.policy === adv?.application_default}))}/>
          <DotBars title="Reserve-violation rate (truth-evaluable assignments)" unit="" digits={3} rows={missions.map((r: any) => ({label: `${pl(r.policy)} (${r.reserve_violations}/${r.truth_evaluable})`, value: r.violation_rate, color: methodVar(r.policy), highlight: r.policy === adv?.application_default}))}/>
        </div>
      </Card>}
      {show('tradeoff') && curves.length > 0 && <Card id="an-tradeoff" title="Assignment–violation trade-off of the risk-aware variants" evidence="exploratory_new" className="an-curves"
        actions={<DownloadButton onClick={() => downloadCsv(`risk_coverage_${stratum}`, curves)}/>}>
        <div className="two-col">
          <div className="card chart-card"><Legend items={['RiskAware_Selected', 'RiskAware_MA'].map(p => ({label: pl(p), color: p === 'RiskAware_MA' ? methodVar('MovingAverage') : methodVar('Reliability_Selected')}))}/>
            <LineChart title="Violation rate against assignment rate (points ordered by q)" xLabel="Assignment rate" yLabel="Violation rate" height={present ? 300 : 260} xStep={0.001}
            series={['RiskAware_Selected', 'RiskAware_MA'].map(p => ({id: p, label: pl(p), color: p === 'RiskAware_MA' ? methodVar('MovingAverage') : methodVar('Reliability_Selected'),
              nolabel: true, points: curves.filter((r: any) => r.base_policy === p).sort((x: any, y: any) => x.q - y.q).map((r: any) => [r.assignment_rate, r.violation_rate] as Pt)}))}
            marks={curves.map((r: any) => ({x: r.assignment_rate, y: r.violation_rate, color: r.base_policy === 'RiskAware_MA' ? methodVar('MovingAverage') : methodVar('Reliability_Selected'), label: [0.5, 0.9, 0.99].includes(r.q) ? `q ${r.q}` : ''}))}/></div>
          <div className="table-scroll"><table className="data"><thead><tr><th>Policy</th><th className="num">q</th><th className="num">Assigned</th><th className="num">Violation rate</th><th className="num">Completion</th><th className="num">False rejection</th></tr></thead>
            <tbody>{curves.slice().sort((x: any, y: any) => x.base_policy.localeCompare(y.base_policy) || x.q - y.q).map((r: any) => <tr key={r.base_policy + r.q}><td>{pl(r.base_policy)}</td><td className="num">{r.q}</td>
              <td className="num">{fmt(r.assignment_rate, 3)}</td><td className="num">{fmt(r.violation_rate, 3)} ({r.reserve_violations}/{r.truth_evaluable})</td><td className="num">{fmt(r.completion_rate, 3)}</td><td className="num">{fmt(r.false_rejection_rate, 3)}</td></tr>)}</tbody></table></div>
        </div>
        <p className="explain">q is the quantile level of the risk factor κ fitted on source-validation mission probes. q = 0.9 was fixed before evaluation; the curve is descriptive and was not used to choose q.</p>
      </Card>}
      {show('charging') && a.charging && <Card id="an-charging" title="Charging and reassignment" evidence="exploratory_new" className="an-charging"
        actions={<DownloadButton onClick={() => downloadCsv(`charging_${stratum}`, a.charging.rows.filter((r: any) => r.stratum === stratum))}/>}>
        <ChargingTable rows={a.charging.rows.filter((r: any) => r.stratum === stratum)} pl={pl}/>
        {a.charging.decision && <p className="explain">Rule fixed before scoring: {a.charging.decision.rule}. Result for {pl(a.charging.decision.policy)}: automatic reassignment {a.charging.decision.automatic_reassignment_enabled ? 'enabled' : 'not enabled'}.</p>}
      </Card>}
      {show('independent') && a.independent && <Card id="an-independent" title="Independent external cohort (60-s horizon)" evidence="independent" className="an-indep"
        actions={<DownloadButton onClick={() => downloadCsv('independent_cohort_metrics', a.independent.rows)}/>}>
        <IndepTable rows={a.independent.rows}/>
        <p className="explain">{a.independent.source}. Different aircraft and operator; read with caution (11 flights).</p>
      </Card>}
    </div>
  );
}

const BUDGET_LABEL: Record<string, string> = {Constant: 'Persistence (last value held)', MA: 'Moving Average', Power_CS: 'Power-CS', Independent_TCNs: 'Independent TCNs',
  D_plus_L: 'Independent energy–motion', ACEM_Net: 'ACEM-Net', RES_local: 'Residual TCN'};
const INDEP_LABEL: Record<string, string> = {V6_selected: 'ACEM-Net', E_speed_only: 'Speed-TCN', D_power_only: 'Power-TCN', J_speed: 'CEM-Net', J_power: 'CEM-Net',
  Downstream: 'Source-selected speed model', SelectedMA_speed: 'Moving Average', SelectedMA_power: 'Moving Average', Persistence: 'Persistence',
  Constant_power: 'Constant power', EXP24_StandardTCN: 'Standard power TCN (earlier stage)'};
const QTY_LABEL: Record<string, string> = {endpoint_power_w: 'Power at the horizon (W)', endpoint_speed_mps: 'Ground speed at the horizon (m/s)', energy_wh: 'Cumulative energy (Wh)', distance_m: 'Path length (m)'};
const COHORT_LABEL: Record<string, string> = {source_test: 'Source-domain test', target_test: 'Cross-dataset transfer'};
function BudgetTable({rows, dir}: {rows: any[]; dir: string}) {
  const r = rows.filter(x => x.direction === dir && x.split === 'source_test' && x.budget.startsWith('q'));
  const methods = [...new Set(r.map(x => x.method))];
  const budgets = ['q0.25', 'q0.5', 'q0.75'];
  return <div className="table-scroll"><table className="data"><thead><tr><th>Method</th>{budgets.map(b => <th key={b} className="num">MAE at {b} ({fmt(r.find(x => x.budget === b)?.budget_wh, 2)} Wh)</th>)}<th className="num">Optimistic error at q0.5</th><th className="num">Flights</th></tr></thead>
    <tbody>{methods.map(m => <tr key={m}><td><i className="swatch" style={{background: BUDGET_METHOD[m] ? methodVar(BUDGET_METHOD[m]) : 'var(--text-secondary)'}}/>{BUDGET_LABEL[m] ?? m.replace(/_/g, ' ')}</td>
      {budgets.map(b => <td key={b} className="num">{fmt(r.find(x => x.method === m && x.budget === b)?.mae, 1)} m</td>)}<td className="num">{fmt(r.find(x => x.method === m && x.budget === 'q0.5')?.mean_optimistic_error, 1)} m</td>
      <td className="num">{r.find(x => x.method === m)?.flights}</td></tr>)}</tbody></table></div>;
}
function IntervalTable({rows, dir}: {rows: any[]; dir: string}) {
  const r = rows.filter(x => x.direction === dir && x.level === 0.9 && x.method === 'marginal_conformal');
  const targets = ['endpoint_power_w', 'endpoint_speed_mps', 'energy_wh', 'distance_m'];
  return <div className="table-scroll"><table className="data"><thead><tr><th>Cohort</th><th>Quantity</th>{[1, 5, 10, 30, 60].map(h => <th key={h} className="num">{h} s coverage / width</th>)}</tr></thead>
    <tbody>{['source_test', 'target_test'].flatMap(s => targets.map(t => <tr key={s + t}><td>{COHORT_LABEL[s]}</td><td>{QTY_LABEL[t]}</td>
      {[1, 5, 10, 30, 60].map(h => {const x = r.find(y => y.split === s && y.target === t && y.horizon_s === h); return <td key={h} className={'num' + (x && x.coverage_macro < 0.85 ? ' neg' : '')}>{x ? `${fmt(x.coverage_macro, 2)} / ${fmt(x.width_mean, x.width_mean < 1 ? 3 : 1)}` : '—'}</td>;})}</tr>))}</tbody></table></div>;
}
function ChargingTable({rows, pl}: {rows: any[]; pl: (p: string) => string}) {
  return <div className="table-scroll"><table className="data"><thead><tr><th>Policy</th><th>Variant</th><th className="num">Completion</th><th className="num">Violation rate</th><th className="num">Aborts</th><th className="num">Successful reassignments</th>
    <th className="num">Unnecessary aborts</th><th className="num">Charge sessions</th><th className="num">Idle exhaustions</th></tr></thead>
    <tbody>{rows.map(r => <tr key={r.policy + r.variant}><td>{pl(r.policy)}</td><td>{nice(r.variant)}</td><td className="num">{fmt(r.completion_rate, 3)}</td><td className="num">{fmt(r.violation_rate, 3)}</td>
      <td className="num">{r.aborts}</td><td className="num">{r.successful_reassignments}</td><td className="num">{r.unnecessary_aborts}</td><td className="num">{r.charge_sessions}</td><td className="num">{r.idle_exhaustions}</td></tr>)}</tbody></table></div>;
}
function IndepTable({rows}: {rows: any[]}) {
  const r = rows.filter(x => x.horizon_s === 60);
  return <div className="table-scroll"><table className="data"><thead><tr><th>Direction</th><th>Target</th><th>Model</th><th className="num">MAE at 60 s (W or m/s)</th><th className="num">Cumulative MAE (Wh or m)</th><th className="num">Flights</th></tr></thead>
    <tbody>{r.map((x, i) => <tr key={i}><td>{x.direction.replace(/_/g, ' ')}</td><td>{x.target === 'power_w' ? 'power (W) / energy (Wh)' : 'speed (m/s) / distance (m)'}</td><td>{INDEP_LABEL[x.model] ?? x.model.replace(/_/g, ' ')}</td>
      <td className="num">{fmt(x.endpoint_mae_macro, 2)}</td><td className="num">{fmt(x.cum_mae_macro, x.target === 'power_w' ? 3 : 1)}</td><td className="num">{x.flights}</td></tr>)}</tbody></table></div>;
}
