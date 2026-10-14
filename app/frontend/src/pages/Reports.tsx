import React, { useEffect, useState } from 'react';
import { Box, Download, FileText } from 'lucide-react';
import { api, downloadFile } from '../services/api';
import { AuditEntry, ClinicalReport, GlobalReport, ModelVersion, Run, Site, SiteReport, Task, User } from '../types';
import { ErrorNotice, Loading, PageHeader, StatusPill } from '../components/Common';
import { AssessmentsPage } from './Assessments';
import { LineChart, seriesColor } from '../components/LineChart';
import { RoundChart } from '../components/RunReport';
import {
  Badge, EmptyState, GateBadge, GateChecklist, KeyValues, maxEpsilon, operatingPoint, Section, TASK_LABELS,
} from '../components/SiteAdmin';
import { ACTION_LABELS, ALGORITHM_LABELS, date, dateTime, fmt, headlineMetric, METRIC_LABELS, pct, TASK_TITLES } from '../components/format';

const detailText = (detail: Record<string, unknown>) =>
  Object.entries(detail).map(([k, v]) => `${k.replace(/_/g, ' ')}: ${typeof v === 'object' ? JSON.stringify(v) : String(v)}`).join(' · ');

// ---------------------------------------------------------------------------------------------
// Site administrator: audit log tab (unchanged behaviour)
// ---------------------------------------------------------------------------------------------

const AuditLog: React.FC = () => {
  const [entries, setEntries] = useState<AuditEntry[] | null>(null);
  const [chain, setChain] = useState<{ intact: boolean; entries: number; first_broken_id: number | null } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { api.audit().then(setEntries).catch((e) => setError(e.message)); }, []);

  return (
    <div className="card stack">
      <div className="card-title" style={{ marginBottom: 0 }}>
        <h2>Audit log</h2>
        <button className="btn btn-small" onClick={() => api.verifyAudit().then(setChain).catch((e) => setError(e.message))}>
          Verify chain
        </button>
      </div>
      <p className="small secondary">
        Append-only. Each entry carries the hash of the one before it, so an edited or deleted entry breaks the chain.
      </p>
      {chain && (
        <div className={`notice ${chain.intact ? 'notice-ok' : 'notice-error'}`}>
          {chain.intact ? `Chain intact: ${chain.entries} entries verified.` : `Chain broken at entry #${chain.first_broken_id}.`}
        </div>
      )}
      <ErrorNotice error={error} />
      {!entries ? <Loading /> : entries.length === 0 ? <EmptyState title="No audit entries yet" /> : (
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th className="num">#</th><th>Time</th><th>User</th><th>Event</th><th>Target</th><th>Detail</th></tr></thead>
            <tbody>
              {entries.map((e) => (
                <tr key={e.id}>
                  <td className="num muted">{e.id}</td>
                  <td className="small nowrap">{dateTime(e.ts)}</td>
                  <td>{e.actor}</td>
                  <td>{ACTION_LABELS[e.action] || e.action}</td>
                  <td className="mono small">{e.target || ''}</td>
                  <td className="small muted">{Object.keys(e.detail).length ? JSON.stringify(e.detail) : ''}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------------------------
// Site administrator: one run's report
// ---------------------------------------------------------------------------------------------

const PerformanceBySite: React.FC<{ run: Run; names: Record<string, string> }> = ({ run, names }) => {
  const metric = headlineMetric(run.config.task);
  const progression = run.config.task === 'progression';
  // Runs from before validation-based thresholds only have recall at specificity 0.70.
  const atThreshold = operatingPoint(run.consortium).atThreshold;
  const sites = run.sites || {};
  return (
    <>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>Site</th><th className="num">{atThreshold ? 'Train / val. / test' : 'Train / test'}</th>
              <th className="num">{METRIC_LABELS[metric]}</th>
              {progression && <><th className="num">{atThreshold ? 'Recall' : 'Recall @ spec. 0.70'}</th><th className="num">Specificity</th></>}
              <th className="num" title="Same model trained on this site's data only">Trained alone</th><th className="num">Federated gain</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(sites).map(([siteId, m]) => {
              const op = operatingPoint(m);
              const federated = m[metric];
              const alone = m[`local_only_${metric}`];
              const gain = typeof federated === 'number' && typeof alone === 'number' ? federated - alone : null;
              return (
                <tr key={siteId}>
                  <td>{names[siteId] || siteId}</td>
                  <td className="num">{m.num_train}{m.num_val !== undefined && <> / {m.num_val}</>} / {m.num_test}</td>
                  <td className="num">{fmt(federated)}</td>
                  {progression && <><td className="num">{pct(op.recall, 1)}</td><td className="num">{pct(op.specificity, 1)}</td></>}
                  <td className="num">{fmt(alone)}</td>
                  <td className="num" style={{ color: gain === null ? undefined : gain >= 0 ? '#34d399' : '#f87171' }}>
                    {gain === null ? '-' : `${gain >= 0 ? '+' : ''}${(gain * 100).toFixed(1)} pts`}
                  </td>
                </tr>
              );
            })}
            {run.consortium && (() => {
              const op = operatingPoint(run.consortium);
              return (
                <tr>
                  <td><strong>Consortium (global model)</strong><span className="sub">Sample-weighted over all sites</span></td><td />
                  <td className="num"><strong>{fmt(run.consortium[metric])}</strong></td>
                  {progression && <><td className="num"><strong>{pct(op.recall, 1)}</strong></td><td className="num"><strong>{pct(op.specificity, 1)}</strong></td></>}
                  <td colSpan={2} />
                </tr>
              );
            })()}
          </tbody>
        </table>
      </div>
      <p className="small secondary">
        All figures are on each site's held-out test patients.
        {progression && run.decision_threshold !== undefined && (
          <> Decision threshold <strong>{pct(run.decision_threshold, 1)}</strong>, applied at every site: the lowest estimate that keeps
          specificity at 0.70 or more on the pooled validation patients.</>
        )}
        {run.calibration && <> Probabilities are calibrated on validation patients ({run.calibration.method === 'platt' ? 'Platt scaling' : 'temperature scaling'}).</>}
        {progression && run.consortium?.brier !== undefined && <> Brier score {fmt(run.consortium.brier)}, calibration error {fmt(run.consortium.ece)}.</>}
      </p>
      {run.fairness && (
        <div>
          <div className="kv-label" style={{ marginBottom: '0.3rem' }}>Recall on converters by group</div>
          <div className="table-wrap">
            <table className="table">
              <tbody>
                {Object.entries(run.fairness.recall_by_group).map(([group, recall]) => (
                  <tr key={group}>
                    <td>{group}</td>
                    <td className="num">{pct(recall)}</td>
                    <td className="num muted">{run.fairness!.positives_by_group[group]} converters</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="small secondary" style={{ marginTop: '0.3rem' }}>
            Recall gap across education bands:{' '}
            {run.fairness.education_recall_gap === null ? 'not enough converters to measure' : <strong>{(run.fairness.education_recall_gap * 100).toFixed(1)} pts</strong>}
            {' '}(target 10 pts or less). Test groups are small, so this figure is noisy.
          </p>
        </div>
      )}
    </>
  );
};

const PrivacySecurity: React.FC<{ run: Run; names: Record<string, string> }> = ({ run, names }) => {
  const cfg = run.config;
  const highest = maxEpsilon(run.sites as Record<string, Record<string, number | null>> | undefined);
  const blocked = Object.values(run.egress || {}).reduce((n, e) => n + e.blocked, 0);
  return (
    <>
      <KeyValues items={[
        ['Differential privacy', cfg.dp_enabled ? <Badge tone="green">DP-SGD on</Badge> : <Badge tone="amber">Off</Badge>],
        ['Noise multiplier', cfg.dp_enabled ? cfg.noise_multiplier : '-'],
        ['Clipping norm', cfg.dp_enabled ? cfg.clip_norm : '-'],
        ['Delta', cfg.dp_enabled ? cfg.delta : '-'],
        ['Epsilon budget', cfg.dp_enabled ? `≤ ${cfg.max_epsilon} per site` : '-'],
        ['Highest epsilon spent', highest === null ? '-' : (
          <span style={{ color: highest > cfg.max_epsilon ? '#f87171' : undefined }}>{fmt(highest, 2)}</span>
        )],
        ['Egress checks', run.egress ? (blocked ? <Badge tone="red">{blocked} blocked</Badge> : <Badge tone="green">No payload blocked</Badge>) : '-'],
      ]} />
      {(run.sites || run.egress) && (
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Site</th><th className="num">Epsilon spent</th><th className="num">Outbound payloads checked</th><th className="num">Blocked</th></tr></thead>
            <tbody>
              {cfg.site_ids.map((siteId) => {
                const eps = run.sites?.[siteId]?.epsilon;
                const egress = run.egress?.[siteId];
                return (
                  <tr key={siteId}>
                    <td>{names[siteId] || siteId}</td>
                    <td className="num">{typeof eps === 'number' ? fmt(eps, 2) : cfg.dp_enabled ? '-' : 'no DP'}</td>
                    <td className="num">{egress ? egress.payloads_sent : '-'}</td>
                    <td className="num" style={{ color: egress?.blocked ? '#f87171' : undefined }}>{egress ? egress.blocked : '-'}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <p className="small secondary">
        Patient records never leave a site. Every outbound payload is checked against an allow-list: only model updates and approved
        aggregate sums (feature statistics, calibration and threshold counts) can be sent; anything else is blocked and logged.
      </p>
    </>
  );
};

const RunAudit: React.FC<{ run: Run; entries: AuditEntry[] | null; error: string | null }> = ({ run, entries, error }) => {
  if (error) return <ErrorNotice error={`Could not load audit events: ${error}`} />;
  if (!entries) return <Loading what="Loading audit events" />;
  const related = entries.filter((e) => e.target === run.run_id || (run.model_version && e.target === run.model_version));
  if (related.length === 0) return <EmptyState title="No audit events for this run" />;
  return (
    <div className="table-wrap">
      <table className="table">
        <thead><tr><th>Time</th><th>User</th><th>Event</th><th>Target</th><th>Detail</th></tr></thead>
        <tbody>
          {related.map((e) => (
            <tr key={e.id}>
              <td className="small nowrap">{dateTime(e.ts)}</td>
              <td>{e.actor}</td>
              <td>{ACTION_LABELS[e.action] || e.action}</td>
              <td className="mono small">{e.target}</td>
              <td className="small muted">{detailText(e.detail)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};

const RunDetail: React.FC<{ run: Run; names: Record<string, string>; audit: AuditEntry[] | null; auditError: string | null }> = ({ run, names, audit, auditError }) => {
  const cfg = run.config;
  const finished = run.status !== 'running';
  return (
    <div className="card stack" style={{ gap: '1.1rem' }}>
      <div className="card-title" style={{ marginBottom: 0 }}>
        <div>
          <div className="stat-label">Training run report</div>
          <h2 className="mono">{run.run_id} <StatusPill status={run.status} /></h2>
        </div>
        <button className="btn btn-small" onClick={() => downloadFile(`${run.run_id}.json`, JSON.stringify(run, null, 2), 'application/json')}>
          <Download size={14} /> Download JSON
        </button>
      </div>
      {run.error && <div className="notice notice-error">{run.error}</div>}

      <Section title="1. Training summary">
        <KeyValues items={[
          ['Model', run.model_version ? <><span className="mono">{run.model_version}</span> {run.model_status && <StatusPill status={run.model_status} />}</> : finished ? 'No version stored' : 'Pending'],
          ['Task', TASK_LABELS[cfg.task]],
          ['Aggregation', ALGORITHM_LABELS[cfg.algorithm] || cfg.algorithm],
          ['Rounds', `${run.current_round} of ${cfg.rounds}`],
          ['Local epochs', cfg.local_epochs],
          ['Batch size', cfg.batch_size],
          ['Learning rate', cfg.learning_rate],
          ['DP-SGD', cfg.dp_enabled ? `On (noise ${cfg.noise_multiplier}, clip ${cfg.clip_norm})` : 'Off'],
          ['Random seed', cfg.seed ?? '-'],
          ['Started', `${dateTime(run.started_at)} by ${run.started_by}`],
          ['Finished', run.finished_at ? dateTime(run.finished_at) : '-'],
          ['Sites', cfg.site_ids.map((s) => names[s] || s).join(', ')],
        ]} />
        {!finished && (
          <div className="progress" aria-label="Training progress"><div style={{ width: `${(100 * run.current_round) / cfg.rounds}%` }} /></div>
        )}
        {run.rounds.length > 0 && <RoundChart run={run} siteNames={names} />}
      </Section>

      <Section title="2. Performance by site" hint="Held-out test patients">
        {run.sites ? <PerformanceBySite run={run} names={names} /> : (
          <EmptyState title={finished ? 'No evaluation results' : 'Available when the run finishes'} />
        )}
      </Section>

      <Section title="3. Privacy & security">
        <PrivacySecurity run={run} names={names} />
      </Section>

      <Section title="4. Release gate" actions={run.gate ? <GateBadge gate={run.gate} /> : undefined}
               hint={run.gate?.compared_with ? `Compared with ${run.gate.compared_with}` : undefined}>
        {run.gate ? <GateChecklist gate={run.gate} /> : <EmptyState title={finished ? 'Gate not evaluated' : 'Evaluated when the run finishes'} />}
      </Section>

      <Section title="5. Audit events" hint="Entries for this run and the model version it produced">
        <RunAudit run={run} entries={audit} error={auditError} />
      </Section>
    </div>
  );
};

// Models trained in the last month (the consortium retrains on a monthly schedule).
const MONTH_DAYS = 30;

const MonthlySummary: React.FC<{ runs: Run[]; sites: Site[] }> = ({ runs, sites }) => {
  const since = Date.now() - MONTH_DAYS * 24 * 3600 * 1000;
  const recent = runs
    .filter((r) => r.status === 'completed' && r.model_version && new Date(r.started_at).getTime() >= since)
    .sort((a, b) => a.started_at.localeCompare(b.started_at));
  const tasks = (['unified', 'progression', 'staging'] as Task[]).filter((t) => recent.some((r) => r.config.task === t));

  if (tasks.length === 0) {
    return <div className="card"><p className="muted">No model was trained in the last {MONTH_DAYS} days.</p></div>;
  }

  return (
    <>
      {tasks.map((task) => {
        const list = recent.filter((r) => r.config.task === task);
        const metric = headlineMetric(task);
        const label = METRIC_LABELS[metric];
        const siteIds = sites.map((s) => s.site_id).filter((id) => list.some((r) => r.sites?.[id]));
        const first = list[0].consortium?.[metric] ?? null;
        const last = list[list.length - 1].consortium?.[metric] ?? null;
        const released = list.filter((r) => r.model_status === 'released');
        const series = siteIds.map((id, i) => ({
          name: sites.find((s) => s.site_id === id)!.name.split(' - ')[0],
          color: seriesColor(i),
          points: list.map((r) => (r.sites?.[id]?.[metric] ?? null) as number | null),
        }));
        series.push({ name: 'Consortium (weighted)', color: '#e2e8f0', points: list.map((r) => r.consortium?.[metric] ?? null) });

        return (
          <div className="card stack" key={task}>
            <div className="card-title" style={{ marginBottom: 0 }}>
              <h2><Box size={18} /> {TASK_TITLES[task]}</h2>
              <span className="small secondary">{date(new Date(since).toISOString())} to today</span>
            </div>
            <div className="grid-4">
              <div className="well"><div className="stat-label">Models trained</div><div className="stat-value">{list.length}</div></div>
              <div className="well"><div className="stat-label">Passed release gate</div><div className="stat-value">{released.length}</div></div>
              <div className="well">
                <div className="stat-label">Latest version</div>
                <div className="stat-value mono">{list[list.length - 1].model_version}</div>
              </div>
              <div className="well">
                <div className="stat-label">Consortium {label}</div>
                <div className="stat-value">{fmt(last)}</div>
                {list.length > 1 && first !== null && last !== null && (
                  <div className="small secondary">{last - first >= 0 ? '+' : ''}{((last - first) * 100).toFixed(1)} pts since {list[0].model_version}</div>
                )}
              </div>
            </div>
            {list.length > 1 && <LineChart series={series} yLabel={`Held-out ${label}`} xTitle="model version"
                                           xLabels={list.map((r) => r.model_version!.split('-').pop()!)} />}
            <table className="table">
              <thead>
                <tr>
                  <th>Version</th><th>Trained</th>
                  {siteIds.map((id) => <th key={id} className="num">{sites.find((s) => s.site_id === id)!.name.split(' - ')[0]}</th>)}
                  <th className="num">Consortium</th><th>Release gate</th>
                </tr>
              </thead>
              <tbody>
                {list.map((r) => (
                  <tr key={r.run_id}>
                    <td className="mono">{r.model_version}</td>
                    <td className="small">{dateTime(r.started_at)}<div className="muted">{r.trigger === 'scheduled' ? 'monthly schedule' : `by ${r.started_by}`}</div></td>
                    {siteIds.map((id) => <td key={id} className="num">{fmt(r.sites?.[id]?.[metric] as number | null | undefined)}</td>)}
                    <td className="num"><strong>{fmt(r.consortium?.[metric])}</strong></td>
                    <td><StatusPill status={r.model_status || ''} />{r.auto_activated && <div className="small muted">activated automatically</div>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="small muted">
              Scores are {label} on each hospital's own held-out patients{task === 'progression' ? ' (the headline metric for an imbalanced task; plain accuracy would reward predicting "stable" for everyone)' : ''}.
            </p>
          </div>
        );
      })}
    </>
  );
};

const AdminReports: React.FC = () => {
  const [tab, setTab] = useState<'month' | 'runs' | 'audit'>('runs');
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [sites, setSites] = useState<Site[]>([]);
  const [selected, setSelected] = useState<Run | null>(null);
  const [audit, setAudit] = useState<AuditEntry[] | null>(null);
  const [auditError, setAuditError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([api.runs(), api.sites()]).then(([r, s]) => {
      setRuns(r);
      setSites(s);
      setSelected(r.find((x) => x.status !== 'running') ?? r[0] ?? null);
    }).catch((e) => setError(e.message));
    api.audit(500).then(setAudit).catch((e) => setAuditError(e.message));
  }, []);
  const names = Object.fromEntries(sites.map((s) => [s.site_id, s.name]));

  return (
    <>
      <div className="tabs" role="tablist">
        <button role="tab" aria-selected={tab === 'runs'} className={tab === 'runs' ? 'active' : ''} onClick={() => setTab('runs')}>Training runs</button>
        <button role="tab" aria-selected={tab === 'month'} className={tab === 'month' ? 'active' : ''} onClick={() => setTab('month')}>Last 30 days</button>
        <button role="tab" aria-selected={tab === 'audit'} className={tab === 'audit' ? 'active' : ''} onClick={() => setTab('audit')}>Audit log</button>
      </div>
      {tab === 'audit' ? <AuditLog /> : tab === 'month' && runs ? <MonthlySummary runs={runs} sites={sites} /> : error ? <ErrorNotice error={`Could not load training runs: ${error}`} /> : !runs ? (
        <div className="card"><Loading what="Loading training runs" /></div>
      ) : runs.length === 0 ? (
        <div className="card"><EmptyState title="No training runs yet">Reports appear here after the first federated training run.</EmptyState></div>
      ) : (
        <>
          <div className="card">
            <div className="card-title"><h2>Training runs</h2><span className="small muted">Select a run to see its report</span></div>
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr><th>Run ID</th><th>Task</th><th>Aggregation</th><th className="num">Rounds</th><th className="num">Result</th><th>Model</th><th>Status</th><th>Created</th></tr>
                </thead>
                <tbody>
                  {runs.map((r) => {
                    const metric = headlineMetric(r.config.task);
                    return (
                      <tr key={r.run_id} className={`clickable${selected?.run_id === r.run_id ? ' selected-row' : ''}`} onClick={() => setSelected(r)}
                          tabIndex={0} onKeyDown={(e) => { if (e.key === 'Enter') setSelected(r); }} aria-selected={selected?.run_id === r.run_id}>
                        <td className="mono nowrap">{r.run_id}</td>
                        <td className="secondary">{TASK_LABELS[r.config.task]}</td>
                        <td className="nowrap">{ALGORITHM_LABELS[r.config.algorithm]}{r.config.dp_enabled ? ' + DP-SGD' : ''}</td>
                        <td className="num">{r.current_round} / {r.config.rounds}</td>
                        <td className="num nowrap">{r.consortium ? <>{fmt(r.consortium[metric])} <span className="muted small">{METRIC_LABELS[metric]}</span></> : '-'}</td>
                        <td className="mono small">{r.model_version || '-'}</td>
                        <td><StatusPill status={r.status} /></td>
                        <td className="small nowrap">{dateTime(r.started_at)}<span className="sub">by {r.started_by}</span></td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
          {selected && <RunDetail run={selected} names={names} audit={audit} auditError={auditError} />}
        </>
      )}
    </>
  );
};

// ---------------------------------------------------------------------------------------------
// Clinician: plain-language report on the models in use
// ---------------------------------------------------------------------------------------------

const ClinicalSummary: React.FC<{ task: Task; model: ModelVersion }> = ({ task, model }) => {
  const metric = headlineMetric(task);
  const op = operatingPoint(model.metrics.consortium);
  const tested = typeof model.metrics.consortium.n === 'number' ? model.metrics.consortium.n : null;
  const hospitals = model.training.site_ids.length;
  return (
    <div className="card stack">
      <div className="card-title" style={{ marginBottom: 0 }}>
        <div>
          <div className="stat-label">{task === 'progression' ? 'Current model' : 'Supporting model'}</div>
          <h2 className="mono">{model.version_id}</h2>
        </div>
        <Badge tone="blue">Active</Badge>
      </div>
      <KeyValues items={[
        ['Model version', <span className="mono">{model.version_id}</span>],
        ['Task', TASK_LABELS[task]],
        [`Overall ${METRIC_LABELS[metric]}`, <span className="mono">{fmt(model.metrics.consortium[metric])}</span>],
        ...(task === 'progression' ? [
          ['Recall', op.recall === null ? 'Not recorded' : pct(op.recall, 1)],
          ['Specificity', op.specificity === null ? 'Not recorded' : pct(op.specificity, 1)],
        ] as Array<[string, React.ReactNode]> : []),
        ['Last training date', date(model.created_at)],
        ['Model status', 'Active on this node'],
      ]} />
      <Section title="Clinical model summary">
        {task === 'progression' ? (
          <div className="stack small secondary" style={{ gap: '0.5rem' }}>
            <p>
              This model estimates the probability that a patient with mild cognitive impairment (MCI) progresses to Alzheimer's
              dementia within 24 months. It was trained across {hospitals} hospitals without their patient records leaving each site.
            </p>
            <p>
              {tested ? `On ${tested.toLocaleString()} evaluation patients the participating hospitals held back from training, ` : 'On evaluation patients held back from training, '}
              {op.recall !== null && op.atThreshold && op.specificity !== null
                ? <>it flagged <strong>{pct(op.recall, 0)}</strong> of the patients who did progress, and did not flag <strong>{pct(op.specificity, 0)}</strong> of those who remained stable.</>
                : op.recall !== null
                  ? <>it flagged <strong>{pct(op.recall, 0)}</strong> of the patients who did progress when set to leave 70% of stable patients unflagged.</>
                  : 'recall and specificity were not recorded for this version.'}
            </p>
            <p>
              Its PR-AUC of {fmt(model.metrics.consortium[metric], 2)} summarises how well it ranks patients who progress above those
              who do not (1.0 would be perfect).
            </p>
          </div>
        ) : (
          <p className="small secondary">
            This model suggests a stage (cognitively normal, MCI or Alzheimer's dementia) from the same measurements. It is used to check
            the data pipeline; its balanced accuracy of {fmt(model.metrics.consortium[metric], 2)} is the average share of patients staged correctly
            across the three stages. The recorded clinical stage always takes precedence.
          </p>
        )}
      </Section>
    </div>
  );
};

const ClinicianReports: React.FC = () => {
  const [versions, setVersions] = useState<ModelVersion[] | null>(null);
  const [clinical, setClinical] = useState<ClinicalReport | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.modelVersions().then(setVersions).catch((e) => setError(e.message));
    api.clinicalReport().then(setClinical).catch(() => undefined);
  }, []);

  if (error) return <ErrorNotice error={`Could not load the model report: ${error}`} />;
  if (!versions) return <div className="card"><Loading what="Loading report" /></div>;
  const active = (['unified', 'progression', 'staging'] as Task[])
    .map((task) => ({ task, model: versions.find((v) => v.task === task && v.active) }))
    .filter((x): x is { task: Task; model: ModelVersion } => !!x.model);

  return (
    <>
      <div className="notice notice-warn small">
        Performance metrics shown here are evaluation results and should not be interpreted as a diagnosis. Model estimates support,
        and never replace, clinical judgement.
      </div>
      {active.length === 0 ? (
        <div className="card"><EmptyState title="No active model">A report is available once the site administrator activates a model version.</EmptyState></div>
      ) : active.map(({ task, model }) => (
        <ClinicalSummary key={task} task={task} model={model} />
      ))}
      {clinical && (
        <div className="card stack">
          <Section title="Limitations">
            <ul className="small secondary" style={{ margin: 0, paddingLeft: '1.1rem' }}>
              {clinical.limitations.map((l) => <li key={l}>{l}</li>)}
            </ul>
          </Section>
          <Section title="How explanations work"><p className="small secondary">{clinical.explanations}</p></Section>
        </div>
      )}
    </>
  );
};

// ---------------------------------------------------------------------------------------------
// Super administrator: federation overview
// ---------------------------------------------------------------------------------------------

const scoreText = (v: number | null | undefined) => (v === null || v === undefined ? '-' : fmt(v));
const PARTICIPATION_TONE: Record<string, 'green' | 'amber' | 'red' | 'grey'> = {
  participating: 'green', skipped: 'amber', paused: 'amber', automation_paused: 'amber', blocked: 'red', 'not requested': 'grey',
};

const AuditTable: React.FC<{ entries: AuditEntry[]; empty: string }> = ({ entries, empty }) => entries.length === 0
  ? <p className="small muted">{empty}</p> : (
    <div className="table-wrap">
      <table className="table">
        <thead><tr><th>Time</th><th>Actor</th><th>Event</th><th>Target</th><th>Detail</th></tr></thead>
        <tbody>
          {entries.map((e) => (
            <tr key={e.id}>
              <td className="small nowrap">{dateTime(e.ts)}</td>
              <td className="small">{e.actor}</td>
              <td className="small">{ACTION_LABELS[e.action] || e.action.replace(/_/g, ' ')}</td>
              <td className="mono small">{e.target || '-'}</td>
              <td className="small secondary">{detailText(Object.fromEntries(Object.entries(e.detail).filter(([k]) => k !== 'request_id')))}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );

const FederationReport: React.FC = () => {
  const [report, setReport] = useState<GlobalReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.globalReport().then(setReport).catch((e) => setError(e.message)); }, []);
  if (error) return <ErrorNotice error={`Could not load the federation report: ${error}`} />;
  if (!report) return <div className="card"><Loading what="Loading federation report" /></div>;
  const names = Object.fromEntries(report.hospitals.map((h) => [h.site_id, h.name]));
  const t = report.training;
  return (
    <>
      <div className="stat-strip">
        <div className="stat"><div className="stat-label">Hospitals</div><div className="stat-value">{report.hospitals.length}</div>
          {report.disabled_hospitals.length > 0 && <div className="stat-hint">{report.disabled_hospitals.length} disabled</div>}</div>
        <div className="stat"><div className="stat-label">Training runs (30 days)</div><div className="stat-value">{t.last_30_days}</div><div className="stat-hint">{t.total} in total</div></div>
        <div className="stat"><div className="stat-label">Release gate</div><div className="stat-value">{report.release_gate.passed} passed · {report.release_gate.failed} failed</div></div>
        <div className="stat"><div className="stat-label">Revocations</div><div className="stat-value">{report.lifecycle.revocations}</div></div>
        <div className="stat"><div className="stat-label">Audit chain</div><div className="stat-value">{report.audit_summary.chain.intact ? <Badge tone="green">Intact</Badge> : <Badge tone="red">Broken</Badge>}</div>
          <div className="stat-hint">{report.audit_summary.chain.entries} entries</div></div>
      </div>

      <div className="card">
        <div className="card-title"><h2>Hospital participation and Site Agent health</h2><span className="small muted">From each hospital's latest heartbeat</span></div>
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Hospital</th><th>Participation</th><th>Site Agent</th><th>Data readiness</th><th>Drift</th><th>Last successful training</th></tr></thead>
            <tbody>
              {report.hospitals.map((h) => (
                <tr key={h.site_id}>
                  <td>{h.name}<span className="sub mono">{h.site_id}</span></td>
                  <td>{h.participation === 'PAUSED' ? <Badge tone="amber">Paused</Badge> : h.skip_next_round ? <Badge tone="amber">Skipping next round</Badge> : <Badge tone="green">Participating</Badge>}
                    {!h.automation_enabled && <span className="sub">Automation paused</span>}</td>
                  <td>{h.agent_state === 'online' ? <Badge tone="green">Online</Badge> : h.agent_state === 'stale' ? <Badge tone="amber">No recent heartbeat</Badge> : <Badge tone="grey">Not reported</Badge>}
                    <span className="sub">{h.last_heartbeat ? dateTime(h.last_heartbeat) : 'Agent has not reported recently.'}</span></td>
                  <td>{h.data_readiness === 'blocked' ? <Badge tone="red">Training blocked</Badge> : h.data_readiness === 'ready' ? <Badge tone="green">Ready</Badge>
                    : h.data_readiness === 'warning' ? <Badge tone="amber">Warnings</Badge> : <Badge tone="grey">Unknown</Badge>}
                    {h.readiness_issues.length > 0 && <span className="sub">{h.readiness_issues.join(', ')}</span>}</td>
                  <td>{h.drift === 'alert' ? <Badge tone="amber">Drift alert</Badge> : h.drift === 'ok' ? <Badge tone="green">No drift</Badge> : <Badge tone="grey">{h.drift === 'no_baseline' ? 'No baseline yet' : 'Unknown'}</Badge>}
                    {h.drift_features.length > 0 && <span className="sub">{h.drift_features.join(', ')}</span>}</td>
                  <td className="small secondary">{h.last_successful_training ? dateTime(h.last_successful_training) : 'Never'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <div className="card-title"><h2>Aggregate performance, privacy and release gate</h2><span className="small muted">Latest completed run per task, test patients</span></div>
        {Object.values(report.performance).every((p) => !p) ? <EmptyState title="No report data is available for this period.">Results appear after the first completed training run.</EmptyState> : (
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Task</th><th>Run</th><th className="num">Consortium</th>{report.hospitals.map((h) => <th key={h.site_id} className="num">{h.name}</th>)}
                <th className="num">Max epsilon</th><th>Release gate</th><th>Model</th></tr></thead>
              <tbody>
                {(Object.entries(report.performance) as Array<[Task, GlobalReport['performance'][Task]]>).filter(([, p]) => p).map(([task, p]) => (
                  <tr key={task}>
                    <td>{TASK_LABELS[task]}<span className="sub">{METRIC_LABELS[p!.metric] || p!.metric}</span></td>
                    <td className="mono small">{p!.run_id}</td>
                    <td className="num">{scoreText(p!.consortium_score)}</td>
                    {report.hospitals.map((h) => <td key={h.site_id} className="num">{scoreText(p!.site_scores?.[h.site_id])}</td>)}
                    <td className="num">{p!.max_epsilon === null || p!.max_epsilon === undefined ? 'no DP' : `${fmt(p!.max_epsilon, 2)} / ${report.policy.max_epsilon}`}</td>
                    <td>{p!.gate_passed ? <Badge tone="green">Passed</Badge> : <Badge tone="red">Failed</Badge>}</td>
                    <td className="mono small">{p!.model_version || '-'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-title"><h2>Recent training runs and participation</h2></div>
        {t.recent.length === 0 ? <EmptyState title="No report data is available for this period." /> : (
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Run</th><th>Started</th><th>Trigger</th><th>Status</th><th>Participation</th><th className="num">Result</th><th>Release gate</th></tr></thead>
              <tbody>
                {t.recent.map((r) => (
                  <tr key={r.run_id}>
                    <td className="mono small">{r.run_id}<span className="sub">{TASK_LABELS[r.task]}</span></td>
                    <td className="small nowrap">{dateTime(r.started_at)}</td>
                    <td className="small">{r.trigger}</td>
                    <td><StatusPill status={r.status} /></td>
                    <td className="small">{Object.entries(r.participation).map(([s, st]) => (
                      <div key={s}><Badge tone={PARTICIPATION_TONE[st] || 'grey'}>{names[s] || s}: {st.replace('_', ' ')}</Badge></div>))}</td>
                    <td className="num">{scoreText(r.consortium_score)}</td>
                    <td>{r.gate_passed === null ? '-' : r.gate_passed ? <Badge tone="green">Passed</Badge> : <Badge tone="red">Failed</Badge>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="grid-2">
        <div className="card stack">
          <Section title="Model lifecycle">
            <KeyValues items={[
              ...Object.entries(report.lifecycle.by_stage).map(([stage, n]) => [stage.charAt(0) + stage.slice(1).toLowerCase(), String(n)] as [string, React.ReactNode]),
              ['Active progression model', report.lifecycle.active.progression || 'none'],
              ['Active staging model', report.lifecycle.active.staging || 'none'],
            ]} />
          </Section>
        </div>
        <div className="card stack">
          <Section title="Security and egress (30 days)">
            <KeyValues items={[
              ['Payloads blocked during training', String(report.security_events.payloads_blocked_in_training)],
              ...Object.entries(report.security_events.counts_30_days).map(([a, n]) => [ACTION_LABELS[a] || a.replace(/_/g, ' '), String(n)] as [string, React.ReactNode]),
            ]} />
            {Object.keys(report.security_events.counts_30_days).length === 0 && <p className="small muted">No security events in the last 30 days.</p>}
          </Section>
        </div>
      </div>

      <div className="card stack">
        <Section title="Drift alerts" hint="Raised by Site Agents; reviewed by people, never acted on automatically">
          <AuditTable entries={report.drift_alerts} empty="No drift alerts have been raised." />
        </Section>
      </div>
      <div className="card stack">
        <Section title="Audit summary (30 days)">
          <KeyValues items={Object.entries(report.audit_summary.counts_30_days).map(([a, n]) => [ACTION_LABELS[a] || a.replace(/_/g, ' '), String(n)] as [string, React.ReactNode])} />
        </Section>
      </div>
      <p className="small muted">Generated {dateTime(report.generated_at)}. Federation reports hold aggregate results and operational status only, never patient records.</p>
    </>
  );
};

// ---------------------------------------------------------------------------------------------
// Hospital administrator: one hospital
// ---------------------------------------------------------------------------------------------

const HospitalReport: React.FC = () => {
  const [report, setReport] = useState<SiteReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.siteReport().then(setReport).catch((e) => setError(e.message)); }, []);
  if (error) return <ErrorNotice error={`Could not load your hospital's report: ${error}`} />;
  if (!report) return <div className="card"><Loading what="Loading report" /></div>;
  const site = report.hospital.site_id;
  const r = report.local_checks?.readiness;
  return (
    <>
      <div className="card">
        <div className="card-title"><h2>Local training</h2><span className="small muted">Runs your hospital was asked to join, with your hospital's own results</span></div>
        {report.training.length === 0 ? <EmptyState title="No report data is available for this period.">Your hospital has not been part of a training run yet.</EmptyState> : (
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Run</th><th>Started</th><th>Participation</th><th className="num">Your result</th><th className="num">Alone</th>
                <th className="num">Consortium</th><th className="num">Your epsilon</th><th>Your validation</th><th>Model</th></tr></thead>
              <tbody>
                {report.training.map((t) => {
                  const st = t.participation[site];
                  return (
                    <tr key={t.run_id}>
                      <td className="mono small">{t.run_id}<span className="sub">{TASK_LABELS[t.task]}</span></td>
                      <td className="small nowrap">{dateTime(t.started_at)}</td>
                      <td><Badge tone={PARTICIPATION_TONE[st] || 'grey'}>{st === 'skipped' ? 'Hospital opted out of this training round.' : st.replace('_', ' ')}</Badge></td>
                      <td className="num">{scoreText(t.site_score)}</td>
                      <td className="num" title="Your hospital training on its own data only">{scoreText(t.site_local_only)}</td>
                      <td className="num">{scoreText(t.consortium_score)}</td>
                      <td className="num">{t.site_epsilon === null || t.site_epsilon === undefined ? '-' : fmt(t.site_epsilon, 2)}</td>
                      <td>{t.site_validation === null || t.site_validation === undefined ? <span className="muted">-</span> : t.site_validation ? <Badge tone="green">Passed</Badge> : <Badge tone="red">Failed</Badge>}</td>
                      <td className="mono small">{t.model_version || '-'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
      <div className="grid-2">
        <div className="card stack">
          <Section title="Data readiness and drift">
            <KeyValues items={[
              ['Data readiness', r ? `${r.status}${r.issues.length ? `: ${r.issues.join(', ')}` : ''}` : 'not checked yet'],
              ['Records', r?.record_count != null ? r.record_count.toLocaleString() : '-'],
              ['Labelled MCI patients', r?.labelled != null ? r.labelled.toLocaleString() : '-'],
              ['Drift', report.local_checks ? report.local_checks.drift.status.replace('_', ' ') : 'not checked yet'],
            ]} />
          </Section>
        </div>
        <div className="card stack">
          <Section title="Local model deployment">
            <KeyValues items={[
              ['Progression model', report.deployment.active.progression || 'none'],
              ['Staging model', report.deployment.active.staging || 'none'],
            ]} />
          </Section>
        </div>
      </div>
      <div className="card stack">
        <Section title="Site Agent activity"><AuditTable entries={report.agent_activity} empty="The Site Agent has not recorded any events yet." /></Section>
      </div>
      <div className="card stack">
        <Section title="Local audit events" hint="Actions by your hospital's staff and Site Agent, and actions about your hospital">
          <AuditTable entries={report.audit} empty="No report data is available for this period." />
        </Section>
      </div>
    </>
  );
};

/** Clinicians: the assessment reports page (Assessments.tsx, unchanged) followed by the model information. */
const ClinicianReportsPage: React.FC<{ onOpenPatient: (id: number) => void }> = ({ onOpenPatient }) => (
  <>
    <AssessmentsPage mode="reports" onOpenPatient={onOpenPatient} />
    <div className="page admin-page" style={{ paddingTop: 0 }}>
      <h2>Model information</h2>
      <ClinicianReports />
    </div>
  </>
);

export const ReportsPage: React.FC<{ user: User; onOpenPatient?: (id: number) => void }> = ({ user, onOpenPatient }) => {
  if (user.role === 'CLINICIAN') return <ClinicianReportsPage onOpenPatient={onOpenPatient || (() => undefined)} />;
  const isSuper = user.role === 'SUPER_ADMIN';
  return (
    <div className="page admin-page">
      <PageHeader icon={<FileText size={28} />} title="Reports">
        {isSuper
          ? 'Federation reports: hospital participation, Site Agent health, aggregate performance, privacy, release gate, lifecycle, security and audit.'
          : 'Your hospital: local training and results, data readiness, Site Agent activity, model deployment and audit events.'}
      </PageHeader>
      {isSuper ? <SuperAdminReports /> : <HospitalReport />}
    </div>
  );
};

const SuperAdminReports: React.FC = () => {
  const [tab, setTab] = useState<'federation' | 'runs'>('federation');
  return (
    <>
      <div className="tabs" role="tablist">
        <button role="tab" aria-selected={tab === 'federation'} className={tab === 'federation' ? 'active' : ''} onClick={() => setTab('federation')}>Federation overview</button>
        <button role="tab" aria-selected={tab === 'runs'} className={tab === 'runs' ? 'active' : ''} onClick={() => setTab('runs')}>Training runs and audit</button>
      </div>
      {tab === 'federation' ? <FederationReport /> : <AdminReports />}
    </>
  );
};
