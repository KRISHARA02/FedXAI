import React, { useEffect, useState } from 'react';
import { Download } from 'lucide-react';
import { api, downloadFile } from '../services/api';
import { AuditEntry, ModelVersion, Run, Site, Task } from '../types';
import { ErrorNotice, Loading, StatusPill } from '../components/Common';
import { RoundChart } from '../components/RunReport';
import {
  Badge, EmptyState, GateBadge, GateChecklist, KeyValues, maxEpsilon, operatingPoint, Section, TASK_LABELS,
} from '../components/SiteAdmin';
import { ACTION_LABELS, ALGORITHM_LABELS, date, dateTime, fmt, headlineMetric, METRIC_LABELS, pct } from '../components/format';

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

const AdminReports: React.FC = () => {
  const [tab, setTab] = useState<'runs' | 'audit'>('runs');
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
        <button role="tab" aria-selected={tab === 'audit'} className={tab === 'audit' ? 'active' : ''} onClick={() => setTab('audit')}>Audit log</button>
      </div>
      {tab === 'audit' ? <AuditLog /> : error ? <ErrorNotice error={`Could not load training runs: ${error}`} /> : !runs ? (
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

const ClinicalSummary: React.FC<{ task: Task; model: ModelVersion; run: Run | undefined }> = ({ task, model, run }) => {
  const metric = headlineMetric(task);
  const op = operatingPoint(model.metrics.consortium);
  const tested = run?.sites ? Object.values(run.sites).reduce((n, m) => n + (m.num_test || 0), 0) : null;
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
              {run?.decision_threshold !== undefined && <> A patient is flagged as elevated risk when the estimate is {pct(run.decision_threshold, 0)} or higher.</>}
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
  const [runs, setRuns] = useState<Run[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.modelVersions().then(setVersions).catch((e) => setError(e.message));
    // Only used for the evaluation size and the decision threshold of the active model.
    api.runs().then(setRuns).catch(() => undefined);
  }, []);

  if (error) return <ErrorNotice error={`Could not load the model report: ${error}`} />;
  if (!versions) return <div className="card"><Loading what="Loading report" /></div>;
  const active = (['progression', 'staging'] as Task[])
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
        <ClinicalSummary key={task} task={task} model={model} run={runs.find((r) => r.model_version === model.version_id)} />
      ))}
      <div className="card small secondary">
        Reports for individual patients are produced from each assessment on the patient's record, under Patients.
      </div>
    </>
  );
};

export const ReportsPage: React.FC<{ isAdmin: boolean }> = ({ isAdmin }) => (
  <div className="page">
    <div className="page-header">
      <div>
        <h1>Reports</h1>
        <p>
          {isAdmin
            ? 'Training reports per federated run: results by site, privacy and security, release gate and audit trail.'
            : 'How the models used on this node performed in evaluation, in plain language.'}
        </p>
      </div>
    </div>
    {isAdmin ? <AdminReports /> : <ClinicianReports />}
  </div>
);
