import React, { useEffect, useState } from 'react';
import { Ban, Boxes, ChevronDown, ChevronRight, GitCompare, Undo2 } from 'lucide-react';
import { api } from '../services/api';
import { ActivationCheck, Gate, ModelVersion, Site, Task, User } from '../types';
import { ErrorNotice, Loading, PageHeader, StatusPill } from '../components/Common';
import {
  Badge, ConfirmDialog, EmptyState, GateBadge, GateChecklist, KeyValues, Lifecycle, maxEpsilon, operatingPoint,
  Section, TASK_LABELS, trainingLine,
} from '../components/SiteAdmin';
import { ALGORITHM_LABELS, date, dateTime, fmt, headlineMetric, METRIC_LABELS, pct } from '../components/format';

const TASK_TITLES: Record<Task, string> = {
  unified: 'Single network: CN / MCI / AD stage and 12 / 24-month dementia risk',
  progression: 'Progression: sMCI vs pMCI at 24 months',
  staging: 'Staging: CN / MCI / AD (pipeline check)',
};
const TASKS: Task[] = ['unified', 'progression', 'staging'];

const NOT_RECORDED = <span className="muted" title="Not recorded for this version">not recorded</span>;
const tileValue = (value: number | null | undefined) =>
  value === null || value === undefined ? <span className="muted small" style={{ fontFamily: 'var(--font-sans)' }}>Not recorded</span> : pct(value, 1);
const metricCell = (value: number | null | undefined, asPct = false) =>
  value === null || value === undefined ? NOT_RECORDED : asPct ? pct(value, 1) : fmt(value);

const VersionStatus: React.FC<{ v: ModelVersion }> = ({ v }) =>
  v.revoked ? <Badge tone="red" title={`Model revoked and unavailable for activation${v.revoked_reason ? `: ${v.revoked_reason}` : ''}`}>Revoked</Badge>
    : v.active ? <Badge tone="blue">Active</Badge>
    : v.withdrawn ? <Badge tone="amber" title={v.withdrawn_reason}>Withdrawn</Badge>
    : v.status === 'released' ? <Badge tone="green">Released</Badge> : <Badge tone="red">Rejected</Badge>;

/** The version a rollback of the active version would restore, mirroring the registry: the version the active one
 * replaced, else the newest earlier released version. The node also health-checks it before restoring it. */
export const rollbackTarget = (versions: ModelVersion[], active: ModelVersion | undefined): ModelVersion | undefined => {
  if (!active) return undefined;
  const earlier = versions
    .filter((v) => v.task === active.task && v.status === 'released' && !v.withdrawn && !v.revoked && v.version < active.version)
    .sort((a, b) => b.version - a.version);
  return earlier.find((v) => v.version_id === active.replaced) ?? earlier[0];
};

const SIGNATURE: Record<string, [string, 'green' | 'amber' | 'red']> = {
  verified: ['Verified', 'green'],
  verified_shared_key: ['Shared key (older)', 'amber'],
  invalid: ['Invalid', 'red'],
  missing_file: ['File missing', 'red'],
  key_unavailable: ['Key unavailable', 'amber'],
};

const SignatureBadge: React.FC<{ v: ModelVersion }> = ({ v }) => {
  const [label, tone] = SIGNATURE[v.signature_status || ''] || ['Unknown', 'grey' as const];
  return <Badge tone={tone as 'green'} title={v.signature_status === 'verified' ? `Signed by the federation key ${v.key_id}` :
    v.signature_status === 'verified_shared_key' ? 'Signed before public-key signing, with the shared key'
    : v.signature_status === 'key_unavailable' ? 'This node does not hold the federation key this version was signed with; restore the key files'
    : 'Failed integrity verification'}>{label}</Badge>;
};

const ACTIVATION_CHECKS: Record<string, string> = {
  release_gate: 'Release gate', privacy: 'Privacy budget', revocation: 'Not revoked', hospital_coverage: 'Checked at this hospital', signature: 'Federation signature', health: 'Health check',
};

const VALIDATION_TONE = { passed: 'green', failed: 'red', baseline: 'grey' } as const;

const HospitalValidation: React.FC<{ v: ModelVersion; names: Record<string, string> }> = ({ v, names }) => {
  const rows = Object.entries(v.hospital_validation || {});
  if (rows.length === 0) return <p className="small muted">No hospital validation is recorded for this version.</p>;
  return (
    <div className="table-wrap">
      <table className="table">
        <thead><tr><th>Hospital</th><th>Validation</th><th>Detail</th></tr></thead>
        <tbody>
          {rows.map(([siteId, r]) => (
            <tr key={siteId}>
              <td>{names[siteId] || siteId}</td>
              <td><Badge tone={VALIDATION_TONE[r.status]}>{r.status === 'baseline' ? 'No version in use to compare' : r.status === 'passed' ? 'Passed' : 'Failed'}</Badge></td>
              <td className="small secondary">{r.detail}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};

// ---------------------------------------------------------------------------------------------
// Super administrator
// ---------------------------------------------------------------------------------------------

const VersionDetails: React.FC<{ v: ModelVersion; names: Record<string, string> }> = ({ v, names }) => {
  const metric = headlineMetric(v.task);
  const cfg = v.training;
  const op = operatingPoint(v.metrics.consortium);
  return (
    <div className="stack" style={{ gap: '1rem' }}>
      <Lifecycle version={v} />
      <KeyValues items={[
        ['Task', TASK_LABELS[v.task]],
        ['Created', dateTime(v.created_at)],
        ['Aggregation', ALGORITHM_LABELS[cfg.algorithm] || cfg.algorithm],
        ['Rounds × local epochs', `${cfg.rounds} × ${cfg.local_epochs}`],
        ['Batch size · learning rate', `${cfg.batch_size} · ${cfg.learning_rate}`],
        ['Privacy', cfg.dp_enabled ? `DP-SGD (noise ${cfg.noise_multiplier}, clip ${cfg.clip_norm})` : 'No differential privacy'],
        ['Participating sites', cfg.site_ids.map((s) => names[s] || s).join(', ')],
        ['Max epsilon', maxEpsilon(v.metrics.sites) === null ? 'no DP' : fmt(maxEpsilon(v.metrics.sites), 2)],
        ['Activated', v.activated_at ? `${dateTime(v.activated_at)} by ${v.activated_by}` : 'Never'],
        ['Signature', <><SignatureBadge v={v} />{v.key_id && <span className="sub mono">key {v.key_id}</span>}</>],
        ...(v.revoked ? [['Revoked', `${v.revoked_at ? dateTime(v.revoked_at) : ''} by ${v.revoked_by}: ${v.revoked_reason}`] as [string, React.ReactNode]] : []),
        ...(v.restored_from ? [['Restored', `by rolling back ${v.restored_from}`] as [string, React.ReactNode]] : []),
        ...(v.withdrawn ? [['Withdrawn', `${dateTime(v.withdrawn_at!)} by ${v.withdrawn_by}: ${v.withdrawn_reason}`] as [string, React.ReactNode]] : []),
      ]} />
      <div>
        <div className="kv-label">SHA-256</div>
        <div className="mono small" style={{ overflowWrap: 'anywhere' }}>{v.sha256}</div>
      </div>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>Site</th><th className="num">{METRIC_LABELS[metric]}</th>
              {v.task === 'progression' && <><th className="num">Recall</th><th className="num">Specificity</th></>}
              <th className="num">Epsilon</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(v.metrics.sites).map(([siteId, m]) => {
              const sop = operatingPoint(m);
              return (
                <tr key={siteId}>
                  <td>{names[siteId] || siteId}</td>
                  <td className="num">{fmt(m[metric])}</td>
                  {v.task === 'progression' && <><td className="num">{metricCell(sop.recall, true)}</td><td className="num">{metricCell(sop.specificity, true)}</td></>}
                  <td className="num">{typeof m.epsilon === 'number' ? fmt(m.epsilon, 2) : 'no DP'}</td>
                </tr>
              );
            })}
            <tr>
              <td><strong>Consortium</strong></td>
              <td className="num"><strong>{fmt(v.metrics.consortium[metric])}</strong></td>
              {v.task === 'progression' && <><td className="num">{metricCell(op.recall, true)}</td><td className="num">{metricCell(op.specificity, true)}</td></>}
              <td />
            </tr>
          </tbody>
        </table>
      </div>
      {v.task === 'progression' && !op.atThreshold && (
        <p className="small muted">This version predates the validation-chosen threshold; recall is at specificity 0.70 and specificity was not stored.</p>
      )}
      <Section title="Release gate" actions={<GateBadge gate={v.gate} />}>
        <GateChecklist gate={v.gate} />
      </Section>
      <Section title="Hospital validation" hint="Each hospital's held-out result compared with the version in use when this one was trained">
        <HospitalValidation v={v} names={names} />
      </Section>
    </div>
  );
};

const Comparison: React.FC<{ a: ModelVersion; b: ModelVersion; onClose: () => void }> = ({ a, b, onClose }) => {
  const metric = headlineMetric(a.task);
  const rows: Array<[string, (v: ModelVersion) => React.ReactNode]> = [
    ['Status', (v) => <VersionStatus v={v} />],
    ['Created', (v) => dateTime(v.created_at)],
    ['Training', (v) => trainingLine(v.training)],
    ['Local epochs · batch · learning rate', (v) => `${v.training.local_epochs} · ${v.training.batch_size} · ${v.training.learning_rate}`],
    [METRIC_LABELS[metric], (v) => <span className="mono">{fmt(v.metrics.consortium[metric])}</span>],
    ...(a.task === 'progression' ? [
      ['Recall', (v: ModelVersion) => metricCell(operatingPoint(v.metrics.consortium).recall, true)],
      ['Specificity', (v: ModelVersion) => metricCell(operatingPoint(v.metrics.consortium).specificity, true)],
    ] as Array<[string, (v: ModelVersion) => React.ReactNode]> : []),
    ['Max epsilon', (v) => { const e = maxEpsilon(v.metrics.sites); return e === null ? 'no DP' : <span className="mono">{fmt(e, 2)}</span>; }],
    ['Release gate', (v) => <GateBadge gate={v.gate} />],
    ['SHA-256', (v) => <span className="mono small">{v.sha256.slice(0, 16)}…</span>],
  ];
  const diff = (b.metrics.consortium[metric] ?? NaN) - (a.metrics.consortium[metric] ?? NaN);
  return (
    <div className="well stack">
      <div className="section-head">
        <h3>Comparing {a.version_id} and {b.version_id}</h3>
        <button className="btn btn-small" onClick={onClose}>Close</button>
      </div>
      <div className="table-wrap">
        <table className="table compare-table">
          <thead><tr><th /><th>{a.version_id}</th><th>{b.version_id}</th></tr></thead>
          <tbody>{rows.map(([label, cell]) => <tr key={label}><td>{label}</td><td>{cell(a)}</td><td>{cell(b)}</td></tr>)}</tbody>
        </table>
      </div>
      {Number.isFinite(diff) && (
        <p className="small secondary">
          {b.version_id} differs from {a.version_id} by {diff >= 0 ? '+' : ''}{fmt(diff)} {METRIC_LABELS[metric]} on held-out test patients.
          Versions trained with different seeds or data splits are not strictly comparable.
        </p>
      )}
    </div>
  );
};

const AdminVersions: React.FC<{ versions: ModelVersion[]; names: Record<string, string>; reload: () => void }> = ({ versions, names, reload }) => {
  const [expanded, setExpanded] = useState<string | null>(null);
  const [picked, setPicked] = useState<Partial<Record<Task, string[]>>>({});
  const [comparing, setComparing] = useState<Task | null>(null);
  const [pending, setPending] = useState<ModelVersion | null>(null);
  const [rollingBack, setRollingBack] = useState<Task | null>(null);
  const [revoking, setRevoking] = useState<ModelVersion | null>(null);
  const [checks, setChecks] = useState<ActivationCheck[] | null>(null);
  const [reason, setReason] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const toggle = (task: Task, id: string) => setPicked((p) => {
    const current = p[task] || [];
    const next = current.includes(id) ? current.filter((x) => x !== id) : [...current, id].slice(-2);
    if (next.length < 2 && comparing === task) setComparing(null);
    return { ...p, [task]: next };
  });

  const activeFor = (task: Task) => versions.find((v) => v.task === task && v.active);
  const isRollBack = (v: ModelVersion) => { const a = activeFor(v.task); return !!a && v.version < a.version; };

  const confirm = async () => {
    if (!pending) return;
    setBusy(true);
    setError(null);
    try {
      await api.activate(pending.version_id);
      setMessage(`${pending.version_id} is now the active ${TASK_LABELS[pending.task]} model on this node.`);
      setPending(null);
      reload();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const openActivation = (v: ModelVersion) => {
    setMessage(null);
    setChecks(null);
    setPending(v);
    api.activationChecks(v.version_id).then(setChecks).catch((e) => setError(e.message));
  };

  const confirmRevoke = async () => {
    if (!revoking) return;
    setBusy(true);
    setError(null);
    try {
      const { restored } = await api.revoke(revoking.version_id, reason.trim());
      setMessage(`${revoking.version_id} was revoked and can no longer be activated anywhere.` +
        (revoking.active ? (restored ? ` ${restored.version_id} is active again.` : ' No earlier trusted version was available, so no model is active.') : ''));
      setRevoking(null);
      setReason('');
      reload();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const confirmRollback = async () => {
    if (!rollingBack) return;
    setBusy(true);
    setError(null);
    try {
      const { withdrawn, restored } = await api.rollback(rollingBack, reason.trim());
      setMessage(restored
        ? `${withdrawn.version_id} was withdrawn. ${restored.version_id} is the active ${TASK_LABELS[rollingBack]} model again.`
        : `${withdrawn.version_id} was withdrawn. No earlier version passed its health check, so no ${TASK_LABELS[rollingBack]} model is active.`);
      setRollingBack(null);
      setReason('');
      reload();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <ErrorNotice error={error} />
      {message && <div className="notice notice-ok">{message}</div>}

      <div className="card stack">
        <div className="section-head">
          <h3>Model lifecycle</h3>
          <span className="hint">Every training run stores a signed, checksummed version. Only versions that pass the release gate can be activated.</span>
        </div>
        <Lifecycle />
      </div>

      {TASKS.map((task) => {
        const list = versions.filter((v) => v.task === task);
        const active = activeFor(task);
        const metric = headlineMetric(task);
        const chosen = picked[task] || [];
        const restoreTo = rollbackTarget(list, active);
        const pair = chosen.map((id) => list.find((v) => v.version_id === id)).filter((v): v is ModelVersion => !!v)
          .sort((x, y) => x.version - y.version);
        return (
          <div className="card stack" key={task}>
            <div className="card-title" style={{ marginBottom: 0, flexWrap: 'wrap' }}>
              <div>
                <h2>{TASK_TITLES[task]}</h2>
                <span className="small secondary">Active: {active ? <span className="mono">{active.version_id}</span> : 'none'}</span>
              </div>
              <div className="row" style={{ gap: '0.4rem' }}>
              {active && (
                <button className="btn btn-small" disabled={!restoreTo} onClick={() => { setMessage(null); setRollingBack(task); }}
                        title={restoreTo ? `Withdraw ${active.version_id} and restore ${restoreTo.version_id}` : 'There is no earlier released version to restore'}>
                  <Undo2 size={14} /> Roll back {active.version_id}
                </button>
              )}
              {list.length > 1 && (
                <button className="btn btn-small" disabled={pair.length !== 2} onClick={() => setComparing(task)}
                        title="Tick two versions to compare them">
                  <GitCompare size={14} /> Compare {pair.length === 2 ? `${pair[0].version_id} / ${pair[1].version_id}` : 'versions'}
                </button>
              )}
              </div>
            </div>
            {list.length === 0 ? (
              <EmptyState title="No versions yet">A version is stored when a federated training run for this task finishes.</EmptyState>
            ) : (
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      {list.length > 1 && <th aria-label="Compare" />}
                      <th>Version</th><th>Created</th><th>Training</th><th className="num">{METRIC_LABELS[metric]}</th>
                      <th className="num">Max epsilon</th><th>Release gate</th><th>Signature</th><th>Status</th><th className="right">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {list.map((v) => {
                      const eps = maxEpsilon(v.metrics.sites);
                      const open = expanded === v.version_id;
                      const columns = list.length > 1 ? 10 : 9;
                      return (
                        <React.Fragment key={v.version_id}>
                          <tr className={open ? 'selected-row' : undefined}>
                            {list.length > 1 && (
                              <td>
                                <input type="checkbox" aria-label={`Compare ${v.version_id}`} checked={chosen.includes(v.version_id)}
                                       onChange={() => toggle(task, v.version_id)} />
                              </td>
                            )}
                            <td className="mono nowrap">{v.version_id}</td>
                            <td className="small nowrap">{dateTime(v.created_at)}</td>
                            <td className="small secondary nowrap">{trainingLine(v.training)}</td>
                            <td className="num">{fmt(v.metrics.consortium[metric])}</td>
                            <td className="num">{eps === null ? '-' : fmt(eps, 2)}</td>
                            <td><GateBadge gate={v.gate} /></td>
                            <td className="nowrap"><SignatureBadge v={v} /><span className="sub mono" title={v.sha256}>{v.sha256.slice(0, 10)}…</span></td>
                            <td className="nowrap">
                              <VersionStatus v={v} />
                              {v.active && v.activated_by && <span className="sub">by {v.activated_by}</span>}
                              {v.withdrawn && v.withdrawn_by && <span className="sub">by {v.withdrawn_by}</span>}
                            </td>
                            <td className="right nowrap">
                              <div className="row" style={{ gap: '0.4rem', justifyContent: 'flex-end', flexWrap: 'nowrap' }}>
                                <button className="btn btn-small" aria-expanded={open} onClick={() => setExpanded(open ? null : v.version_id)}>
                                  {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />} Details
                                </button>
                                {v.status === 'released' && !v.active && !v.revoked && (
                                  <button className="btn btn-small btn-primary" onClick={() => openActivation(v)}>
                                    {isRollBack(v) ? 'Restore' : 'Request activation'}
                                  </button>
                                )}
                                {!v.revoked && (
                                  <button className="btn btn-small" title="Stop trusting this version everywhere" onClick={() => { setMessage(null); setReason(''); setRevoking(v); }}>
                                    <Ban size={14} /> Revoke
                                  </button>
                                )}
                              </div>
                            </td>
                          </tr>
                          {open && <tr className="detail-row"><td colSpan={columns}><VersionDetails v={v} names={names} /></td></tr>}
                        </React.Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            {comparing === task && pair.length === 2 && <Comparison a={pair[0]} b={pair[1]} onClose={() => setComparing(null)} />}
          </div>
        );
      })}

      {rollingBack && (() => {
        const current = activeFor(rollingBack)!;
        const target = rollbackTarget(versions, current);
        return (
          <ConfirmDialog
            title={`Roll back ${current.version_id}?`}
            confirmLabel={target ? `Withdraw and restore ${target.version_id}` : 'Withdraw'}
            busy={busy}
            confirmDisabled={reason.trim().length < 3}
            onCancel={() => { setRollingBack(null); setReason(''); setError(null); }}
            onConfirm={confirmRollback}
          >
            <p className="small secondary">
              {current.version_id} will be withdrawn and {target ? <>{target.version_id} becomes the active {TASK_LABELS[rollingBack]} model</> : 'no model will be active'} on
              this node. The node checks that {target ? target.version_id : 'the version'} loads and answers correctly first; if it does not, the next
              earlier released version is used. A withdrawn version is never restored automatically, but you can activate it again from this list.
              Earlier assessments keep the version they were made with.
            </p>
            <label className="field">
              Reason (recorded in the audit log)
              <textarea className="input" rows={3} maxLength={500} value={reason} onChange={(e) => setReason(e.target.value)}
                        placeholder="For example: risk scores out of line with clinical findings since the update" />
            </label>
            <ErrorNotice error={error} />
          </ConfirmDialog>
        );
      })()}

      {revoking && (
        <ConfirmDialog
          title={`Revoke ${revoking.version_id}?`}
          confirmLabel={`Revoke ${revoking.version_id}`}
          busy={busy}
          confirmDisabled={reason.trim().length < 3}
          onCancel={() => { setRevoking(null); setReason(''); setError(null); }}
          onConfirm={confirmRevoke}
        >
          <p className="small secondary">
            Revocation means this version must no longer be trusted anywhere: it can never be activated or restored again, and every
            hospital refuses to load it. {revoking.active ? `It is active, so the previous trusted ${TASK_LABELS[revoking.task]} version is restored first.` : ''}
            {' '}The federation signs the revocation so hospitals can verify it. This cannot be undone.
          </p>
          <label className="field">
            Reason (recorded in the audit log and the signed revocation)
            <textarea className="input" rows={3} maxLength={500} value={reason} onChange={(e) => setReason(e.target.value)}
                      placeholder="For example: calibration error found in post-release review" />
          </label>
          <ErrorNotice error={error} />
        </ConfirmDialog>
      )}

      {pending && (() => {
        const current = activeFor(pending.task);
        const metric = headlineMetric(pending.task);
        const rollBack = isRollBack(pending);
        const row = (label: string, cell: (v: ModelVersion) => React.ReactNode) => (
          <tr key={label}><td>{label}</td><td>{current ? cell(current) : <span className="muted">none</span>}</td><td>{cell(pending)}</td></tr>
        );
        return (
          <ConfirmDialog
            title={`${rollBack ? 'Restore' : 'Request activation of'} ${pending.version_id}?`}
            confirmLabel={rollBack ? `Restore ${pending.version_id}` : `Activate ${pending.version_id}`}
            busy={busy}
            confirmDisabled={!checks || checks.some((c) => !c.passed)}
            onCancel={() => { setPending(null); setError(null); }}
            onConfirm={confirm}
          >
            <div className="stack" style={{ gap: '0.35rem' }}>
              <div className="kv-label">Federation checks</div>
              {!checks ? <span className="small muted">Checking release gate, privacy, revocation, signature and health…</span> : (
                <GateChecklist gate={{ passed: checks.every((c) => c.passed), compared_with: null,
                  checks: checks.map((c) => ({ ...c, check: ACTIVATION_CHECKS[c.check] || c.check })) } as Gate} />
              )}
              {checks?.some((c) => !c.passed) && <div className="notice notice-error small">This version cannot be activated: the federation refuses activation unless every check passes.</div>}
            </div>
            <p className="small secondary">
              New assessments on this node will use {pending.version_id} for {TASK_LABELS[pending.task]} as soon as you confirm.
              Earlier assessments keep the version they were made with. The change is recorded in the audit log and can be reversed.
            </p>
            <table className="table compare-table">
              <thead><tr><th /><th>Current active</th><th>{rollBack ? 'Restore' : 'New version'}</th></tr></thead>
              <tbody>
                {row('Version', (v) => <span className="mono">{v.version_id}</span>)}
                {row(METRIC_LABELS[metric], (v) => <span className="mono">{fmt(v.metrics.consortium[metric])}</span>)}
                {pending.task === 'progression' && row('Recall / specificity', (v) => {
                  const op = operatingPoint(v.metrics.consortium);
                  return <>{metricCell(op.recall, true)} / {metricCell(op.specificity, true)}</>;
                })}
                {row('Max epsilon', (v) => { const e = maxEpsilon(v.metrics.sites); return e === null ? 'no DP' : fmt(e, 2); })}
                {row('Release gate', (v) => <GateBadge gate={v.gate} />)}
                {row('Created', (v) => date(v.created_at))}
              </tbody>
            </table>
            <ErrorNotice error={error} />
          </ConfirmDialog>
        );
      })()}
    </>
  );
};

// ---------------------------------------------------------------------------------------------
// Clinician
// ---------------------------------------------------------------------------------------------

const ActiveModelCard: React.FC<{ task: Task; versions: ModelVersion[] }> = ({ task, versions }) => {
  const active = versions.find((v) => v.task === task && v.active);
  if (!active) {
    return (
      <div className="card">
        <h2 style={{ marginBottom: '0.75rem' }}>{TASK_TITLES[task]}</h2>
        <EmptyState title="No active model">Assessments for this task are unavailable until a site administrator activates a released version.</EmptyState>
      </div>
    );
  }
  const op = operatingPoint(active.metrics.consortium);
  const metric = headlineMetric(task);
  return (
    <div className="card model-card">
      <div className="card-title" style={{ marginBottom: 0 }}>
        <div>
          <div className="stat-label">Current active model</div>
          <div className="model-name">{active.version_id}</div>
        </div>
        <Badge tone="blue">Active</Badge>
      </div>
      {active.restored_from && (
        <div className="notice notice-warn">
          {active.restored_from} was withdrawn on {date(active.activated_at!)}; this node went back to {active.version_id}.
        </div>
      )}
      <KeyValues items={[
        ['Task', TASK_LABELS[task]],
        ['Last updated', date(active.activated_at || active.created_at)],
        ['Trained', `${date(active.created_at)} across ${active.training.site_ids.length} hospitals`],
      ]} />
      <div className="metric-row">
        <div className="metric"><div className="stat-label">{METRIC_LABELS[metric]}</div><div className="stat-value mono">{fmt(active.metrics.consortium[metric])}</div></div>
        {task === 'progression' && (
          <>
            <div className="metric"><div className="stat-label">Recall</div><div className="stat-value mono">{tileValue(op.recall)}</div></div>
            <div className="metric"><div className="stat-label">Specificity</div><div className="stat-value mono">{tileValue(op.specificity)}</div></div>
          </>
        )}
      </div>
      <p className="small secondary">
        {task === 'progression'
          ? 'Recall is the share of patients who went on to develop dementia that the model flagged; specificity is the share of patients who stayed stable that it did not flag. Both are measured on evaluation patients at the participating hospitals.'
          : 'Balanced accuracy is the average share of correctly staged patients across the three stages. This model checks the pipeline and is not used for treatment decisions.'}
        {task === 'progression' && !op.atThreshold && ' Recall here is at 70% specificity; this version did not store specificity at its decision threshold.'}
      </p>
    </div>
  );
};

const ClinicianVersions: React.FC<{ versions: ModelVersion[] }> = ({ versions }) => {
  const released = versions.filter((v) => v.status === 'released');
  return (
    <>
      <div className="grid-2">{TASKS.map((t) => <ActiveModelCard key={t} task={t} versions={versions} />)}</div>
      <div className="card">
        <div className="card-title">
          <h2>Released versions</h2>
          <span className="small muted">Versions approved for use on this node</span>
        </div>
        {released.length === 0 ? <EmptyState title="No released versions yet" /> : (
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Version</th><th>Task</th><th>Released</th><th className="num">Result</th><th>Status</th></tr></thead>
              <tbody>
                {released.map((v) => (
                  <tr key={v.version_id}>
                    <td className="mono">{v.version_id}</td>
                    <td className="secondary">{TASK_LABELS[v.task]}</td>
                    <td className="nowrap">{date(v.created_at)}</td>
                    <td className="num">{METRIC_LABELS[headlineMetric(v.task)]} {fmt(v.metrics.consortium[headlineMetric(v.task)])}</td>
                    <td>
                      {v.active ? <Badge tone="blue">Active</Badge>
                        : v.withdrawn ? <Badge tone="amber" title={v.withdrawn_reason}>Withdrawn</Badge>
                        : <StatusPill status="released" label="Previous version" />}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="small muted" style={{ marginTop: '0.75rem' }}>Model changes are made by the site administrator.</p>
      </div>
    </>
  );
};

// ---------------------------------------------------------------------------------------------
// Hospital administrator: deployment and evaluation at their own hospital
// ---------------------------------------------------------------------------------------------

const HospitalVersions: React.FC<{ versions: ModelVersion[]; siteId: string }> = ({ versions, siteId }) => {
  const [expanded, setExpanded] = useState<string | null>(null);
  const names = { [siteId]: 'Your hospital' };
  return (
    <>
      <div className="grid-2">
        {TASKS.map((task) => {
          const active = versions.find((v) => v.task === task && v.active);
          const metric = headlineMetric(task);
          const own = active?.metrics.sites[siteId];
          const validation = active?.hospital_validation?.[siteId];
          return (
            <div className="card stack" key={task}>
              <div className="card-title" style={{ marginBottom: 0 }}>
                <div><div className="stat-label">Deployed at your hospital</div><h2>{TASK_TITLES[task]}</h2></div>
                {active && <Badge tone="blue">Active</Badge>}
              </div>
              {!active ? <EmptyState title="No active model">Assessments for this task are unavailable until the federation activates a released version.</EmptyState> : (
                <>
                  <KeyValues items={[
                    ['Version', <span className="mono">{active.version_id}</span>],
                    ['Activated', active.activated_at ? `${dateTime(active.activated_at)} by ${active.activated_by}` : 'Never'],
                    ['Signature', <SignatureBadge v={active} />],
                    ['Your hospital took part', active.participated ? 'Yes' : 'No (trained by the other hospitals)'],
                    [`Your hospital's ${METRIC_LABELS[metric]}`, own ? <span className="mono">{fmt(own[metric])}</span> : 'not evaluated here'],
                    ['Your hospital\'s validation', validation ? <Badge tone={VALIDATION_TONE[validation.status]}>{validation.status === 'baseline' ? 'No version in use to compare' : validation.status === 'passed' ? 'Passed' : 'Failed'}</Badge> : 'not available'],
                  ]} />
                  {active.restored_from && <div className="notice notice-warn small">{active.restored_from} was withdrawn; this version was restored.</div>}
                </>
              )}
            </div>
          );
        })}
      </div>
      <div className="card">
        <div className="card-title"><h2>Versions and your hospital's evaluation</h2><span className="small muted">Only your hospital's results are shown</span></div>
        {versions.length === 0 ? <EmptyState title="No versions yet">A version is stored when a federated training run finishes.</EmptyState> : (
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Version</th><th>Created</th><th>Took part</th><th className="num">Your result</th><th className="num">Your epsilon</th>
                <th>Your validation</th><th>Release gate</th><th>Signature</th><th>Status</th><th className="right">Details</th></tr></thead>
              <tbody>
                {versions.map((v) => {
                  const own = v.metrics.sites[siteId];
                  const validation = v.hospital_validation?.[siteId];
                  const open = expanded === v.version_id;
                  return (
                    <React.Fragment key={v.version_id}>
                      <tr className={open ? 'selected-row' : undefined}>
                        <td className="mono nowrap">{v.version_id}</td>
                        <td className="small nowrap">{dateTime(v.created_at)}</td>
                        <td>{v.participated ? 'Yes' : <span className="muted">No</span>}</td>
                        <td className="num">{own ? fmt(own[headlineMetric(v.task)]) : '-'}</td>
                        <td className="num">{own && typeof own.epsilon === 'number' ? fmt(own.epsilon, 2) : '-'}</td>
                        <td>{validation ? <Badge tone={VALIDATION_TONE[validation.status]}>{validation.status === 'baseline' ? 'No version in use to compare' : validation.status === 'passed' ? 'Passed' : 'Failed'}</Badge> : <span className="muted">-</span>}</td>
                        <td><GateBadge gate={v.gate} /></td>
                        <td><SignatureBadge v={v} /></td>
                        <td className="nowrap"><VersionStatus v={v} /></td>
                        <td className="right"><button className="btn btn-small" aria-expanded={open} onClick={() => setExpanded(open ? null : v.version_id)}>
                          {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />} Details</button></td>
                      </tr>
                      {open && <tr className="detail-row"><td colSpan={10}><VersionDetails v={v} names={names} /></td></tr>}
                    </React.Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        <p className="small muted" style={{ marginTop: '0.75rem' }}>
          Activation, rollback and revocation are decided by the federation's super administrator; every request is checked against the
          release gate, the privacy budget, the federation signature and the revocation list.
        </p>
      </div>
    </>
  );
};

export const ModelVersionsPage: React.FC<{ isAdmin: boolean; user: User }> = ({ isAdmin, user }) => {
  const [versions, setVersions] = useState<ModelVersion[] | null>(null);
  const [sites, setSites] = useState<Site[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = () => api.modelVersions().then((v) => { setVersions(v); setError(null); }).catch((e) => setError(e.message));
  useEffect(() => {
    load();
    if (isAdmin) api.sites().then(setSites).catch(() => undefined);
  }, [isAdmin]);
  const names = Object.fromEntries(sites.map((s) => [s.site_id, s.name]));

  return (
    <div className="page admin-page">
      <PageHeader icon={<Boxes size={28} />} title="Model versions">
          {isAdmin
            ? 'Model lifecycle across the federation: release gate, hospital validation, signatures, activation, rollback and revocation.'
            : user.role === 'HOSPITAL_ADMIN'
            ? 'The model deployed at your hospital and how each version performed on your hospital\'s evaluation patients.'
            : 'The model currently used for assessments on this node, and how it performed in evaluation.'}
      </PageHeader>
      {error && !versions ? <ErrorNotice error={`Could not load model versions: ${error}`} /> : !versions ? (
        <div className="card"><Loading what="Loading model versions" /></div>
      ) : isAdmin ? <AdminVersions versions={versions} names={names} reload={load} />
        : user.role === 'HOSPITAL_ADMIN' && user.hospital_id ? <HospitalVersions versions={versions} siteId={user.hospital_id} />
        : <ClinicianVersions versions={versions} />}
    </div>
  );
};
