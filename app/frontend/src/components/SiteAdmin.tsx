/** Building blocks shared by the Sites, Model versions and Reports pages. */
import React, { useEffect, useRef } from 'react';
import { CheckCircle2, ShieldCheck, XCircle } from 'lucide-react';
import { AgentStatus, Gate, ModelVersion, RunConfig, Task } from '../types';
import { Pill } from './Common';
import { ALGORITHM_LABELS } from './format';
import '../styles/site-admin.css';

export const TASK_LABELS: Record<Task, string> = {
  unified: 'Single network: stage + 12/24-month risk',
  progression: 'sMCI vs pMCI at 24 months',
  staging: 'CN / MCI / AD staging',
};

type Metrics = Record<string, number | null | undefined> | null | undefined;

/** Recall and specificity at the validation-chosen threshold. Versions trained before that
 * threshold existed only stored recall at a specificity of 0.70, and no specificity. */
export const operatingPoint = (m: Metrics) => {
  if (m && typeof m.recall_at_threshold === 'number') {
    return { recall: m.recall_at_threshold, specificity: m.specificity_at_threshold ?? null, atThreshold: true };
  }
  return { recall: m?.recall_at_spec70 ?? null, specificity: null, atThreshold: false };
};

export const maxEpsilon = (sites: Record<string, Record<string, number | null>> | undefined) => {
  const values = Object.values(sites || {}).map((s) => s.epsilon).filter((e): e is number => typeof e === 'number');
  return values.length ? Math.max(...values) : null;
};

export const trainingLine = (cfg: Pick<RunConfig, 'algorithm' | 'rounds' | 'site_ids' | 'dp_enabled'>) =>
  `${ALGORITHM_LABELS[cfg.algorithm] || cfg.algorithm} · ${cfg.rounds} rounds · ${cfg.site_ids.length} sites · ${cfg.dp_enabled ? 'DP-SGD' : 'no DP'}`;

export const Badge: React.FC<{ tone: 'green' | 'amber' | 'red' | 'blue' | 'grey'; children: React.ReactNode; title?: string }> = ({ tone, children, title }) => (
  <span title={title}><Pill tone={tone}><span className="dot" />{children}</Pill></span>
);

export const GateBadge: React.FC<{ gate: Gate | undefined }> = ({ gate }) =>
  !gate ? <span className="muted">-</span> : gate.passed ? <Badge tone="green">Passed</Badge> : <Badge tone="red">Failed</Badge>;

export const KeyValues: React.FC<{ items: Array<[string, React.ReactNode]> }> = ({ items }) => (
  <div className="kv-grid">
    {items.map(([label, value]) => (
      <div key={label}>
        <div className="kv-label">{label}</div>
        <div className="kv-value">{value}</div>
      </div>
    ))}
  </div>
);

export const Section: React.FC<{ title: string; hint?: React.ReactNode; actions?: React.ReactNode; children: React.ReactNode }> = ({ title, hint, actions, children }) => (
  <section className="section">
    <div className="section-head">
      <h3>{title}</h3>
      {hint && <span className="hint">{hint}</span>}
      {actions}
    </div>
    {children}
  </section>
);

export const EmptyState: React.FC<{ title: string; children?: React.ReactNode }> = ({ title, children }) => (
  <div className="empty-state"><strong>{title}</strong>{children}</div>
);

export const DataStaysNotice: React.FC = () => (
  <div className="notice notice-info small row" style={{ gap: '0.5rem', flexWrap: 'nowrap', alignItems: 'flex-start' }}>
    <ShieldCheck size={16} style={{ flexShrink: 0, marginTop: 1 }} />
    <span>
      Hospital records remain at their respective sites. Only approved site-level statistics and federated model updates are
      shared for training.
    </span>
  </div>
);

export const GateChecklist: React.FC<{ gate: Gate }> = ({ gate }) => (
  <ul className="check-list">
    {gate.checks.map((c) => (
      <li key={c.check}>
        {c.passed ? <CheckCircle2 size={16} className="ok" aria-label="passed" /> : <XCircle size={16} className="fail" aria-label="failed" />}
        <span>{c.check}</span>
        <span className="secondary small">{c.detail}</span>
      </li>
    ))}
  </ul>
);

const STAGES = ['Training', 'Evaluation', 'Release gate', 'Released', 'Hospital validation', 'Active'] as const;

/** Where a version is in Training -> Evaluation -> Release gate -> Released -> Hospital validation -> Active.
 * Hospital validation is each participating hospital's held-out check against the version in use, done in the
 * release gate, plus the activation checks (signature, revocation, health) when activation is requested. */
export const Lifecycle: React.FC<{ version?: ModelVersion }> = ({ version }) => {
  // Every stored version has finished training and evaluation; a rejected one stopped at the gate.
  const reached = !version ? -1 : version.active ? 5 : version.status === 'released' ? 4 : 2;
  const failed = version?.status === 'rejected';
  const ended = version?.lifecycle === 'REVOKED' ? 'Revoked' : version?.lifecycle === 'WITHDRAWN' ? 'Withdrawn' : null;
  return (
    <div className="lifecycle" aria-label="Model lifecycle">
      {STAGES.map((stage, i) => {
        let cls = 'step';
        if (version) {
          if (failed && i === 2) cls += ' failed';
          else if (i === reached) cls += ' current';
          else if (i < reached) cls += ' done';
        }
        return (
          <React.Fragment key={stage}>
            {i > 0 && <span className="arrow">→</span>}
            <span className={cls}>{stage}{failed && i === 2 ? ' (failed)' : ''}</span>
          </React.Fragment>
        );
      })}
      {ended && <><span className="arrow">→</span><span className="step failed">{ended}</span></>}
    </div>
  );
};

/** Modal confirmation. Escape or the backdrop cancels; focus starts on Cancel. */
export const ConfirmDialog: React.FC<{
  title: string;
  confirmLabel: string;
  busy?: boolean;
  /** Keeps the confirm button disabled, e.g. until a required reason is entered. */
  confirmDisabled?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
  children: React.ReactNode;
}> = ({ title, confirmLabel, busy, confirmDisabled, onConfirm, onCancel, children }) => {
  const cancelRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    cancelRef.current?.focus();
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !busy) onCancel(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [busy, onCancel]);
  return (
    <div className="dialog-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget && !busy) onCancel(); }}>
      <div className="dialog" role="dialog" aria-modal="true" aria-labelledby="confirm-title">
        <h2 id="confirm-title">{title}</h2>
        {children}
        <div className="dialog-actions">
          <button ref={cancelRef} className="btn" onClick={onCancel} disabled={busy}>Cancel</button>
          <button className="btn btn-primary" onClick={onConfirm} disabled={busy || confirmDisabled}>{busy ? 'Working...' : confirmLabel}</button>
        </div>
      </div>
    </div>
  );
};

// ---------------------------------------------------------------------------------------------
// Hospital operations: Site Agent, readiness, drift, participation
// ---------------------------------------------------------------------------------------------

export const CHECK_LABELS: Record<string, string> = {
  schema: 'Data schema',
  required_values: 'Required values',
  value_ranges: 'Impossible values',
  labelled_patients: 'Labelled patients',
  record_count: 'Record count',
  model_inputs: "Active model's inputs",
  missing_values: 'Missing values',
  unreadable: 'Records readable',
};

export const DRIFT_LABELS: Record<string, string> = {
  input_shift: 'Input distribution',
  missing_pattern: 'Missing-value pattern',
  prediction_shift: 'Predicted risk',
  clinician_disagreement: 'Clinician disagreement',
};

export const hospitalLabel = (siteId: string) => `Hospital ${siteId.split('_').pop()?.toUpperCase()}`;

export const AgentBadge: React.FC<{ state?: AgentStatus['state'] }> = ({ state }) =>
  state === 'online' ? <Badge tone="green">Online</Badge>
    : state === 'stale' ? <Badge tone="amber" title="Agent has not reported recently.">No recent heartbeat</Badge>
    : <Badge tone="grey" title="Agent has not reported yet.">Not reported</Badge>;

export const ReadinessBadge: React.FC<{ status?: string }> = ({ status }) =>
  status === 'ready' ? <Badge tone="green">Ready</Badge>
    : status === 'warning' ? <Badge tone="amber">Ready with warnings</Badge>
    : status === 'blocked' ? <Badge tone="red" title="Training blocked due to data readiness validation.">Training blocked</Badge>
    : <Badge tone="grey">Unknown</Badge>;

export const DriftBadge: React.FC<{ status?: string }> = ({ status }) =>
  status === 'ok' ? <Badge tone="green">No drift</Badge>
    : status === 'alert' ? <Badge tone="amber">Drift alert</Badge>
    : status === 'no_baseline' ? <Badge tone="grey" title="Drift is measured against the data at the hospital's last training.">No baseline yet</Badge>
    : <Badge tone="grey">Unknown</Badge>;

export const ParticipationBadge: React.FC<{ participation?: string; skipping?: boolean; automation?: boolean }> = ({ participation, skipping, automation }) => (
  <>
    {participation === 'PAUSED' ? <Badge tone="amber">Paused</Badge>
      : skipping ? <Badge tone="amber" title="Hospital opted out of this training round.">Skipping next round</Badge>
      : <Badge tone="green">Participating</Badge>}
    {automation === false && <span className="sub">Automation paused</span>}
  </>
);
