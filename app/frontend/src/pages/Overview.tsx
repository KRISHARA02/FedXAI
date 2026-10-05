import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle, ArrowRight, BarChart3, Box, Building2, Check, ChevronDown, FileCheck2, FileSignature, FileText, History, Network,
  RefreshCw, Rocket, ScrollText, ShieldCheck, Shield, Users, X, Zap,
} from 'lucide-react';
import { api } from '../services/api';
import { AuditEntry, ModelVersion, Overview, Run, SessionActivity, Site, User } from '../types';
import { ErrorNotice, Loading, Pill } from '../components/Common';
import { ACTION_LABELS, ALGORITHM_LABELS, date, dateTime, duration, fmt } from '../components/format';
import type { Page } from '../App';

// Routine events that would crowd the activity list (they stay in the full audit log).
const QUIET_ACTIONS = ['patient_viewed', 'logout'];

type Chain = { intact: boolean; entries: number; first_broken_id: number | null };

const shortName = (name: string) => name.split(' - ')[0];
const maxEpsilon = (sites: Record<string, Record<string, number | null>> | undefined) => {
  const values = Object.values(sites ?? {}).map((s) => s.epsilon).filter((e): e is number => typeof e === 'number');
  return values.length ? Math.max(...values) : null;
};
const siteChecks = (run: Run | undefined) => (run?.gate?.checks ?? []).filter((c) => !c.check.startsWith('privacy'));
const privacyCheck = (run: Run | undefined) => run?.gate?.checks.find((c) => c.check.startsWith('privacy'));
const failedReason = (run: Run | undefined) => run?.gate?.checks.find((c) => !c.passed);

const StatCard: React.FC<{ tone: string; icon: React.ReactNode; label: string; title: React.ReactNode; children: React.ReactNode; link: string; onClick: () => void }> = ({
  tone, icon, label, title, children, link, onClick,
}) => (
  <div className={`stat-card tone-${tone}`}>
    <span className="stat-icon">{icon}</span>
    <div className="stack" style={{ gap: '0.2rem', minWidth: 0 }}>
      <span className="small secondary">{label}</span>
      <span className="admin-stat-title">{title}</span>
      <span className="small secondary">{children}</span>
      <button className="link-btn" onClick={onClick}>{link} <ArrowRight size={13} /></button>
    </div>
  </div>
);

const QuickActions: React.FC<{ onNavigate: (page: Page) => void }> = ({ onNavigate }) => {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const close = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false); };
    document.addEventListener('mousedown', close);
    return () => document.removeEventListener('mousedown', close);
  }, []);
  const go = (page: Page) => { setOpen(false); onNavigate(page); };
  return (
    <div className="chip-wrap" ref={ref}>
      <button className="btn btn-primary" onClick={() => setOpen(!open)} aria-expanded={open}><Zap size={14} /> Quick actions <ChevronDown size={14} /></button>
      {open && (
        <div className="chip-pop menu">
          <button onClick={() => go('training')}><Network size={14} /> Start federated training</button>
          <button onClick={() => go('general')}><BarChart3 size={14} /> General model training</button>
          <button onClick={() => go('models')}><Box size={14} /> Review model versions</button>
          <button onClick={() => go('sites')}><Building2 size={14} /> Manage sites</button>
          <button onClick={() => go('reports')}><FileText size={14} /> Run reports and audit log</button>
        </div>
      )}
    </div>
  );
};

export const OverviewPage: React.FC<{ user: User; onNavigate: (page: Page) => void }> = ({ onNavigate }) => {
  const [data, setData] = useState<Overview | null>(null);
  const [runs, setRuns] = useState<Run[]>([]);
  const [versions, setVersions] = useState<ModelVersion[]>([]);
  const [sites, setSites] = useState<Site[]>([]);
  const [audit, setAudit] = useState<AuditEntry[]>([]);
  const [chain, setChain] = useState<Chain | null>(null);
  const [loadedAt, setLoadedAt] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => Promise.all([api.overview(), api.runs(), api.modelVersions(), api.sites(), api.audit(150), api.verifyAudit()])
    .then(([o, r, v, s, a, c]) => {
      setData(o); setRuns(r); setVersions(v); setSites(s); setAudit(a); setChain(c); setLoadedAt(new Date().toISOString());
    })
    .catch((e) => setError(e.message));
  useEffect(() => { load(); }, []);

  if (error) return <div className="page"><ErrorNotice error={error} /></div>;
  if (!data) return <div className="page"><Loading /></div>;

  const active = data.active_models.progression;
  const latest = runs.find((r) => r.status !== 'running') ?? runs[0];
  const running = runs.find((r) => r.status === 'running');
  const candidate = latest?.model_version && latest.model_version !== active?.version_id ? latest : undefined;
  const activeEps = maxEpsilon(active?.metrics.sites);
  const limit = latest?.config.max_epsilon ?? 5;
  const blocked = Object.values(latest?.egress ?? {}).reduce((n, e) => n + e.blocked, 0);
  const progressionVersions = versions.filter((v) => v.task === 'progression').sort((a, b) => b.version - a.version);
  const rollbackTargets = progressionVersions.filter((v) => v.status === 'released' && !v.active);
  const participation = (siteId: string) => (latest?.rounds ?? []).filter((r) => r.sites.some((s) => s.site_id === siteId)).length;
  const siteGate = (siteId: string) => siteChecks(latest).find((c) => c.check.startsWith(siteId));
  const nameOf = (siteId: string) => shortName(sites.find((s) => s.site_id === siteId)?.name ?? siteId);

  return (
    <div className="page admin-page">
      <div className="page-header">
        <div className="row" style={{ gap: '0.85rem', flexWrap: 'nowrap' }}>
          <Shield size={30} color="#60a5fa" />
          <div>
            <h1>Admin overview</h1>
            <p>Monitor federation, model releases, privacy controls and site activity at {data.node.name}.</p>
          </div>
        </div>
        <div className="row">
          <button className="link-btn small muted" onClick={load} title="Refresh"><RefreshCw size={14} />
            <span>Last updated<br />{dateTime(loadedAt)}</span></button>
          <QuickActions onNavigate={onNavigate} />
        </div>
      </div>
      <div className="notice notice-warn row">
        <AlertCircle size={16} />
        <span><strong>Research prototype:</strong> all patient and hospital data in this environment is synthetic. Results are for research
          evaluation only and are not clinical findings or medical diagnoses.</span>
      </div>
      {data.pending_versions.length > 0 && (
        <div className="notice notice-info">
          Released but not active: {data.pending_versions.join(', ')}.{' '}
          <button className="link-btn" onClick={() => onNavigate('models')}>Review model versions</button>
        </div>
      )}

      <div className="grid-5">
        <StatCard tone="blue" icon={<Box size={20} />} label="Active model" link="View model details" onClick={() => onNavigate('models')}
                  title={active ? <>{active.version_id} <Pill tone="green">Active</Pill></> : 'none'}>
          {active ? `Activated ${date(active.activated_at)} · ${ALGORITHM_LABELS[active.training.algorithm]}` : 'No model can serve assessments yet'}
        </StatCard>
        <StatCard tone="violet" icon={<Network size={20} />} label="Federated training" link="View training details" onClick={() => onNavigate('training')}
                  title={running ? 'Run in progress' : latest ? `Latest run ${latest.status}` : 'No runs yet'}>
          {(running ?? latest) && <>Round {(running ?? latest)!.current_round} / {(running ?? latest)!.config.rounds} · {(running ?? latest)!.config.site_ids.length} sites
            <br />{latest?.finished_at && !running ? `Finished ${dateTime(latest.finished_at)}` : `Started ${dateTime((running ?? latest)!.started_at)}`}</>}
        </StatCard>
        <StatCard tone="amber" icon={<Building2 size={20} />} label="Participating sites" link="View sites" onClick={() => onNavigate('sites')} title={data.sites}>
          {sites.map((s) => shortName(s.name)).join(', ')}
        </StatCard>
        <StatCard tone="blue" icon={<FileCheck2 size={20} />} label="Candidate model" link="View validation results" onClick={() => onNavigate('reports')}
                  title={candidate ? <>{candidate.model_version} <Pill tone={candidate.model_status === 'released' ? 'green' : 'red'}>{candidate.model_status}</Pill></> : 'none pending'}>
          {candidate ? (failedReason(candidate) ? `Failed: ${failedReason(candidate)!.check}` : 'Passed every release check') : 'The latest run produced the active model'}
        </StatCard>
        <StatCard tone="green" icon={<ShieldCheck size={20} />} label="Privacy status" link="View privacy details" onClick={() => onNavigate('reports')}
                  title={<>{active?.training.dp_enabled ? 'DP enabled' : 'DP off'} <Pill tone={activeEps !== null && activeEps <= limit ? 'green' : 'amber'}>{activeEps !== null && activeEps <= limit ? 'Within limit' : 'Check'}</Pill></>}>
          {activeEps !== null ? `ε = ${activeEps.toFixed(1)} of ${limit.toFixed(1)} allowed (active model)` : 'No privacy accounting for the active model'}
        </StatCard>
      </div>

      <div className="admin-row wide-left">
          <div className="card stack">
            <div className="card-title" style={{ marginBottom: 0 }}>
              <h2 className="row" style={{ gap: '0.5rem' }}><Network size={18} /> Federated training</h2>
              <div className="row">
                <button className="btn btn-primary btn-small" onClick={() => onNavigate('training')}><Rocket size={13} /> Start training run</button>
                <button className="btn btn-small" onClick={() => onNavigate('reports')}>Compare runs</button>
              </div>
            </div>
            {!latest ? <p className="muted">No federated training yet.</p> : (
              <>
                <div className="well row" style={{ flexWrap: 'nowrap' }}>
                  <span className={`step-dot ${latest.status === 'completed' ? 'ok' : latest.status === 'failed' ? 'bad' : ''}`}>
                    {latest.status === 'completed' ? <Check size={16} /> : latest.status === 'failed' ? <X size={16} /> : <RefreshCw size={14} />}
                  </span>
                  <div>
                    <div>Latest run · <span style={{ color: latest.status === 'completed' ? '#34d399' : undefined }}>{latest.status}</span></div>
                    <div className="small muted">
                      {dateTime(latest.started_at)} · {latest.current_round}/{latest.config.rounds} rounds · {ALGORITHM_LABELS[latest.config.algorithm]} ·{' '}
                      {latest.config.site_ids.length} sites · {latest.config.task}
                      {latest.finished_at && ` · ${duration((Date.parse(latest.finished_at) - Date.parse(latest.started_at)) / 1000)}`}
                    </div>
                  </div>
                </div>
                <h3>Per-site validation results</h3>
                <table className="table">
                  <thead><tr><th>Site</th><th className="num">PR-AUC</th><th>Validation</th><th>Participation</th></tr></thead>
                  <tbody>
                    {latest.config.site_ids.map((id) => {
                      const check = siteGate(id);
                      return (
                        <tr key={id}>
                          <td>{nameOf(id)}</td>
                          <td className="num">{fmt(latest.sites?.[id]?.pr_auc)}</td>
                          <td>{check ? <><Pill tone={check.passed ? 'green' : 'red'}>{check.passed ? 'Passed' : 'Failed'}</Pill> <span className="small muted">{check.detail}</span></> : <span className="small muted">no earlier version to compare</span>}</td>
                          <td className="small"><span className="dot" style={{ marginRight: 6 }} />{participation(id)}/{latest.config.rounds} rounds</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </>
            )}
            <p className="small muted">
              {data.schedule[0]?.interval_days
                ? <>Scheduled retraining: next {data.schedule.map((s) => `${s.task} ${s.next_due_at ? dateTime(s.next_due_at) : '(after its first run)'}`).join(' · ')}</>
                : 'Scheduled retraining is turned off on this node.'}
            </p>
          </div>

          <div className="card stack">
            <h2 className="row" style={{ gap: '0.5rem' }}><BarChart3 size={18} /> Model evaluation <span className="small muted">(latest run)</span></h2>
            {!latest?.consortium ? <p className="muted">No evaluated run yet.</p> : (
              <table className="table">
                <tbody>
                  {([['pr_auc', 'PR-AUC'], ['roc_auc', 'ROC-AUC'], ['recall_at_spec70', 'Recall @ specificity 0.70'], ['recall_at_threshold', 'Recall @ threshold'],
                    ['specificity_at_threshold', 'Specificity @ threshold'], ['brier', 'Brier score'], ['ece', 'Calibration error (ECE)']] as const)
                    .filter(([k]) => latest.consortium![k] !== undefined && latest.consortium![k] !== null)
                    .map(([k, label]) => <tr key={k}><td className="secondary">{label}</td><td className="num">{fmt(latest.consortium![k])}</td></tr>)}
                </tbody>
              </table>
            )}
            <button className="link-btn" onClick={() => onNavigate('reports')}>View full evaluation <ArrowRight size={13} /></button>
          </div>

      </div>
      <div className="admin-row halves">
          <div className="card stack">
            <div className="card-title" style={{ marginBottom: 0 }}>
              <h2 className="row" style={{ gap: '0.5rem' }}><Rocket size={18} /> Model release pipeline</h2>
              <button className="link-btn" onClick={() => onNavigate('models')}>View all <ArrowRight size={13} /></button>
            </div>
            {latest && <Pipeline run={latest} />}
            {active && (
              <div className="release-row ok">
                <div>
                  <div><strong>{active.version_id}</strong> <Pill tone="green">Active</Pill></div>
                  <div className="small muted">Released {date(active.created_at)} · {ALGORITHM_LABELS[active.training.algorithm]} · {active.training.site_ids.length} sites</div>
                </div>
                <button className="btn btn-small" onClick={() => onNavigate('models')}>View details</button>
              </div>
            )}
            {candidate && (
              <div className={`release-row ${candidate.model_status === 'released' ? 'ok' : 'bad'}`}>
                <div>
                  <div><strong>{candidate.model_version}</strong> <Pill tone={candidate.model_status === 'released' ? 'blue' : 'red'}>{candidate.model_status}</Pill></div>
                  {failedReason(candidate) && <div className="small" style={{ color: '#fca5a5' }}>Reason: {failedReason(candidate)!.check} ({failedReason(candidate)!.detail})</div>}
                  <div className="small muted">Trained {date(candidate.started_at)} · {ALGORITHM_LABELS[candidate.config.algorithm]} · {candidate.config.site_ids.length} sites</div>
                </div>
                <div className="stack" style={{ gap: '0.35rem' }}>
                  <button className="btn btn-small" onClick={() => onNavigate('models')}>Review candidate</button>
                  <button className="btn btn-small" onClick={() => onNavigate('reports')}>View validation</button>
                </div>
              </div>
            )}
          </div>

          <div className="card stack">
            <div className="card-title" style={{ marginBottom: 0 }}>
              <h2 className="row" style={{ gap: '0.5rem' }}><ShieldCheck size={18} /> Privacy &amp; security</h2>
              <button className="link-btn" onClick={() => onNavigate('reports')}>View details <ArrowRight size={13} /></button>
            </div>
            <div className="sec-grid">
              <SecTile icon={<ShieldCheck size={16} />} title="Differential privacy" ok={Boolean(latest?.config.dp_enabled)} badge={latest?.config.dp_enabled ? 'Enabled' : 'Off'}>
                {privacyCheck(latest)?.detail ?? 'No run yet'}<br />Release limit ε ≤ {limit.toFixed(1)}
              </SecTile>
              <SecTile icon={<Shield size={16} />} title="Egress guard" ok={blocked === 0} badge={blocked === 0 ? 'Healthy' : `${blocked} blocked`}>
                Blocked payloads (latest run): {blocked}<br />Allow-list enforcement: active
              </SecTile>
              <SecTile icon={<FileSignature size={16} />} title="Model signing" ok={Boolean(active)} badge={active ? 'Signed' : 'No model'}>
                Every version is hashed (SHA-256) and signed<br />{active && <span className="mono">{active.sha256.slice(0, 16)}…</span>}
              </SecTile>
              <SecTile icon={<ScrollText size={16} />} title="Audit log" ok={Boolean(chain?.intact)} badge={chain ? (chain.intact ? 'Chain intact' : 'Broken') : '…'}>
                {chain ? (chain.intact ? `${chain.entries} entries verified` : `Broken at entry #${chain.first_broken_id}`) : 'Verifying'}<br />
                Last event: {audit[0] ? dateTime(audit[0].ts) : '-'}
              </SecTile>
              <SecTile icon={<History size={16} />} title="Rollback readiness" ok={rollbackTargets.length > 0} badge={rollbackTargets.length > 0 ? 'Ready' : 'None'} wide>
                {rollbackTargets.length > 0 ? `${rollbackTargets.length} earlier released version${rollbackTargets.length === 1 ? '' : 's'} can be activated: ${rollbackTargets.map((v) => v.version_id).join(', ')}`
                  : 'No other released version to roll back to.'}
              </SecTile>
            </div>
          </div>

      </div>
      <div className="admin-row halves">
          <div className="card stack">
            <h2 className="row" style={{ gap: '0.5rem' }}><Box size={18} /> Model registry</h2>
            <table className="table">
              <thead><tr><th>Version</th><th>Algorithm</th><th>Trained on</th><th className="num">PR-AUC</th><th>Status</th><th /></tr></thead>
              <tbody>
                {progressionVersions.map((v) => (
                  <tr key={v.version_id}>
                    <td className="mono">{v.version_id}</td>
                    <td>{ALGORITHM_LABELS[v.training.algorithm]}</td>
                    <td className="small">{date(v.created_at)}</td>
                    <td className="num">{fmt(v.metrics.consortium.pr_auc)}</td>
                    <td><Pill tone={v.active ? 'blue' : v.status === 'released' ? 'green' : 'red'}>{v.active ? 'active' : v.status}</Pill></td>
                    <td className="right"><button className="link-btn" onClick={() => onNavigate('models')}>View</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="small muted">Showing {progressionVersions.length} progression model versions{versions.length > progressionVersions.length ? ` (${versions.length - progressionVersions.length} staging versions under Model versions)` : ''}.</p>
          </div>
          <div className="card stack">
            <div className="card-title" style={{ marginBottom: 0 }}>
              <h2 className="row" style={{ gap: '0.5rem' }}><Building2 size={18} /> Site health</h2>
              <button className="link-btn" onClick={() => onNavigate('sites')}>View all sites <ArrowRight size={13} /></button>
            </div>
            <table className="table small">
              <thead><tr><th>Site</th><th>Connection</th><th>Last trained</th><th>Training</th><th>Validation</th></tr></thead>
              <tbody>
                {(data.hospitals ?? []).map((h) => {
                  const site = sites.find((s) => s.site_id === h.site_id);
                  const check = siteGate(h.site_id);
                  return (
                    <tr key={h.site_id}>
                      <td>{shortName(h.name)}</td>
                      <td><Pill tone={h.is_this_node ? 'green' : 'blue'}>{h.is_this_node ? 'local node' : site?.connection === 'simulated in-process' ? 'simulated' : site?.connection ?? '-'}</Pill></td>
                      <td>{h.last_trained_at ? date(h.last_trained_at) : 'never'}</td>
                      <td>{latest?.config.site_ids.includes(h.site_id) ? `${participation(h.site_id)}/${latest.config.rounds}` : '-'}</td>
                      <td>{check ? <span style={{ color: check.passed ? '#34d399' : '#f87171' }}>{check.passed ? '✓ Passed' : '✗ Failed'}</span> : '-'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

      </div>
      <div className="admin-row halves">
          <div className="card stack">
            <div className="card-title" style={{ marginBottom: 0 }}>
              <h2 className="row" style={{ gap: '0.5rem' }}><History size={18} /> Recent audit activity</h2>
              <button className="link-btn" onClick={() => onNavigate('reports')}>View full audit log <ArrowRight size={13} /></button>
            </div>
            <ul className="timeline">
              {audit.filter((e) => !QUIET_ACTIONS.includes(e.action)).slice(0, 7).map((e) => (
                <li key={e.id}>
                  <span className={`timeline-icon a-${e.action}`}><ScrollText size={14} /></span>
                  <span className="small muted">{dateTime(e.ts)}</span>
                  <span className="small">{ACTION_LABELS[e.action] ?? e.action}<div className="muted">{e.actor}{e.target ? ` · ${e.target}` : ''}</div></span>
                </li>
              ))}
            </ul>
          </div>
          {data.sessions && <UserActivity sessions={data.sessions} automatic={data.automatic_activity || []} hospital={data.node.name} />}
      </div>
    </div>
  );
};

const SecTile: React.FC<{ icon: React.ReactNode; title: string; ok: boolean; badge: string; wide?: boolean; children: React.ReactNode }> = ({
  icon, title, ok, badge, wide, children,
}) => (
  <div className={`well stack sec-tile${wide ? ' wide' : ''}`} style={{ gap: '0.35rem' }}>
    <div className="row" style={{ justifyContent: 'space-between' }}>
      <span className="row" style={{ gap: '0.45rem' }}>{icon} <strong className="small">{title}</strong></span>
      <Pill tone={ok ? 'green' : 'amber'}>{badge}</Pill>
    </div>
    <div className="small secondary">{children}</div>
  </div>
);

/** The release steps for one run's model, each marked with what actually happened. */
const Pipeline: React.FC<{ run: Run }> = ({ run }) => {
  const sitesOk = siteChecks(run).every((c) => c.passed);
  const privacy = privacyCheck(run);
  const done = Boolean(run.model_version);
  const steps: Array<[string, React.ReactNode, boolean | null]> = [
    ['Candidate', <FileCheck2 size={16} />, done ? true : null],
    ['Site validation', <ShieldCheck size={16} />, done ? sitesOk : null],
    ['Privacy gate', <Shield size={16} />, privacy ? privacy.passed : null],
    ['Signature', <FileSignature size={16} />, done ? true : null],
    [run.model_status === 'rejected' ? 'Rejected' : 'Released', <Rocket size={16} />, done ? run.model_status === 'released' : null],
  ];
  return (
    <div>
      <div className="pipeline">
        {steps.map(([label, icon, state], i) => (
          <React.Fragment key={label}>
            {i > 0 && <span className="pipe-line" />}
            <div className="pipe-step">
              <span className={`step-dot ${state === true ? 'ok' : state === false ? 'bad' : ''}`}>{icon}</span>
              <span className="small">{label}</span>
            </div>
          </React.Fragment>
        ))}
      </div>
      <p className="small muted" style={{ textAlign: 'center' }}>Steps for {run.model_version ?? run.run_id}</p>
    </div>
  );
};

const STATE_TONE = { online: 'green', idle: 'amber', 'signed out': 'grey', expired: 'grey' } as const;

const ACTIONS_SHOWN = 2;
const SESSIONS_SHOWN = 5;
const time = (iso: string) => new Date(iso).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });

/** Recent sign-ins with who, for how long, and what they did meanwhile; the full 30 days on request. */
const UserActivity: React.FC<{ sessions: SessionActivity[]; automatic: AuditEntry[]; hospital: string }> = ({ sessions, automatic, hospital }) => {
  const [all, setAll] = useState(false);
  const shown = all ? sessions : sessions.slice(0, SESSIONS_SHOWN);
  return (
    <div className="card stack">
      <div className="card-title" style={{ marginBottom: 0 }}>
        <h2><Users size={18} /> User activity</h2>
        <span className="small muted">sign-ins at {shortName(hospital)}, last 30 days</span>
      </div>
      {sessions.length === 0 ? <p className="muted">No sign-ins recorded yet.</p> : (
        <table className="table small">
          <thead><tr><th>User</th><th>Signed in</th><th>Status</th><th>What they did</th></tr></thead>
          <tbody>
            {shown.map((s) => (
              <tr key={`${s.username}-${s.signed_in_at}`}>
                <td>{s.full_name}<div className="muted">{s.role === 'CLINICIAN' ? 'clinician' : s.role === 'HOSPITAL_ADMIN' ? 'hospital administrator' : 'super administrator'}</div></td>
                <td>{dateTime(s.signed_in_at)}<div className="muted">{duration(s.duration_s)}</div></td>
                <td><Pill tone={STATE_TONE[s.state]}>{s.state}</Pill></td>
                <td>
                  {s.actions.length === 0 ? <span className="muted">only looked around</span> : (
                    <>
                      <ActionList actions={s.actions.slice(0, ACTIONS_SHOWN)} />
                      {s.actions.length > ACTIONS_SHOWN && (
                        <details>
                          <summary className="muted">+{s.actions.length - ACTIONS_SHOWN} more</summary>
                          <ActionList actions={s.actions.slice(ACTIONS_SHOWN)} />
                        </details>
                      )}
                    </>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {sessions.length > SESSIONS_SHOWN && (
        <button className="link-btn" onClick={() => setAll(!all)}>{all ? 'Show recent only' : `Show all ${sessions.length} sign-ins`}</button>
      )}
      {automatic.length > 0 && (
        <details className="small">
          <summary className="secondary">Automatic events ({automatic.length})</summary>
          <ActionList actions={automatic} />
        </details>
      )}
    </div>
  );
};

const ActionList: React.FC<{ actions: Array<{ ts: string; action: string; target: string | null }> }> = ({ actions }) => (
  <ul className="action-list">
    {actions.map((a, i) => (
      <li key={`${a.ts}-${i}`}>
        <span className="muted">{time(a.ts)}</span> {ACTION_LABELS[a.action] || a.action}
        {a.target && <span className="muted"> · {a.target}</span>}
      </li>
    ))}
  </ul>
);
