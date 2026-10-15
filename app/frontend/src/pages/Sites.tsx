import React, { useCallback, useEffect, useState } from 'react';
import { Building2, ChevronDown, ChevronRight, Pause, Play, RefreshCw, SkipForward } from 'lucide-react';
import { api } from '../services/api';
import { FederationPolicy, LocalChecks, RemovedSite, Run, Site, User } from '../types';
import { ErrorNotice, Loading, PageHeader, Pill, SyntheticDataNotice } from '../components/Common';
import {
  AgentBadge, Badge, CHECK_LABELS, ConfirmDialog, DataStaysNotice, DRIFT_LABELS, DriftBadge, EmptyState, KeyValues,
  ParticipationBadge, ReadinessBadge, Section, hospitalLabel,
} from '../components/SiteAdmin';
import { date, dateTime, fmt, pct } from '../components/format';

const issueList = (codes: string[] | undefined) =>
  codes && codes.length ? codes.map((c) => CHECK_LABELS[c] || c).join(', ') : null;

const SiteName: React.FC<{ site: Site }> = ({ site }) => (
  <>
    {site.name} {site.is_this_node && <Pill tone="blue">this node</Pill>}
    <span className="sub"><span className="mono">{site.code || site.site_id}</span>{site.location ? ` · ${site.location}` : ''}</span>
  </>
);

const ReasonField: React.FC<{ value: string; onChange: (v: string) => void; label: string; placeholder?: string }> = ({ value, onChange, label, placeholder }) => (
  <label className="field">
    {label}
    <textarea className="input" rows={2} maxLength={300} value={value} placeholder={placeholder} onChange={(e) => onChange(e.target.value)} />
  </label>
);

// ---------------------------------------------------------------------------------------------
// Super administrator: every hospital in the federation
// ---------------------------------------------------------------------------------------------

const HeartbeatDetails: React.FC<{ site: Site }> = ({ site }) => {
  const beat = site.agent?.heartbeat;
  return (
    <div className="stack" style={{ gap: '0.9rem' }}>
      {!beat ? (
        <EmptyState title="Agent has not reported recently.">The Site Agent's heartbeat appears here once it reports.</EmptyState>
      ) : (
        <KeyValues items={[
          ['Agent', `${beat.agent_id} · version ${beat.agent_version}`],
          ['Last heartbeat', `${dateTime(site.agent!.last_heartbeat!)} (${site.agent!.via === 'api' ? 'over the network' : 'local node'})`],
          ['Data readiness', <><ReadinessBadge status={beat.data_readiness_status} />{issueList(beat.readiness_issues) && <span className="sub">{issueList(beat.readiness_issues)}</span>}</>],
          ['Drift', <><DriftBadge status={beat.drift_status} />{beat.drift_signals.length > 0 && (
            <span className="sub">{beat.drift_signals.map((s) => DRIFT_LABELS[s] || s).join(', ')}{beat.drift_features.length ? `: ${beat.drift_features.join(', ')}` : ''}</span>
          )}</>],
          ['Model in use', Object.entries(beat.current_model_version).map(([t, v]) => `${t}: ${v || 'none'}`).join(' · ')],
          ['Automation', beat.automation_enabled ? 'Enabled' : 'Paused by the hospital administrator'],
          ['Last successful training', site.last_successful_training ? dateTime(site.last_successful_training) : 'Never'],
        ]} />
      )}
      <KeyValues items={[
        ['Dataset', site.dataset],
        ['Records', site.records.toLocaleString()],
        ['MCI with 24-month follow-up', site.mci_with_follow_up.toLocaleString()],
        ['Model inputs missing', pct(site.missing_value_rate, 1)],
        ['MRI / preprocessing', site.scanner],
      ]} />
      <p className="small muted">
        Detailed readiness and drift checks stay at the hospital; the federation receives only the statuses and the names of
        failed checks in the Site Agent's heartbeat.
      </p>
    </div>
  );
};

const PolicyCard: React.FC<{ policy: FederationPolicy | null; reload: () => void }> = ({ policy, reload }) => {
  const [editing, setEditing] = useState(false);
  const [epsilon, setEpsilon] = useState('');
  const [tolerance, setTolerance] = useState('');
  const [auto, setAuto] = useState(true);
  const [error, setError] = useState<string | null>(null);
  if (!policy) return null;
  const start = () => {
    setEpsilon(String(policy.policy.max_epsilon));
    setTolerance(String(policy.policy.gate_tolerance));
    setAuto(policy.policy.auto_activate_scheduled);
    setError(null);
    setEditing(true);
  };
  const save = async () => {
    try {
      await api.updatePolicy({ max_epsilon: Number(epsilon), gate_tolerance: Number(tolerance), auto_activate_scheduled: auto });
      setEditing(false);
      reload();
    } catch (e) {
      setError((e as Error).message);
    }
  };
  return (
    <div className="card stack">
      <Section title="Federation policy" hint="Applies to every training run. Platform limits can be tightened, never loosened."
               actions={!editing && <button className="btn btn-small" onClick={start}>Change policy</button>}>
        {editing ? (
          <div className="stack">
            <div className="grid-2">
              <label className="field">Privacy budget (largest epsilon per hospital), at most {policy.platform_limits.max_epsilon}
                <input className="input" type="number" step="0.1" min="0.1" max={policy.platform_limits.max_epsilon} value={epsilon} onChange={(e) => setEpsilon(e.target.value)} />
              </label>
              <label className="field">Release-gate tolerance (largest allowed drop per hospital), at most {policy.platform_limits.gate_tolerance}
                <input className="input" type="number" step="0.005" min="0.001" max={policy.platform_limits.gate_tolerance} value={tolerance} onChange={(e) => setTolerance(e.target.value)} />
              </label>
            </div>
            <label className="row small" style={{ gap: '0.5rem' }}>
              <input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} />
              Activate a scheduled run's model automatically when it passes every activation check
            </label>
            <ErrorNotice error={error} />
            <div className="row" style={{ gap: '0.5rem' }}>
              <button className="btn btn-primary btn-small" onClick={save}>Save policy</button>
              <button className="btn btn-small" onClick={() => setEditing(false)}>Cancel</button>
            </div>
          </div>
        ) : (
          <KeyValues items={[
            ['Privacy budget', `epsilon ≤ ${policy.policy.max_epsilon} per hospital (platform limit ${policy.platform_limits.max_epsilon})`],
            ['Release gate', `no hospital may drop by more than ${policy.policy.gate_tolerance} (platform limit ${policy.platform_limits.gate_tolerance})`],
            ['Scheduled models', policy.policy.auto_activate_scheduled ? 'Activated automatically after all activation checks pass' : 'Released only; activation is requested by the super administrator'],
            ['Site Agent readiness', `required values missing ≤ ${pct(policy.site_agent.max_required_missing)}, at least ${policy.site_agent.min_labelled} labelled MCI patients, record count change ≤ ${pct(policy.site_agent.max_record_change)}`],
            ['Drift alerts', `input shift > ${policy.site_agent.drift_shift} SD, missing-value change > ${pct(policy.site_agent.drift_missing)}; alerts only, no automatic action`],
          ]} />
        )}
      </Section>
    </div>
  );
};

const FederationSites: React.FC<{ sites: Site[]; reload: () => void }> = ({ sites, reload }) => {
  const [runs, setRuns] = useState<Run[]>([]);
  const [removed, setRemoved] = useState<RemovedSite[]>([]);
  const [policy, setPolicy] = useState<FederationPolicy | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [disabling, setDisabling] = useState<Site | null>(null);
  const [adding, setAdding] = useState(false);
  const [form, setForm] = useState({ name: '', location: '', num_patients: 400 });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadExtras = useCallback(() => {
    api.runs().then(setRuns).catch(() => undefined);
    api.removedSites().then(setRemoved).catch(() => undefined);
    api.federationPolicy().then(setPolicy).catch(() => undefined);
  }, []);
  useEffect(loadExtras, [loadExtras]);
  const refresh = () => { reload(); loadExtras(); };

  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
      refresh();
      return true;
    } catch (e) {
      setError((e as Error).message);
      return false;
    } finally {
      setBusy(false);
    }
  };

  const running = runs.find((r) => r.status === 'running');
  const online = sites.filter((s) => s.agent?.state === 'online').length;
  const ready = sites.filter((s) => s.agent?.heartbeat && s.agent.heartbeat.data_readiness_status !== 'blocked').length;
  const drift = sites.filter((s) => s.agent?.heartbeat?.drift_status === 'alert').length;
  const participating = sites.filter((s) => s.participation !== 'PAUSED' && !s.skip_next_round).length;

  return (
    <>
      <ErrorNotice error={error} />
      <div className="stat-strip">
        <div className="stat"><div className="stat-label">Site Agents online</div><div className="stat-value">{online} / {sites.length}</div>
          {online < sites.length && <div className="stat-hint">Some agents have not reported recently</div>}</div>
        <div className="stat"><div className="stat-label">Ready for training</div><div className="stat-value">{ready} / {sites.length}</div>
          {ready < sites.length && <div className="stat-hint">Blocked or not yet checked</div>}</div>
        <div className="stat"><div className="stat-label">Participating next round</div><div className="stat-value">{participating} / {sites.length}</div></div>
        <div className="stat"><div className="stat-label">Drift alerts</div><div className="stat-value">{drift}</div></div>
        <div className="stat"><div className="stat-label">Federated training</div>
          <div className="stat-value">{running ? <Badge tone="blue">Training</Badge> : <span className="secondary">Idle</span>}</div>
          {running && <div className="stat-hint mono">{running.run_id}</div>}</div>
      </div>

      <div className="card">
        <div className="card-title" style={{ flexWrap: 'wrap' }}>
          <h2>Hospitals</h2>
          <div className="row" style={{ gap: '0.5rem' }}>
            <span className="small muted">Operational status reported by each hospital's Site Agent</span>
            <button className="btn btn-small" onClick={() => { setForm({ name: '', location: '', num_patients: 400 }); setAdding(true); }}>Add hospital</button>
          </div>
        </div>
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Hospital</th><th>Status</th><th>Site Agent</th><th>Data readiness</th><th>Drift</th>
                <th>Participation</th><th>Model in use</th><th>Last successful training</th><th className="right">Actions</th>
              </tr>
            </thead>
            <tbody>
              {sites.map((s) => {
                const beat = s.agent?.heartbeat;
                const expanded = open === s.site_id;
                return (
                  <React.Fragment key={s.site_id}>
                    <tr className={expanded ? 'selected-row' : undefined}>
                      <td style={{ minWidth: 180 }}><SiteName site={s} /></td>
                      <td className="nowrap"><Badge tone="green">Active</Badge></td>
                      <td className="nowrap"><AgentBadge state={s.agent?.state} />
                        <span className="sub">{s.agent?.last_heartbeat ? dateTime(s.agent.last_heartbeat) : 'Agent has not reported recently.'}</span></td>
                      <td className="nowrap"><ReadinessBadge status={beat?.data_readiness_status} />
                        {issueList(beat?.readiness_issues) && <span className="sub">{issueList(beat?.readiness_issues)}</span>}</td>
                      <td className="nowrap"><DriftBadge status={beat?.drift_status} />
                        {beat && beat.drift_features.length > 0 && <span className="sub">{beat.drift_features.join(', ')}</span>}</td>
                      <td className="nowrap"><ParticipationBadge participation={s.participation} skipping={!!s.skip_next_round} automation={s.automation_enabled} /></td>
                      <td className="mono small nowrap">{beat?.current_model_version?.progression || <span className="muted">none</span>}</td>
                      <td className="small secondary nowrap">{s.last_successful_training ? dateTime(s.last_successful_training) : 'Never'}</td>
                      <td className="right nowrap">
                        <div className="row" style={{ gap: '0.4rem', justifyContent: 'flex-end', flexWrap: 'nowrap' }}>
                          <button className="btn btn-small" aria-expanded={expanded} onClick={() => setOpen(expanded ? null : s.site_id)}>
                            {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />} Details
                          </button>
                          {!s.is_this_node && <button className="btn btn-small" onClick={() => setDisabling(s)}>Disable</button>}
                        </div>
                      </td>
                    </tr>
                    {expanded && <tr className="detail-row"><td colSpan={9}><HeartbeatDetails site={s} /></td></tr>}
                  </React.Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="small muted" style={{ marginTop: '0.75rem' }}>
          Participation and automation are set by each hospital's administrator. A hospital that is paused, skipping a round or
          blocked by its data readiness check is left out of that round; this is recorded, not treated as a failure.
        </p>
      </div>

      {removed.length > 0 && (
        <div className="card">
          <div className="card-title"><h2>Disabled hospitals</h2><span className="small muted">Not part of training rounds</span></div>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Hospital</th><th>Status</th><th className="right">Actions</th></tr></thead>
              <tbody>
                {removed.map((r) => (
                  <tr key={r.site_id}>
                    <td>{r.name}<span className="sub mono">{r.site_id}</span></td>
                    <td><Badge tone="grey">Disabled</Badge></td>
                    <td className="right"><button className="btn btn-small" disabled={busy} onClick={() => act(() => api.restoreSite(r.site_id))}>Enable</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <PolicyCard policy={policy} reload={loadExtras} />

      {disabling && (
        <ConfirmDialog title={`Disable ${disabling.name}?`} confirmLabel="Disable hospital" busy={busy}
                       onCancel={() => { setDisabling(null); setError(null); }}
                       onConfirm={async () => { if (await act(() => api.removeSite(disabling.site_id))) setDisabling(null); }}>
          <p className="small secondary">
            {disabling.name} will be left out of every training round until it is enabled again. Its data stays at the hospital,
            nothing is deleted, and the change is recorded in the audit log.
          </p>
          <ErrorNotice error={error} />
        </ConfirmDialog>
      )}
      {adding && (
        <ConfirmDialog title="Add hospital" confirmLabel="Add hospital" busy={busy} confirmDisabled={form.name.trim().length < 2}
                       onCancel={() => { setAdding(false); setError(null); }}
                       onConfirm={async () => { if (await act(() => api.addSite({ ...form, name: form.name.trim(), location: form.location.trim() }))) setAdding(false); }}>
          <p className="small secondary">The hospital joins the federation. In this prototype its records are a synthetic cohort generated at the new node.</p>
          <label className="field">Name<input className="input" value={form.name} maxLength={60} onChange={(e) => setForm({ ...form, name: e.target.value })} /></label>
          <label className="field">Location<input className="input" value={form.location} maxLength={60} onChange={(e) => setForm({ ...form, location: e.target.value })} /></label>
          <label className="field">Patients (synthetic cohort)
            <input className="input" type="number" min={100} max={3000} value={form.num_patients} onChange={(e) => setForm({ ...form, num_patients: Number(e.target.value) })} />
          </label>
          <ErrorNotice error={error} />
        </ConfirmDialog>
      )}
    </>
  );
};

// ---------------------------------------------------------------------------------------------
// Hospital administrator: their own hospital
// ---------------------------------------------------------------------------------------------

type Pending = { kind: 'skip' | 'pause' | 'automation-off' } | null;

const ReadinessCard: React.FC<{ checks: LocalChecks | null | undefined; onConfirmRecords: () => void; busy: boolean }> = ({ checks, onConfirmRecords, busy }) => {
  if (!checks) {
    return <div className="card"><EmptyState title="No readiness check yet">Run the Site Agent's checks to see whether this hospital's data is ready for training.</EmptyState></div>;
  }
  const r = checks.readiness;
  const recordIssue = r.checks.find((c) => c.check === 'record_count' && !c.passed);
  return (
    <div className="card stack">
      <Section title="Data readiness" hint={`Checked ${dateTime(r.checked_at)}`} actions={<ReadinessBadge status={r.status} />}>
        {r.status === 'blocked' && <div className="notice notice-error">Training blocked due to data readiness validation. This hospital is left out of training rounds until the issues below are resolved.</div>}
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Check</th><th>Result</th><th>Detail</th></tr></thead>
            <tbody>
              {r.checks.map((c) => (
                <tr key={c.check}>
                  <td>{CHECK_LABELS[c.check] || c.check}</td>
                  <td>{c.passed ? <Badge tone="green">Passed</Badge> : c.blocking ? <Badge tone="red">Blocks training</Badge> : <Badge tone="amber">Warning</Badge>}</td>
                  <td className="small secondary">{c.detail}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {recordIssue && (
          <div className="well small stack">
            <span>The number of records changed more than expected since the last training. If the change is genuine (for example a data import), confirm it to accept the new count.</span>
            <div><button className="btn btn-small" disabled={busy} onClick={onConfirmRecords}>Confirm record count</button></div>
          </div>
        )}
      </Section>
    </div>
  );
};

const DriftCard: React.FC<{ checks: LocalChecks | null | undefined }> = ({ checks }) => {
  const d = checks?.drift;
  return (
    <div className="card stack">
      <Section title="Drift monitoring" hint="Alerts only: drift never changes the model on its own" actions={<DriftBadge status={d?.status} />}>
        {!d ? <EmptyState title="No drift check yet" />
          : d.status === 'no_baseline' ? <p className="small secondary">Drift is measured against this hospital's data at its last successful training. It starts after the first training this hospital takes part in.</p>
          : d.signals.length === 0 ? <p className="small secondary">No drift detected since the last training ({dateTime(d.checked_at)}).</p> : (
            <>
              <div className="table-wrap">
                <table className="table">
                  <thead><tr><th>Signal</th><th>Input</th><th className="num">Change</th></tr></thead>
                  <tbody>
                    {d.signals.map((s, i) => (
                      <tr key={i}>
                        <td>{DRIFT_LABELS[s.signal] || s.signal}</td>
                        <td className="mono small">{s.feature || '-'}</td>
                        <td className="num">{s.signal === 'input_shift' ? `${fmt(s.value, 2)} SD` : pct(s.value, 1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="small muted">Review the change with the clinical team. Retraining or a rollback is decided by people, not by the agent.</p>
            </>
          )}
      </Section>
    </div>
  );
};

const HospitalSite: React.FC<{ siteId: string }> = ({ siteId }) => {
  const [site, setSite] = useState<Site | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [pending, setPending] = useState<Pending>(null);
  const [reason, setReason] = useState('');
  const [message, setMessage] = useState<string | null>(null);

  const load = useCallback(() => { api.site(siteId).then((s) => { setSite(s); setError(null); }).catch((e) => setError(e.message)); }, [siteId]);
  useEffect(load, [load]);

  const act = async (fn: () => Promise<unknown>, done: string) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
      setMessage(done);
      setPending(null);
      setReason('');
      load();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  if (error && !site) return <ErrorNotice error={`Could not load your hospital: ${error}`} />;
  if (!site) return <div className="card"><Loading what="Loading your hospital" /></div>;
  const beat = site.agent?.heartbeat;
  const paused = site.participation === 'PAUSED';

  return (
    <>
      <ErrorNotice error={error} />
      {message && <div className="notice notice-ok">{message}</div>}
      <div className="stat-strip">
        <div className="stat"><div className="stat-label">Site Agent</div><div className="stat-value"><AgentBadge state={site.agent?.state} /></div>
          <div className="stat-hint">{site.agent?.last_heartbeat ? `Last heartbeat ${dateTime(site.agent.last_heartbeat)}` : 'Agent has not reported recently.'}</div></div>
        <div className="stat"><div className="stat-label">Data readiness</div><div className="stat-value"><ReadinessBadge status={site.local_checks?.readiness.status ?? beat?.data_readiness_status} /></div></div>
        <div className="stat"><div className="stat-label">Training participation</div><div className="stat-value"><ParticipationBadge participation={site.participation} skipping={!!site.skip_next_round} /></div></div>
        <div className="stat"><div className="stat-label">Model in use</div><div className="stat-value mono" style={{ fontSize: '0.95rem' }}>{beat?.current_model_version?.unified || beat?.current_model_version?.progression || 'none'}</div>
          <div className="stat-hint">{site.last_successful_training ? `Last trained ${date(site.last_successful_training)}` : 'Not trained yet'}</div></div>
      </div>

      <div className="grid-2">
        <div className="card stack">
          <Section title="Site Agent" hint="Local service of this hospital"
                   actions={<button className="btn btn-small" disabled={busy} onClick={() => act(() => api.runAgentCheck(siteId), 'The Site Agent checked the local data and reported to the federation.')}>
                     <RefreshCw size={14} /> Run checks now</button>}>
            <KeyValues items={[
              ['Hospital', `${site.name} (${site.code || site.site_id})`],
              ['Automation', site.automation_enabled ? <Badge tone="green">Enabled</Badge> : <Badge tone="amber">Paused</Badge>],
              ['Last heartbeat', site.agent?.last_heartbeat ? dateTime(site.agent.last_heartbeat) : 'Agent has not reported recently.'],
              ['Records at this hospital', site.records.toLocaleString()],
            ]} />
            <p className="small secondary">
              The agent checks this hospital's data before training, trains and evaluates locally when the hospital takes part, watches for
              drift and reports its status. It never sends patient records, never diagnoses and never activates a model.
              {site.automation_enabled ? ' With automation enabled it joins scheduled rounds and rolls back a model that fails to load.' :
                ' Automation is paused: it keeps checking and reporting, but does not join scheduled rounds or roll back on its own.'}
            </p>
            <div>
              {site.automation_enabled
                ? <button className="btn btn-small" disabled={busy} onClick={() => setPending({ kind: 'automation-off' })}><Pause size={14} /> Pause automation</button>
                : <button className="btn btn-small btn-primary" disabled={busy} onClick={() => act(() => api.setAutomation(siteId, true), 'Automation resumed.')}><Play size={14} /> Resume automation</button>}
            </div>
          </Section>
        </div>
        <div className="card stack">
          <Section title="Training participation" hint="Whether this hospital takes part in federated training rounds">
            {paused ? <div className="notice notice-warn">This hospital is paused and is left out of every training round until you resume.</div>
              : site.skip_next_round ? <div className="notice notice-warn">Hospital opted out of this training round{site.skip_next_round.reason ? `: ${site.skip_next_round.reason}` : ''}.</div>
              : <p className="small secondary">This hospital takes part in the next training round, if its data passes the readiness check.</p>}
            <div className="row" style={{ gap: '0.5rem' }}>
              {paused || site.skip_next_round
                ? <button className="btn btn-small btn-primary" disabled={busy} onClick={() => act(() => api.setParticipation(siteId, paused ? 'resume' : 'participate'), 'This hospital takes part in training again.')}>
                    <Play size={14} /> {paused ? 'Resume participation' : 'Participate in next round'}</button>
                : <>
                    <button className="btn btn-small" disabled={busy} onClick={() => setPending({ kind: 'skip' })}><SkipForward size={14} /> Skip next round</button>
                    <button className="btn btn-small" disabled={busy} onClick={() => setPending({ kind: 'pause' })}><Pause size={14} /> Pause participation</button>
                  </>}
            </div>
            <KeyValues items={[
              ['Last training', site.last_training ? dateTime(site.last_training) : 'Never'],
              ['Last successful training', site.last_successful_training ? dateTime(site.last_successful_training) : 'Never'],
            ]} />
          </Section>
        </div>
      </div>

      <ReadinessCard checks={site.local_checks} busy={busy}
                     onConfirmRecords={() => act(() => api.confirmRecordCount(siteId), 'The new record count was confirmed.')} />
      <DriftCard checks={site.local_checks} />

      {pending && (
        <ConfirmDialog
          title={pending.kind === 'skip' ? 'Skip the next training round?' : pending.kind === 'pause' ? 'Pause training participation?' : 'Pause Site Agent automation?'}
          confirmLabel={pending.kind === 'skip' ? 'Skip next round' : pending.kind === 'pause' ? 'Pause participation' : 'Pause automation'}
          busy={busy}
          onCancel={() => { setPending(null); setReason(''); setError(null); }}
          onConfirm={() => pending.kind === 'automation-off'
            ? act(() => api.setAutomation(siteId, false, reason.trim()), 'Automation paused. The agent keeps reporting.')
            : act(() => api.setParticipation(siteId, pending.kind as 'skip' | 'pause', reason.trim()),
                  pending.kind === 'skip' ? 'This hospital will sit out the next training round.' : 'Participation paused.')}
        >
          <p className="small secondary">
            {pending.kind === 'skip' ? 'This hospital is left out of the next training round only, then takes part again.'
              : pending.kind === 'pause' ? 'This hospital is left out of every training round until you resume.'
              : 'The agent keeps checking and reporting, but stops joining scheduled rounds and rolling back automatically. Manual actions stay available.'}
            {' '}The change is recorded in the audit log and reported to the federation.
          </p>
          <ReasonField label="Reason (optional, recorded in the audit log)" value={reason} onChange={setReason}
                       placeholder={pending.kind === 'skip' ? 'For example: EHR migration this week' : undefined} />
          <ErrorNotice error={error} />
        </ConfirmDialog>
      )}
    </>
  );
};

export const SitesPage: React.FC<{ isAdmin: boolean; user: User }> = ({ isAdmin, user }) => {
  const [sites, setSites] = useState<Site[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(() => { api.sites().then(setSites).catch((e) => setError(e.message)); }, []);
  useEffect(() => { if (isAdmin) load(); }, [isAdmin, load]);

  return (
    <div className="page admin-page">
      <PageHeader icon={<Building2 size={28} />} title={isAdmin ? 'Sites' : `Hospital operations · ${user.hospital_id ? hospitalLabel(user.hospital_id) : ''}`}>
        {isAdmin
          ? 'Every hospital in the federation: its Site Agent, data readiness, drift, training participation and the model it uses.'
          : 'Your hospital\'s Site Agent, data readiness, drift monitoring and training participation.'}
      </PageHeader>
      <SyntheticDataNotice />
      <DataStaysNotice />
      {!isAdmin ? (user.hospital_id ? <HospitalSite siteId={user.hospital_id} /> : <ErrorNotice error="Your account is not linked to a hospital." />)
        : error ? <ErrorNotice error={`Could not load sites: ${error}`} />
        : !sites ? <div className="card"><Loading what="Loading sites" /></div>
        : sites.length === 0 ? <div className="card"><EmptyState title="No sites registered">Sites appear here once they join the federation.</EmptyState></div>
        : <FederationSites sites={sites} reload={load} />}
    </div>
  );
};
