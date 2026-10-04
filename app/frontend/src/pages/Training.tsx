import React, { useEffect, useRef, useState } from 'react';
import { api } from '../services/api';
import { RemovedSite, Run, Site } from '../types';
import { Activity, Building2, CalendarClock, Info, Network, ShieldCheck, Workflow } from 'lucide-react';
import { ErrorNotice, Loading, MiniStat, PageHeader, StatusPill, SyntheticDataNotice } from '../components/Common';
import { FederationGraph } from '../components/FederationGraph';
import { HospitalPanel, latestResult } from '../components/HospitalPanel';
import { RemoteCyclePanel } from '../components/RemoteCycle';
import { ALGORITHM_LABELS, date, fmt, headlineMetric, METRIC_LABELS } from '../components/format';

const NEW_HOSPITAL = { name: '', location: '', num_patients: 400 };

export const TrainingPage: React.FC<{ isAdmin: boolean; onOpenVersions: () => void }> = ({ isAdmin, onOpenVersions }) => {
  const [sites, setSites] = useState<Site[] | null>(null);
  const [runs, setRuns] = useState<Run[]>([]);
  const [removed, setRemoved] = useState<RemovedSite[]>([]);
  const [run, setRun] = useState<Run | null>(null);
  const [nextCycle, setNextCycle] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [form, setForm] = useState(NEW_HOSPITAL);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<number>();

  const poll = (runId: string) => {
    window.clearTimeout(timer.current);
    api.run(runId).then((r) => {
      setRun(r);
      if (r.status === 'running') timer.current = window.setTimeout(() => poll(runId), 1500);
    }).catch((e) => setError(e.message));
  };

  const loadHospitals = () => {
    api.sites().then(setSites).catch((e) => setError(e.message));
    if (isAdmin) api.removedSites().then(setRemoved).catch(() => undefined);
  };

  useEffect(() => {
    loadHospitals();
    api.runs().then((all) => {
      setRuns(all);
      if (all[0]) poll(all[0].run_id);
    }).catch(() => undefined);
    api.overview().then((o) => {
      const due = o.schedule.map((s) => s.next_due_at).filter((d): d is string => !!d).sort();
      setNextCycle(due[0] ?? null);
    }).catch(() => undefined);
    return () => window.clearTimeout(timer.current);
  }, []);

  const act = async (action: () => Promise<unknown>) => {
    setError(null);
    try {
      await action();
      loadHospitals();
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const addHospital = (e: React.FormEvent) => {
    e.preventDefault();
    act(async () => {
      await api.addSite(form);
      setForm(NEW_HOSPITAL);
      setAdding(false);
    });
  };

  const removeHospital = (site: Site) => {
    if (!window.confirm(`Remove ${site.name} from the monthly training cycle? Its data stays at the hospital and it can be added back.`)) return;
    if (selected === site.site_id) setSelected(null);
    act(() => api.removeSite(site.site_id));
  };

  if (!sites) return <div className="page">{error ? <ErrorNotice error={error} /> : <Loading />}</div>;
  const selectedSite = sites.find((s) => s.site_id === selected) || null;

  return (
    <div className="page admin-page">
      <PageHeader icon={<Network size={28} />} title="Federated training">
        Each hospital trains its own copy of the model on its own patients. Only the model's weights and biases go to the cloud,
        which combines them into one general model and sends it back. This runs automatically on the 30th of every month.
      </PageHeader>
      <SyntheticDataNotice />
      <ErrorNotice error={error} />

      <div className="grid-4">
        <MiniStat tone="blue" icon={<Building2 size={20} />} label="Hospitals in the cycle" value={sites.length}
                  sub={`${sites.reduce((n, s) => n + s.records, 0).toLocaleString()} patients in total`} />
        <MiniStat tone="violet" icon={<Activity size={20} />} label="Current cycle" value={run ? <StatusPill status={run.status} /> : 'none yet'}
                  sub={run ? `Round ${run.current_round} / ${run.config.rounds} · ${ALGORITHM_LABELS[run.config.algorithm]}` : undefined} />
        <MiniStat tone="green" icon={<ShieldCheck size={20} />} label="Privacy" value={run?.config.dp_enabled ? 'DP-SGD on' : 'DP-SGD off'}
                  sub={run ? `noise ${run.config.noise_multiplier} · clip ${run.config.clip_norm}` : undefined} />
        <MiniStat tone="amber" icon={<CalendarClock size={20} />} label="Next monthly cycle" value={nextCycle ? date(nextCycle) : 'not scheduled'}
                  sub={`${runs.length} cycle${runs.length === 1 ? '' : 's'} so far`} />
      </div>

      <div className="card stack">
        <div className="card-title" style={{ marginBottom: 0 }}>
          <h2><Workflow size={18} /> Monthly training cycle</h2>
          <span className="small secondary">
            {run ? <>{run.run_id} <StatusPill status={run.status} /></> : 'No training cycle yet'}
          </span>
        </div>
        <FederationGraph sites={sites} run={run} nextCycle={nextCycle} />
      </div>

      <div className="card stack">
        <div className="card-title" style={{ marginBottom: 0 }}>
          <h2><Building2 size={18} /> Hospitals</h2>
          {isAdmin && !adding && <button className="btn btn-small" type="button" onClick={() => setAdding(true)}>+ Add hospital</button>}
        </div>
        <p className="small secondary" style={{ margin: 0 }}>Select a hospital to see how its model is doing and its training activity.</p>

        {adding && (
          <form className="well stack" onSubmit={addHospital}>
            <div className="form-grid">
              <label className="field">Hospital name
                <input className="input" required minLength={2} maxLength={60} value={form.name}
                       onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder="Hospital D - City Hospital" />
              </label>
              <label className="field">Location
                <input className="input" maxLength={60} value={form.location}
                       onChange={(e) => setForm({ ...form, location: e.target.value })} placeholder="Noida, Uttar Pradesh" />
              </label>
              <label className="field">Number of patients
                <input className="input" type="number" min={100} max={3000} value={form.num_patients}
                       onChange={(e) => setForm({ ...form, num_patients: Number(e.target.value) })} />
              </label>
            </div>
            <p className="small muted" style={{ margin: 0 }}>Prototype: the new hospital gets a synthetic patient cohort of this size.</p>
            <div className="row">
              <button className="btn btn-primary" type="submit">Add hospital</button>
              <button className="btn" type="button" onClick={() => { setAdding(false); setForm(NEW_HOSPITAL); }}>Cancel</button>
            </div>
          </form>
        )}

        <div className="hosp-grid">
          {sites.map((site) => {
            const latest = latestResult(runs, site.site_id);
            const metric = headlineMetric(latest?.run.config.task || 'progression');
            return (
              <div key={site.site_id} className={`hosp-card ${selected === site.site_id ? 'selected' : ''}`}>
                <button type="button" className="hosp-open" aria-pressed={selected === site.site_id}
                        onClick={() => setSelected(selected === site.site_id ? null : site.site_id)}>
                  <strong>{site.name}</strong>
                  <span className="small muted">{site.location}{site.is_this_node ? ' · this node' : ''}</span>
                  <span className="hosp-score">
                    {latest ? <>{METRIC_LABELS[metric]} <b>{fmt(latest.result[metric])}</b> · ROC-AUC <b>{fmt(latest.result.roc_auc)}</b></> : 'not trained yet'}
                  </span>
                  <span className="small secondary">{site.records} patients</span>
                </button>
                {isAdmin && !site.is_this_node && (
                  <button type="button" className="btn btn-small btn-danger hosp-remove" onClick={() => removeHospital(site)}
                          aria-label={`Remove ${site.name}`}>Remove</button>
                )}
              </div>
            );
          })}
        </div>

        {isAdmin && removed.length > 0 && (
          <div className="small secondary">
            Removed:{' '}
            {removed.map((s) => (
              <span key={s.site_id} style={{ marginRight: '0.75rem' }}>
                {s.name}{' '}
                <button type="button" className="btn btn-small" onClick={() => act(() => api.restoreSite(s.site_id))}>Add back</button>
              </span>
            ))}
          </div>
        )}
      </div>

      {selectedSite && <HospitalPanel site={selectedSite} runs={runs} onClose={() => setSelected(null)} />}

      {isAdmin && <RemoteCyclePanel onOpenVersions={onOpenVersions} />}

      <div className="card stack">
        <h2 className="row" style={{ gap: '0.5rem' }}><Info size={18} /> How one round works</h2>
        <ol className="secondary" style={{ margin: 0, paddingLeft: '1.2rem' }}>
          <li>The cloud sends the same general model to every hospital.</li>
          <li>Each hospital trains its copy on its own patients. Extra privacy protection limits how much any one patient can affect the model and adds a little random noise, so no single patient can be worked out from it.</li>
          <li>Before anything is sent, a gatekeeper checks it against a list of what is allowed to leave. Anything else is blocked.</li>
          <li>The cloud combines the hospitals' weights and biases into a new general model. Hospitals with more patients count for more.</li>
          <li>Each hospital tests the new model on patients it kept aside, and reports only the scores.</li>
        </ol>
        <div className="grid-2" style={{ gridTemplateColumns: '1fr 1fr', gap: '0.75rem' }}>
          <div className="well small">
            <strong>Sent to the cloud</strong>
            <ul style={{ margin: '0.3rem 0 0', paddingLeft: '1.1rem' }}>
              <li>the model's weights and biases: the only thing used to build the general model</li>
              <li>how many patients it trained on, so bigger hospitals count for more</li>
              <li>test scores and totals, such as "40 patients in this group", shown on this page</li>
              <li>overall averages, used to even out differences between hospital equipment</li>
            </ul>
          </div>
          <div className="well small">
            <strong>Stays at the hospital</strong>
            <ul style={{ margin: '0.3rem 0 0', paddingLeft: '1.1rem' }}>
              <li>patient records</li>
              <li>names, patient codes or anything that identifies a person</li>
              <li>doctors' notes or any written text</li>
              <li>anything not on the allowed list</li>
            </ul>
          </div>
        </div>
        <p className="small muted" style={{ margin: 0 }}>
          In this prototype all hospitals are simulated on one computer, so the gatekeeper in the software keeps the data
          apart. In a real deployment each hospital would run on its own server.
        </p>
      </div>
    </div>
  );
};
