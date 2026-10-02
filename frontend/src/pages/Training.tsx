import React, { useEffect, useRef, useState } from 'react';
import { api } from '../services/api';
import { Run, RunConfig, Site } from '../types';
import { ErrorNotice, Loading, StatusPill, SyntheticDataNotice } from '../components/Common';
import { RunReport } from '../components/RunReport';
import { ALGORITHM_LABELS, dateTime } from '../components/format';
import type { Page } from '../App';

const DEFAULTS: RunConfig = {
  task: 'progression',
  algorithm: 'fedavg',
  site_ids: [],
  rounds: 10,
  local_epochs: 1,
  batch_size: 16,
  learning_rate: 0.05,
  dp_enabled: true,
  noise_multiplier: 1.8,
  clip_norm: 2.0,
  seed: 42,
};

export const TrainingPage: React.FC<{ isAdmin: boolean; onNavigate: (page: Page) => void }> = ({ isAdmin, onNavigate }) => {
  const [sites, setSites] = useState<Site[] | null>(null);
  const [config, setConfig] = useState<RunConfig>(DEFAULTS);
  const [run, setRun] = useState<Run | null>(null);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<number>();

  const poll = (runId: string) => {
    window.clearTimeout(timer.current);
    api.run(runId).then((r) => {
      setRun(r);
      if (r.status === 'running') timer.current = window.setTimeout(() => poll(runId), 1500);
    }).catch((e) => setError(e.message));
  };

  useEffect(() => {
    api.sites().then((s) => {
      setSites(s);
      setConfig((c) => ({ ...c, site_ids: s.map((x) => x.site_id) }));
    }).catch((e) => setError(e.message));
    api.runs().then((runs) => { if (runs[0]) poll(runs[0].run_id); }).catch(() => undefined);
    return () => window.clearTimeout(timer.current);
  }, []);

  const start = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      const started = await api.startRun(config);
      poll(started.run_id);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const set = <K extends keyof RunConfig>(key: K, value: RunConfig[K]) => setConfig({ ...config, [key]: value });
  const toggleSite = (id: string) =>
    set('site_ids', config.site_ids.includes(id) ? config.site_ids.filter((s) => s !== id) : [...config.site_ids, id]);
  const running = run?.status === 'running';

  if (!sites) return <div className="page">{error ? <ErrorNotice error={error} /> : <Loading />}</div>;

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Federated training</h1>
          <p>Train a new model version across the participating hospitals. Patient records never leave a site; only model updates do.</p>
        </div>
      </div>
      <SyntheticDataNotice />
      <ErrorNotice error={error} />

      <div className="grid-2">
        <form className="card stack" onSubmit={start}>
          <h2>New training run</h2>
          {!isAdmin && <div className="notice notice-info small">Only a site administrator can start training.</div>}
          <div className="form-grid">
            <label className="field">Task
              <select className="input" value={config.task} onChange={(e) => set('task', e.target.value as RunConfig['task'])}>
                <option value="progression">sMCI vs pMCI at 24 months (primary)</option>
                <option value="staging">CN / MCI / AD staging (pipeline check)</option>
              </select>
            </label>
            <label className="field">Aggregation
              <select className="input" value={config.algorithm} onChange={(e) => set('algorithm', e.target.value as RunConfig['algorithm'])}>
                <option value="fedavg">FedAvg (default)</option>
                <option value="scaffold">SCAFFOLD (PRD design; same accuracy here)</option>
                <option value="fedprox">FedProx (same accuracy here)</option>
              </select>
            </label>
            <label className="field">Rounds
              <input className="input" type="number" min={1} max={50} value={config.rounds} onChange={(e) => set('rounds', Number(e.target.value))} />
            </label>
            <label className="field">Local epochs per round
              <input className="input" type="number" min={1} max={5} value={config.local_epochs} onChange={(e) => set('local_epochs', Number(e.target.value))} />
            </label>
            <label className="field">Batch size
              <input className="input" type="number" min={4} max={128} value={config.batch_size} onChange={(e) => set('batch_size', Number(e.target.value))} />
            </label>
            <label className="field">Learning rate
              <input className="input" type="number" step="any" min={0.001} max={1} value={config.learning_rate} onChange={(e) => set('learning_rate', Number(e.target.value))} />
            </label>
          </div>
          <div>
            <h3 className="secondary" style={{ marginBottom: '0.4rem' }}>Participating sites</h3>
            {sites.map((s) => (
              <label key={s.site_id} className="checkbox">
                <input type="checkbox" checked={config.site_ids.includes(s.site_id)} onChange={() => toggleSite(s.site_id)} />
                {s.name} <span className="muted small">({s.connection})</span>
              </label>
            ))}
          </div>
          <div>
            <label className="checkbox">
              <input type="checkbox" checked={config.dp_enabled} onChange={(e) => set('dp_enabled', e.target.checked)} />
              Differential privacy (DP-SGD) during local training
            </label>
            {config.dp_enabled ? (
              <div className="form-grid" style={{ marginTop: '0.5rem' }}>
                <label className="field">Noise multiplier
                  <input className="input" type="number" step="any" min={0.3} max={10} value={config.noise_multiplier} onChange={(e) => set('noise_multiplier', Number(e.target.value))} />
                </label>
                <label className="field">Per-patient clipping norm
                  <input className="input" type="number" step="any" min={0.1} max={10} value={config.clip_norm} onChange={(e) => set('clip_norm', Number(e.target.value))} />
                </label>
              </div>
            ) : (
              <p className="small muted">Without DP the release gate will reject the model (privacy budget must be epsilon 5 or less).</p>
            )}
          </div>
          <div className="row">
            <button className="btn btn-primary" type="submit" disabled={!isAdmin || running || config.site_ids.length < 2}>
              Start training
            </button>
            {running && isAdmin && <button className="btn btn-danger" type="button" onClick={() => api.stopRun(run!.run_id)}>Stop run</button>}
          </div>
        </form>

        <div className="card stack">
          <h2>How one round works</h2>
          <ol className="secondary" style={{ margin: 0, paddingLeft: '1.2rem' }}>
            <li>The server sends the current global model (and, for SCAFFOLD, its control variate) to each site.</li>
            <li>Each site trains on its own patients. With DP-SGD every patient's gradient is clipped and noise is added.</li>
            <li>The site's egress guard checks the outgoing payload against an allow-list.</li>
            <li>The server averages the updates, weighted by sample count, into the next global model.</li>
            <li>Each site scores the new model on its own held-out patients and reports only the metrics.</li>
          </ol>
          <div className="grid-2" style={{ gridTemplateColumns: '1fr 1fr', gap: '0.75rem' }}>
            <div className="well small">
              <strong>Leaves a site</strong>
              <ul style={{ margin: '0.3rem 0 0', paddingLeft: '1.1rem' }}>
                <li>weight updates</li><li>SCAFFOLD control-variate updates</li><li>number of training samples</li>
                <li>aggregate metrics and group counts</li><li>harmonisation sums (counts, sums, XᵀX)</li>
              </ul>
            </div>
            <div className="well small">
              <strong>Never leaves a site</strong>
              <ul style={{ margin: '0.3rem 0 0', paddingLeft: '1.1rem' }}>
                <li>patient rows, even standardised</li><li>patient codes or identifiers</li><li>free text of any kind</li>
                <li>anything the allow-list does not name</li>
              </ul>
            </div>
          </div>
          <p className="small muted">
            All three hospitals run inside this node's process for the prototype. The boundary is enforced in code, not by a network.
          </p>
        </div>
      </div>

      {run && (
        <div className="card stack">
          <div className="card-title" style={{ marginBottom: 0 }}>
            <h2>
              {run.run_id} <StatusPill status={run.status} />
            </h2>
            <span className="small secondary">
              {ALGORITHM_LABELS[run.config.algorithm]} · started {dateTime(run.started_at)} by {run.started_by}
            </span>
          </div>
          <div>
            <div className="small secondary" style={{ marginBottom: '0.3rem' }}>Round {run.current_round} of {run.config.rounds}</div>
            <div className="progress"><div style={{ width: `${(run.current_round / run.config.rounds) * 100}%` }} /></div>
          </div>
          <RunReport run={run} sites={sites} />
          {run.model_status === 'released' && isAdmin && (
            <div className="notice notice-ok">
              {run.model_version} passed the release gate. It is not used until you{' '}
              <a href="#" onClick={(e) => { e.preventDefault(); onNavigate('models'); }}>activate it</a>.
            </div>
          )}
        </div>
      )}
    </div>
  );
};
