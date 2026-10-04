import React, { useEffect, useRef, useState } from 'react';
import { ArrowRight, Download, Play, Send, Upload, Users } from 'lucide-react';
import { api, downloadFile } from '../services/api';
import { RemoteCycle } from '../types';
import { ErrorNotice, Pill } from './Common';
import { dateTime, fmt } from './format';

const STEP_HELP = 'python -m scripts.site_train --package <model file> --data <their CSV> --site-id <short name>';

/** Admin: train the general model with team members / real hospitals that exchange files with this node. */
export const RemoteCyclePanel: React.FC<{ onOpenVersions: () => void }> = ({ onOpenVersions }) => {
  const [cycles, setCycles] = useState<RemoteCycle[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const files = useRef<HTMLInputElement>(null);

  const load = () => api.remoteCycles().then(setCycles).catch((e) => setError(e.message));
  useEffect(() => { load(); }, []);

  const act = async (action: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      await action();
      await load();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const current = cycles?.find((c) => c.status === 'collecting') ?? null;
  const past = (cycles ?? []).filter((c) => c.status === 'completed');

  const download = (c: RemoteCycle) => act(async () => {
    downloadFile(`fedxai-${c.cycle_id}-model.json`, JSON.stringify(await api.remotePackage(c.cycle_id)), 'application/json');
  });
  const upload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const picked = Array.from(e.target.files ?? []);
    e.target.value = '';
    if (!current || picked.length === 0) return;
    act(async () => {
      const failed: string[] = [];
      for (const file of picked) {
        try {
          await api.uploadRemoteUpdate(current.cycle_id, file);
        } catch (err) {
          failed.push(`${file.name}: ${(err as Error).message}`);
        }
      }
      if (failed.length) throw new Error(failed.join(' · '));
      setMessage(`${picked.length} update file${picked.length === 1 ? '' : 's'} accepted.`);
    });
  };
  const run = (c: RemoteCycle) => {
    if (!window.confirm(`Combine the ${Object.keys(c.updates).length} site updates into the next version of ${c.base_version}?`)) return;
    act(() => api.runRemoteCycle(c.cycle_id));
  };

  return (
    <div className="card stack">
      <div className="card-title" style={{ marginBottom: 0 }}>
        <h2><Users size={18} /> Team training cycle</h2>
        {!current && <button className="btn btn-primary btn-small" disabled={busy} onClick={() => act(api.createRemoteCycle)}>Start a new cycle</button>}
      </div>
      <p className="small secondary">
        Train the general model with team members or real hospitals on their own data. They receive the model as a file,
        train it on their computer, and send back an update file that holds only weight changes, a patient count and scores.
      </p>
      <ErrorNotice error={error} />
      {message && <div className="notice notice-ok small">{message}</div>}

      {current && (
        <div className="stack">
          <div className="small secondary">
            Cycle <span className="mono">{current.cycle_id}</span> on <strong className="mono">{current.base_version}</strong> ·
            {' '}{current.training.local_epochs} local epoch · learning rate {current.training.learning_rate} ·
            {' '}DP-SGD {current.training.dp_enabled ? `on (noise ${current.training.noise_multiplier}, clip ${current.training.clip_norm})` : 'off'}
          </div>
          <ol className="cycle-steps">
            <li>
              <div><strong><Send size={14} /> Send the model</strong>
                <div className="small muted">Download the package and send the same file to every team member.</div></div>
              <button className="btn btn-small" disabled={busy} onClick={() => download(current)}><Download size={13} /> Model package</button>
            </li>
            <li>
              <div><strong>Each member trains it on their data</strong>
                <div className="small muted">From the FedXAI folder, with the requirements installed:</div>
                <code className="cmd">{STEP_HELP}</code></div>
            </li>
            <li>
              <div><strong><Upload size={14} /> Upload their update files</strong>
                <div className="small muted">Each file is re-checked against the egress allow-list and must belong to this cycle.</div></div>
              <button className="btn btn-small" disabled={busy} onClick={() => files.current?.click()}><Upload size={13} /> Upload updates</button>
              <input ref={files} type="file" accept=".json,application/json" multiple hidden onChange={upload} />
            </li>
          </ol>
          {Object.keys(current.updates).length > 0 && (
            <table className="table small">
              <thead><tr><th>Site</th><th className="num">Training patients</th><th className="num">PR-AUC before → after</th><th className="num">Epsilon</th><th>Trained</th><th>Received</th></tr></thead>
              <tbody>
                {Object.entries(current.updates).map(([site, u]) => (
                  <tr key={site}>
                    <td className="mono">{site}</td>
                    <td className="num">{u.num_samples}</td>
                    <td className="num">{fmt(u.before)} → {fmt(u.after)}</td>
                    <td className="num">{u.epsilon === null ? '-' : u.epsilon.toFixed(2)}</td>
                    <td>{dateTime(u.trained_at)}</td>
                    <td>{dateTime(u.received_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <div className="row">
            <button className="btn btn-primary" disabled={busy || Object.keys(current.updates).length < 2} onClick={() => run(current)}>
              <Play size={14} /> Run cycle
            </button>
            <span className="small muted">
              {Object.keys(current.updates).length < 2 ? 'Needs updates from at least two sites.'
                : `Combines ${Object.keys(current.updates).length} updates into the next version and runs the release gate.`}
            </span>
          </div>
          <p className="small muted">
            Scores in the table are each site's own held-out patients, before and after its local training. The combined model is
            scored on this hospital's held-out patients.
          </p>
        </div>
      )}

      {past.length > 0 && (
        <details open={!current}>
          <summary className="small secondary">Completed cycles ({past.length})</summary>
          <table className="table small" style={{ marginTop: '0.5rem' }}>
            <thead><tr><th>Cycle</th><th>From</th><th>Result</th><th className="num">This hospital's PR-AUC</th><th>Release gate</th><th>Sites</th></tr></thead>
            <tbody>
              {past.map((c) => (
                <tr key={c.cycle_id}>
                  <td className="mono">{c.cycle_id}<div className="muted">{dateTime(c.completed_at)}</div></td>
                  <td className="mono">{c.base_version}</td>
                  <td><span className="mono">{c.result?.model_version}</span> <Pill tone={c.result?.model_status === 'released' ? 'green' : 'red'}>{c.result?.model_status}</Pill></td>
                  <td className="num">{fmt(c.result?.hub.before.pr_auc)} → {fmt(c.result?.hub.after.pr_auc)}</td>
                  <td>{c.result?.gate.checks.map((g) => (
                    <div key={g.check} style={{ color: g.passed ? '#34d399' : '#f87171' }}>{g.passed ? '✓' : '✗'} {g.detail}</div>
                  ))}</td>
                  <td className="mono">{Object.keys(c.updates).join(', ')}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <button className="link-btn" onClick={onOpenVersions}>Activate a released version in Model versions <ArrowRight size={13} /></button>
        </details>
      )}
    </div>
  );
};
