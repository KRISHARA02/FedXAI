import React, { useEffect, useState } from 'react';
import { api, downloadFile } from '../services/api';
import { AuditEntry, Run, Site } from '../types';
import { ErrorNotice, Loading, StatusPill } from '../components/Common';
import { RunReport } from '../components/RunReport';
import { ACTION_LABELS, ALGORITHM_LABELS, dateTime, fmt, headlineMetric } from '../components/format';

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
      {!entries ? <Loading /> : (
        <table className="table">
          <thead><tr><th className="num">#</th><th>Time</th><th>User</th><th>Event</th><th>Target</th><th>Detail</th></tr></thead>
          <tbody>
            {entries.map((e) => (
              <tr key={e.id}>
                <td className="num muted">{e.id}</td>
                <td className="small" style={{ whiteSpace: 'nowrap' }}>{dateTime(e.ts)}</td>
                <td>{e.actor}</td>
                <td>{ACTION_LABELS[e.action] || e.action}</td>
                <td className="mono small">{e.target || ''}</td>
                <td className="small muted">{Object.keys(e.detail).length ? JSON.stringify(e.detail) : ''}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
};

export const ReportsPage: React.FC<{ isAdmin: boolean }> = ({ isAdmin }) => {
  const [tab, setTab] = useState<'runs' | 'audit'>('runs');
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [sites, setSites] = useState<Site[]>([]);
  const [selected, setSelected] = useState<Run | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([api.runs(), api.sites()]).then(([r, s]) => {
      setRuns(r);
      setSites(s);
      setSelected(r.find((x) => x.status !== 'running') ?? null);
    }).catch((e) => setError(e.message));
  }, []);

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Reports</h1>
          <p>Training summaries per run, and the node's audit trail.</p>
        </div>
        <div className="row">
          <button className={`btn ${tab === 'runs' ? 'selected' : ''}`} onClick={() => setTab('runs')}>Training runs</button>
          {isAdmin && <button className={`btn ${tab === 'audit' ? 'selected' : ''}`} onClick={() => setTab('audit')}>Audit log</button>}
        </div>
      </div>
      <ErrorNotice error={error} />

      {tab === 'audit' && isAdmin ? <AuditLog /> : !runs ? <Loading /> : runs.length === 0 ? (
        <div className="card"><p className="muted">No training runs yet.</p></div>
      ) : (
        <>
          <div className="card">
            <table className="table">
              <thead>
                <tr><th>Run</th><th>Task</th><th>Aggregation</th><th className="num">Rounds</th><th className="num">Result</th><th>Model</th><th>Status</th></tr>
              </thead>
              <tbody>
                {runs.map((r) => (
                  <tr key={r.run_id} className="clickable" onClick={() => setSelected(r)}
                      style={selected?.run_id === r.run_id ? { background: 'var(--bg-raised)' } : undefined}>
                    <td className="mono">{r.run_id}<div className="small muted">{dateTime(r.started_at)} · {r.started_by}</div></td>
                    <td>{r.config.task}</td>
                    <td>{ALGORITHM_LABELS[r.config.algorithm]}{r.config.dp_enabled ? ' + DP-SGD' : ''}</td>
                    <td className="num">{r.current_round} / {r.config.rounds}</td>
                    <td className="num">{fmt(r.consortium?.[headlineMetric(r.config.task)])}</td>
                    <td className="mono small">{r.model_version || '-'}</td>
                    <td><StatusPill status={r.status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {selected && (
            <div className="card stack">
              <div className="card-title" style={{ marginBottom: 0 }}>
                <h2>Training summary: {selected.run_id}</h2>
                <button className="btn btn-small" onClick={() => downloadFile(`${selected.run_id}.json`, JSON.stringify(selected, null, 2), 'application/json')}>
                  Download JSON
                </button>
              </div>
              <RunReport run={selected} sites={sites} />
            </div>
          )}
        </>
      )}
    </div>
  );
};
