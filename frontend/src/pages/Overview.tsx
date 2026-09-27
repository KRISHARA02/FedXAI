import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { Overview, User } from '../types';
import { ErrorNotice, Loading, StatusPill, SyntheticDataNotice } from '../components/Common';
import { ACTION_LABELS, ALGORITHM_LABELS, dateTime, fmt, METRIC_LABELS, pct } from '../components/format';
import type { Page } from '../App';

export const OverviewPage: React.FC<{ user: User; onNavigate: (page: Page) => void }> = ({ user, onNavigate }) => {
  const [data, setData] = useState<Overview | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.overview().then(setData).catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="page"><ErrorNotice error={error} /></div>;
  if (!data) return <div className="page"><Loading /></div>;

  const progression = data.active_models.progression;
  const run = data.latest_run;
  const agreement = data.feedback.agreement_rate;
  const rated = Object.entries(data.feedback.counts).filter(([k]) => k !== 'none').reduce((n, [, v]) => n + v, 0);

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>{data.node.name}</h1>
          <p>Signed in as {user.full_name}. This node runs assessments locally and takes part in federated training.</p>
        </div>
      </div>
      <SyntheticDataNotice />

      {!progression && (
        <div className="notice notice-info">
          No progression model is active on this node yet, so assessments cannot be run.{' '}
          {user.role === 'ADMIN'
            ? <>Start a <a href="#" onClick={(e) => { e.preventDefault(); onNavigate('training'); }}>federated training run</a>, then activate the released version.</>
            : 'A site administrator needs to train and activate a model first.'}
        </div>
      )}
      {data.pending_versions.length > 0 && user.role === 'ADMIN' && (
        <div className="notice notice-info">
          Released but not active: {data.pending_versions.join(', ')}.{' '}
          <a href="#" onClick={(e) => { e.preventDefault(); onNavigate('models'); }}>Review model versions</a>
        </div>
      )}

      <div className="grid-4">
        <div className="card">
          <div className="stat-label">Active progression model</div>
          <div className="stat-value">{progression ? progression.version_id : 'none'}</div>
          <p className="small secondary">
            {progression
              ? `Consortium PR-AUC ${fmt(progression.metrics.consortium.pr_auc)} · activated ${dateTime(progression.activated_at)}`
              : 'sMCI vs pMCI at 24 months'}
          </p>
        </div>
        <div className="card">
          <div className="stat-label">Latest training run</div>
          <div className="stat-value">{run ? <StatusPill status={run.status} /> : 'none'}</div>
          <p className="small secondary">
            {run
              ? `Round ${run.current_round} of ${run.rounds_total} · ${ALGORITHM_LABELS[run.algorithm]} · ${run.sites.length} sites`
              : 'No federated training yet'}
          </p>
        </div>
        <div className="card">
          <div className="stat-label">Participating sites</div>
          <div className="stat-value">{data.sites}</div>
          <p className="small secondary">This node plus {data.sites - 1} simulated hospitals</p>
        </div>
        <div className="card">
          <div className="stat-label">Clinician agreement</div>
          <div className="stat-value">{agreement === null ? '-' : pct(agreement)}</div>
          <p className="small secondary">
            {rated ? `${rated} of ${data.assessments} assessments reviewed` : `${data.assessments} assessments, none reviewed yet`}
          </p>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <h2>Latest federated training</h2>
            <button className="btn btn-small" onClick={() => onNavigate('reports')}>Reports</button>
          </div>
          {run ? (
            <div className="stack">
              <div className="progress"><div style={{ width: `${(run.current_round / run.rounds_total) * 100}%` }} /></div>
              <table className="table">
                <tbody>
                  <tr><td className="secondary">Run</td><td className="mono">{run.run_id}</td></tr>
                  <tr><td className="secondary">Task</td><td>{run.task === 'progression' ? 'sMCI vs pMCI (24 months)' : 'CN / MCI / AD staging'}</td></tr>
                  <tr><td className="secondary">Started</td><td>{dateTime(run.started_at)}</td></tr>
                  {run.consortium && Object.entries(run.consortium).filter(([, v]) => v !== null).map(([k, v]) => (
                    <tr key={k}><td className="secondary">{METRIC_LABELS[k] || k}</td><td className="mono">{fmt(v)}</td></tr>
                  ))}
                  {run.model_version && (
                    <tr><td className="secondary">Result</td><td>{run.model_version} <StatusPill status={run.model_status || ''} /></td></tr>
                  )}
                </tbody>
              </table>
            </div>
          ) : <p className="muted">No run yet.</p>}
        </div>

        <div className="card">
          <div className="card-title"><h2>Recent activity</h2></div>
          {data.recent_activity.length === 0 ? <p className="muted">Nothing recorded yet.</p> : (
            <table className="table">
              <tbody>
                {data.recent_activity.map((e) => (
                  <tr key={e.id}>
                    <td className="small secondary" style={{ whiteSpace: 'nowrap' }}>{dateTime(e.ts)}</td>
                    <td>{ACTION_LABELS[e.action] || e.action}</td>
                    <td className="small muted">{e.actor}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
};
