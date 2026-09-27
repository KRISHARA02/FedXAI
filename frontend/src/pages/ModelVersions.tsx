import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { ModelVersion, Task } from '../types';
import { ErrorNotice, Loading, StatusPill } from '../components/Common';
import { ALGORITHM_LABELS, dateTime, fmt, headlineMetric, METRIC_LABELS } from '../components/format';

const TASK_TITLES: Record<Task, string> = {
  progression: 'Progression: sMCI vs pMCI at 24 months',
  staging: 'Staging: CN / MCI / AD (pipeline check)',
};

export const ModelVersionsPage: React.FC<{ isAdmin: boolean }> = ({ isAdmin }) => {
  const [versions, setVersions] = useState<ModelVersion[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const load = () => api.modelVersions().then(setVersions).catch((e) => setError(e.message));
  useEffect(() => { load(); }, []);

  const activate = async (v: ModelVersion, rollBack: boolean) => {
    const verb = rollBack ? 'Roll back to' : 'Activate';
    if (!window.confirm(`${verb} ${v.version_id}? Assessments on this node will use it from now on.`)) return;
    setError(null);
    try {
      await api.activate(v.version_id);
      setMessage(`${v.version_id} is now active.`);
      load();
    } catch (err) {
      setError((err as Error).message);
    }
  };

  if (!versions) return <div className="page">{error ? <ErrorNotice error={error} /> : <Loading />}</div>;

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Model versions</h1>
          <p>
            Every training run produces a signed, checksummed version. Only versions that pass the release gate can be activated,
            and this site decides when. Earlier released versions can be restored at any time.
          </p>
        </div>
      </div>
      <ErrorNotice error={error} />
      {message && <div className="notice notice-ok">{message}</div>}

      {(['progression', 'staging'] as Task[]).map((task) => {
        const list = versions.filter((v) => v.task === task);
        const active = list.find((v) => v.active);
        const metric = headlineMetric(task);
        return (
          <div className="card" key={task}>
            <div className="card-title">
              <h2>{TASK_TITLES[task]}</h2>
              <span className="small secondary">Active: {active ? active.version_id : 'none'}</span>
            </div>
            {list.length === 0 ? <p className="muted">No versions yet. Run federated training for this task.</p> : (
              <table className="table">
                <thead>
                  <tr>
                    <th>Version</th><th>Created</th><th>Training</th><th className="num">{METRIC_LABELS[metric]}</th>
                    <th className="num">Max epsilon</th><th>Gate</th><th>SHA-256</th><th>Status</th><th />
                  </tr>
                </thead>
                <tbody>
                  {list.map((v) => {
                    const epsilons = Object.values(v.metrics.sites).map((s) => s.epsilon).filter((e): e is number => typeof e === 'number');
                    const olderThanActive = active && v.version < active.version;
                    return (
                      <tr key={v.version_id}>
                        <td className="mono">{v.version_id}</td>
                        <td className="small">{dateTime(v.created_at)}</td>
                        <td className="small secondary">
                          {ALGORITHM_LABELS[v.training.algorithm]}, {v.training.rounds} rounds, {v.training.site_ids.length} sites
                          {v.training.dp_enabled ? ', DP-SGD' : ', no DP'}
                        </td>
                        <td className="num">{fmt(v.metrics.consortium[metric])}</td>
                        <td className="num">{epsilons.length ? fmt(Math.max(...epsilons), 2) : '-'}</td>
                        <td className="small" title={v.gate.checks.map((c) => `${c.passed ? 'pass' : 'FAIL'}: ${c.check} (${c.detail})`).join('\n')}>
                          {v.gate.passed ? 'passed' : `failed: ${v.gate.checks.filter((c) => !c.passed).map((c) => c.check).join('; ')}`}
                        </td>
                        <td className="mono small">{v.sha256.slice(0, 12)}...</td>
                        <td>
                          {v.active ? <StatusPill status="active" /> : <StatusPill status={v.status} />}
                          {v.active && v.activated_by && <div className="small muted">by {v.activated_by}</div>}
                        </td>
                        <td>
                          {isAdmin && v.status === 'released' && !v.active && (
                            <button className="btn btn-small" onClick={() => activate(v, !!olderThanActive)}>
                              {olderThanActive ? 'Roll back' : 'Activate'}
                            </button>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        );
      })}
    </div>
  );
};
