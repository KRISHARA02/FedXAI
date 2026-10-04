import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { ModelVersion, Task } from '../types';
import { Box, Boxes, CheckCircle2, FileSignature, XCircle } from 'lucide-react';
import { ErrorNotice, Loading, MiniStat, PageHeader, Pill, StatusPill } from '../components/Common';
import { ALGORITHM_LABELS, dateTime, fmt, headlineMetric, METRIC_LABELS, TASK_TITLES } from '../components/format';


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
  const activeProgression = versions.find((v) => v.task === 'progression' && v.active);

  return (
    <div className="page admin-page">
      <PageHeader icon={<Boxes size={28} />} title="Model versions">
        Every training run produces a signed, checksummed version. Only versions that pass the release gate can be activated,
        and this site decides when. Earlier released versions can be restored at any time.
      </PageHeader>
      <ErrorNotice error={error} />
      {message && <div className="notice notice-ok">{message}</div>}

      <div className="grid-4">
        <MiniStat tone="blue" icon={<Box size={20} />} label="Active progression model" value={activeProgression?.version_id ?? 'none'}
                  sub={activeProgression ? `activated ${dateTime(activeProgression.activated_at)}` : 'assessments unavailable'} />
        <MiniStat tone="green" icon={<CheckCircle2 size={20} />} label="Released" value={versions.filter((v) => v.status === 'released').length}
                  sub="passed the release gate" />
        <MiniStat tone="amber" icon={<XCircle size={20} />} label="Rejected" value={versions.filter((v) => v.status === 'rejected').length}
                  sub="stored, cannot be activated" />
        <MiniStat tone="violet" icon={<FileSignature size={20} />} label="Signed versions" value={versions.length}
                  sub="SHA-256 checksum + HMAC signature" />
      </div>

      {(['progression', 'staging'] as Task[]).map((task) => {
        const list = versions.filter((v) => v.task === task);
        const active = list.find((v) => v.active);
        const metric = headlineMetric(task);
        return (
          <div className="card" key={task}>
            <div className="card-title">
              <h2><Box size={18} /> {TASK_TITLES[task]}</h2>
              <span className="small secondary">Active: {active ? <Pill tone="blue">{active.version_id}</Pill> : 'none'}</span>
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
                          <Pill tone={v.gate.passed ? 'green' : 'red'}>{v.gate.passed ? 'Passed' : 'Failed'}</Pill>
                          {!v.gate.passed && <div className="muted">{v.gate.checks.filter((c) => !c.passed).map((c) => c.check).join('; ')}</div>}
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
