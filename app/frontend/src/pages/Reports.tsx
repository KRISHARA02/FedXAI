import React, { useEffect, useState } from 'react';
import { api, downloadFile } from '../services/api';
import { AuditEntry, Run, Site, Task } from '../types';
import { BarChart3, Box, FileText, ScrollText } from 'lucide-react';
import { ErrorNotice, Loading, PageHeader, StatusPill, Tabs } from '../components/Common';
import { RunReport } from '../components/RunReport';
import { ACTION_LABELS, ALGORITHM_LABELS, date, dateTime, fmt, headlineMetric, METRIC_LABELS, TASK_TITLES } from '../components/format';
import { LineChart, seriesColor } from '../components/LineChart';

const AuditLog: React.FC = () => {
  const [entries, setEntries] = useState<AuditEntry[] | null>(null);
  const [chain, setChain] = useState<{ intact: boolean; entries: number; first_broken_id: number | null } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { api.audit().then(setEntries).catch((e) => setError(e.message)); }, []);

  return (
    <div className="card stack">
      <div className="card-title" style={{ marginBottom: 0 }}>
        <h2><ScrollText size={18} /> Audit log</h2>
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
  const [tab, setTab] = useState<'month' | 'runs' | 'audit'>('month');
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
    <div className="page admin-page">
      <PageHeader icon={<FileText size={28} />} title="Reports"
                  actions={<Tabs value={tab} onChange={setTab}
                                 options={[['month', 'Last 30 days'], ['runs', 'Training runs'], ...(isAdmin ? [['audit', 'Audit log'] as ['audit', string]] : [])]} />}>
        Training summaries per run, and the node's audit trail.
      </PageHeader>
      <ErrorNotice error={error} />

      {tab === 'audit' && isAdmin ? <AuditLog /> : !runs ? <Loading /> : tab === 'month' ? <MonthlySummary runs={runs} sites={sites} /> : runs.length === 0 ? (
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
                <h2><BarChart3 size={18} /> Training summary: {selected.run_id}</h2>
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

const MONTH_DAYS = 30;

/** Completed runs of the last 30 days: the score each hospital reached with each model version. */
const MonthlySummary: React.FC<{ runs: Run[]; sites: Site[] }> = ({ runs, sites }) => {
  const since = Date.now() - MONTH_DAYS * 24 * 3600 * 1000;
  const recent = runs
    .filter((r) => r.status === 'completed' && r.model_version && new Date(r.started_at).getTime() >= since)
    .sort((a, b) => a.started_at.localeCompare(b.started_at));
  const tasks = (['progression', 'staging'] as Task[]).filter((t) => recent.some((r) => r.config.task === t));

  if (tasks.length === 0) {
    return <div className="card"><p className="muted">No model was trained in the last {MONTH_DAYS} days.</p></div>;
  }

  return (
    <>
      {tasks.map((task) => {
        const list = recent.filter((r) => r.config.task === task);
        const metric = headlineMetric(task);
        const label = METRIC_LABELS[metric];
        const siteIds = sites.map((s) => s.site_id).filter((id) => list.some((r) => r.sites?.[id]));
        const first = list[0].consortium?.[metric] ?? null;
        const last = list[list.length - 1].consortium?.[metric] ?? null;
        const released = list.filter((r) => r.model_status === 'released');
        const series = siteIds.map((id, i) => ({
          name: sites.find((s) => s.site_id === id)!.name.split(' - ')[0],
          color: seriesColor(i),
          points: list.map((r) => (r.sites?.[id]?.[metric] ?? null) as number | null),
        }));
        series.push({ name: 'Consortium (weighted)', color: '#e2e8f0', points: list.map((r) => r.consortium?.[metric] ?? null) });

        return (
          <div className="card stack" key={task}>
            <div className="card-title" style={{ marginBottom: 0 }}>
              <h2><Box size={18} /> {TASK_TITLES[task]}</h2>
              <span className="small secondary">{date(new Date(since).toISOString())} to today</span>
            </div>
            <div className="grid-4">
              <div className="well"><div className="stat-label">Models trained</div><div className="stat-value">{list.length}</div></div>
              <div className="well"><div className="stat-label">Passed release gate</div><div className="stat-value">{released.length}</div></div>
              <div className="well">
                <div className="stat-label">Latest version</div>
                <div className="stat-value mono">{list[list.length - 1].model_version}</div>
              </div>
              <div className="well">
                <div className="stat-label">Consortium {label}</div>
                <div className="stat-value">{fmt(last)}</div>
                {list.length > 1 && first !== null && last !== null && (
                  <div className="small secondary">{last - first >= 0 ? '+' : ''}{((last - first) * 100).toFixed(1)} pts since {list[0].model_version}</div>
                )}
              </div>
            </div>
            {list.length > 1 && <LineChart series={series} yLabel={`Held-out ${label}`} xTitle="model version"
                                           xLabels={list.map((r) => r.model_version!.split('-').pop()!)} />}
            <table className="table">
              <thead>
                <tr>
                  <th>Version</th><th>Trained</th>
                  {siteIds.map((id) => <th key={id} className="num">{sites.find((s) => s.site_id === id)!.name.split(' - ')[0]}</th>)}
                  <th className="num">Consortium</th><th>Release gate</th>
                </tr>
              </thead>
              <tbody>
                {list.map((r) => (
                  <tr key={r.run_id}>
                    <td className="mono">{r.model_version}</td>
                    <td className="small">{dateTime(r.started_at)}<div className="muted">{r.trigger === 'scheduled' ? 'monthly schedule' : `by ${r.started_by}`}</div></td>
                    {siteIds.map((id) => <td key={id} className="num">{fmt(r.sites?.[id]?.[metric] as number | null | undefined)}</td>)}
                    <td className="num"><strong>{fmt(r.consortium?.[metric])}</strong></td>
                    <td><StatusPill status={r.model_status || ''} />{r.auto_activated && <div className="small muted">activated automatically</div>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="small muted">
              Scores are {label} on each hospital's own held-out patients{task === 'progression' ? ' (the headline metric for an imbalanced task; plain accuracy would reward predicting "stable" for everyone)' : ''}.
            </p>
          </div>
        );
      })}
    </>
  );
};
