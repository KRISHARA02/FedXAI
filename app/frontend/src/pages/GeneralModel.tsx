import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { Run, Site } from '../types';
import { Activity, BarChart3, CheckCircle2, Cpu, Download, History } from 'lucide-react';
import { ErrorNotice, Loading, MiniStat, PageHeader, StatusPill, SyntheticDataNotice } from '../components/Common';
import { RunReport } from '../components/RunReport';
import { ALGORITHM_LABELS, dateTime, downloadCsv, fmt, headlineMetric, METRIC_LABELS } from '../components/format';
import type { Page } from '../App';

const REFRESH_RUNNING_MS = 1500;
const REFRESH_IDLE_MS = 15000; // picks up a monthly cycle that starts while the page is open

/** One row per round of every cycle: when, which hospitals, how the general model scored, what it produced. */
const downloadActivity = (runs: Run[]) => {
  const header = ['started_at', 'finished_at', 'run_id', 'task', 'algorithm', 'started_by', 'hospitals', 'round', 'rounds_total',
    'status', 'pr_auc', 'recall_at_spec70', 'balanced_accuracy', 'macro_f1', 'model_version', 'model_status', 'activated', 'release_gate'];
  const rows = runs.flatMap((r) => r.rounds.map((round) => [
    r.started_at, r.finished_at, r.run_id, r.config.task, r.config.algorithm,
    r.trigger === 'scheduled' ? 'monthly cycle' : r.started_by, r.config.site_ids.join(' '), round.round, r.config.rounds,
    r.status, round.consortium.pr_auc, round.consortium.recall_at_spec70, round.consortium.balanced_accuracy, round.consortium.macro_f1,
    r.model_version, r.model_status, r.auto_activated ? 'yes' : 'no', r.gate ? (r.gate.passed ? 'passed' : 'failed') : '',
  ]));
  downloadCsv('general-model-training-activity.csv', [header, ...rows]);
};

/** Admin only: every training cycle of the general model, refreshed live, with the full report of the chosen one. */
export const GeneralModelPage: React.FC<{ onNavigate: (page: Page) => void }> = ({ onNavigate }) => {
  const [sites, setSites] = useState<Site[] | null>(null);
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.sites().then(setSites).catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    let timer: number | undefined;
    let cancelled = false;
    const refresh = () => {
      api.runs().then((all) => {
        if (cancelled) return;
        setRuns(all);
        const running = all.some((r) => r.status === 'running');
        timer = window.setTimeout(refresh, running ? REFRESH_RUNNING_MS : REFRESH_IDLE_MS);
      }).catch((e) => !cancelled && setError(e.message));
    };
    refresh();
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, []);

  if (!sites || !runs) return <div className="page">{error ? <ErrorNotice error={error} /> : <Loading />}</div>;

  const siteNames = Object.fromEntries(sites.map((s) => [s.site_id, s.name.split(' - ')[0]]));
  const run = runs.find((r) => r.run_id === selected) || runs[0] || null;

  return (
    <div className="page admin-page">
      <PageHeader icon={<Cpu size={28} />} title="General model training"
                  actions={<button className="btn" type="button" disabled={runs.length === 0} onClick={() => downloadActivity(runs)}>
                    <Download size={14} /> Download activity (CSV)</button>}>
        Every time the general model is trained from the hospitals' weights and biases, the cycle is logged here and
        updates live while it runs.
      </PageHeader>
      <SyntheticDataNotice />
      <ErrorNotice error={error} />

      <div className="grid-4">
        <MiniStat tone="blue" icon={<History size={20} />} label="Training cycles" value={runs.length}
                  sub={`${runs.filter((r) => r.trigger === 'scheduled').length} from the monthly schedule`} />
        <MiniStat tone="violet" icon={<Activity size={20} />} label="Running now" value={runs.filter((r) => r.status === 'running').length}
                  sub="this page refreshes live" />
        <MiniStat tone="green" icon={<CheckCircle2 size={20} />} label="Released models" value={runs.filter((r) => r.model_status === 'released').length}
                  sub={`${runs.filter((r) => r.model_status === 'rejected').length} rejected by the release gate`} />
        <MiniStat tone="amber" icon={<BarChart3 size={20} />} label="Latest consortium score"
                  value={runs[0]?.consortium ? fmt(runs[0].consortium[headlineMetric(runs[0].config.task)]) : '-'}
                  sub={runs[0] ? `${METRIC_LABELS[headlineMetric(runs[0].config.task)]} · ${runs[0].run_id}` : undefined} />
      </div>

      <div className="card stack">
        <div className="card-title" style={{ marginBottom: 0 }}>
          <h2><History size={18} /> Training activity</h2>
        </div>
        {runs.length === 0 ? <p className="muted" style={{ margin: 0 }}>No training cycle yet. The first one runs on the 30th.</p> : (
          <table className="table">
            <thead>
              <tr>
                <th>Started</th><th>Cycle</th><th>Started by</th><th>Hospitals</th><th className="num">Rounds</th>
                <th className="num">Result</th><th>Model</th><th>Status</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => {
                const metric = headlineMetric(r.config.task);
                const score = r.consortium?.[metric];
                return (
                  <tr key={r.run_id} className={`clickable ${r.run_id === run?.run_id ? 'selected' : ''}`}
                      onClick={() => setSelected(r.run_id)} tabIndex={0}
                      onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setSelected(r.run_id); } }}
                      aria-selected={r.run_id === run?.run_id}>
                    <td className="small">{dateTime(r.started_at)}</td>
                    <td className="mono small">{r.run_id}<div className="muted">{r.config.task}</div></td>
                    <td>{r.trigger === 'scheduled' ? 'monthly cycle' : r.started_by}</td>
                    <td className="small">{r.config.site_ids.map((id) => siteNames[id] || id).join(', ')}</td>
                    <td className="num">{r.current_round}/{r.config.rounds}</td>
                    <td className="num">{score != null ? `${METRIC_LABELS[metric]} ${fmt(score)}` : '-'}</td>
                    <td className="small">
                      {r.model_version ? <>{r.model_version}<div className="muted">{r.model_status}{r.auto_activated ? ', activated' : ''}</div></> : '-'}
                    </td>
                    <td><StatusPill status={r.status} /></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>

      {run && (
        <div className="card stack">
          <div className="card-title" style={{ marginBottom: 0 }}>
            <h2>
              <Cpu size={18} /> {run.run_id === runs[0]?.run_id ? 'Latest cycle' : 'Cycle'}: {run.run_id} <StatusPill status={run.status} />
            </h2>
            <span className="small secondary">
              {ALGORITHM_LABELS[run.config.algorithm]} · started {dateTime(run.started_at)} by {run.trigger === 'scheduled' ? 'the monthly schedule' : run.started_by}
            </span>
          </div>
          <div>
            <div className="small secondary" style={{ marginBottom: '0.3rem' }}>Round {run.current_round} of {run.config.rounds}</div>
            <div className="progress"><div style={{ width: `${(run.current_round / run.config.rounds) * 100}%` }} /></div>
          </div>
          {run.error && <div className="notice notice-error">{run.error}</div>}
          <RunReport run={run} sites={sites} />
          {run.model_status === 'released' && !run.auto_activated && (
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
