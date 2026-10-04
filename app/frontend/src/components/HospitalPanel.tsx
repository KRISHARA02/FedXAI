import React from 'react';
import { Run, Site } from '../types';
import { LineChart } from './LineChart';
import { date, downloadCsv, fmt, headlineMetric, METRIC_LABELS } from './format';

type SiteResult = Record<string, number | null>;

/** Completed runs this hospital took part in, newest first. */
export const hospitalRuns = (runs: Run[], siteId: string) =>
  runs.filter((r) => r.status === 'completed' && r.config.site_ids.includes(siteId));

/** The hospital's results from its most recent completed run. */
export const latestResult = (runs: Run[], siteId: string): { run: Run; result: SiteResult } | null => {
  const run = hospitalRuns(runs, siteId)[0];
  const result = run?.sites?.[siteId];
  return run && result ? { run, result } : null;
};

/** One row per training round the hospital took part in: when, how much it trained, how well it scored. */
const downloadActivity = (site: Site, runs: Run[]) => {
  const header = ['date', 'run_id', 'task', 'trigger', 'round', 'status', 'training_patients', 'train_loss', 'pr_auc', 'roc_auc', 'balanced_accuracy'];
  const rows = runs
    .filter((r) => r.config.site_ids.includes(site.site_id))
    .flatMap((r) => r.rounds.map((round) => {
      const s = round.sites.find((x) => x.site_id === site.site_id);
      return [r.started_at.slice(0, 10), r.run_id, r.config.task, r.trigger || 'manual', round.round, r.status,
        s?.num_samples, s?.train_loss, s?.pr_auc, s?.roc_auc, s?.balanced_accuracy];
    }));
  downloadCsv(`${site.site_id}-training-activity.csv`, [header, ...rows]);
};

const Stat: React.FC<{ label: string; value: string; hint?: string }> = ({ label, value, hint }) => (
  <div className="well">
    <div className="stat-label">{label}</div>
    <div className="stat-value">{value}</div>
    {hint && <div className="small muted">{hint}</div>}
  </div>
);

/** Details for one hospital: how well its model does, how it trained, and its activity log. */
export const HospitalPanel: React.FC<{ site: Site; runs: Run[]; onClose: () => void }> = ({ site, runs, onClose }) => {
  const latest = latestResult(runs, site.site_id);
  const history = runs.filter((r) => r.config.site_ids.includes(site.site_id));
  const metric = headlineMetric(latest?.run.config.task || 'progression');
  const rounds = latest?.run.rounds.map((r) => r.sites.find((s) => s.site_id === site.site_id)) ?? [];
  const series = [
    { name: METRIC_LABELS[metric], color: '#60a5fa', points: rounds.map((s) => (s?.[metric] as number | undefined) ?? null) },
    { name: 'ROC-AUC', color: '#34d399', points: rounds.map((s) => (s?.roc_auc as number | undefined) ?? null) },
    { name: 'Training loss', color: '#fbbf24', points: rounds.map((s) => s?.train_loss ?? null) },
  ];
  const r = latest?.result;

  return (
    <div className="card stack">
      <div className="card-title" style={{ marginBottom: 0 }}>
        <h2>{site.name}{site.is_this_node ? ' (this node)' : ''}</h2>
        <div className="row">
          <button className="btn btn-small" type="button" disabled={history.length === 0} onClick={() => downloadActivity(site, runs)}>
            Download activity (CSV)
          </button>
          <button className="btn btn-small" type="button" onClick={onClose} aria-label="Close hospital details">Close</button>
        </div>
      </div>
      <p className="small secondary" style={{ margin: 0 }}>
        {site.location} · {site.records} patients · {site.dataset}
        {latest && <> · last trained {date(latest.run.finished_at || latest.run.started_at)} ({latest.run.config.task})</>}
      </p>

      {r ? (
        <>
          <div className="hosp-stats">
            <Stat label={METRIC_LABELS[metric]} value={fmt(r[metric])} hint="general model, on this hospital's held-out patients" />
            <Stat label="ROC-AUC" value={fmt(r.roc_auc)} />
            <Stat label="Own data only" value={fmt(r[`local_only_${metric}`])} hint={`${METRIC_LABELS[metric]} if trained alone`} />
            <Stat label="Patients used" value={`${r.num_train ?? '-'} / ${r.num_val ?? '-'} / ${r.num_test ?? '-'}`} hint="train / check / test" />
          </div>
          <div>
            <h3 className="secondary" style={{ margin: '0 0 0.3rem' }}>Last cycle, round by round</h3>
            <LineChart series={series} yLabel="score / loss" />
          </div>
        </>
      ) : (
        <p className="muted">This hospital has not finished a training cycle yet.</p>
      )}

      <div>
        <h3 className="secondary" style={{ margin: '0 0 0.3rem' }}>Training activity</h3>
        {history.length === 0 ? <p className="muted small">No activity yet.</p> : (
          <table className="table">
            <thead>
              <tr><th>Date</th><th>Cycle</th><th>Started by</th><th className="num">Rounds</th><th className="num">Patients trained on</th><th className="num">Result</th><th>Status</th></tr>
            </thead>
            <tbody>
              {history.map((run) => {
                const res = run.sites?.[site.site_id];
                const m = headlineMetric(run.config.task);
                return (
                  <tr key={run.run_id}>
                    <td>{date(run.started_at)}</td>
                    <td className="mono small">{run.run_id}<div className="muted">{run.config.task}</div></td>
                    <td>{run.trigger === 'scheduled' ? 'monthly cycle' : run.started_by}</td>
                    <td className="num">{run.current_round}/{run.config.rounds}</td>
                    <td className="num">{res?.num_train ?? '-'}</td>
                    <td className="num">{res ? `${METRIC_LABELS[m]} ${fmt(res[m])}` : '-'}</td>
                    <td>{run.status}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};
