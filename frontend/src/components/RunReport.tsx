import React from 'react';
import { Run, Site } from '../types';
import { LineChart, seriesColor } from './LineChart';
import { StatusPill } from './Common';
import { ALGORITHM_LABELS, fmt, headlineMetric, METRIC_LABELS, pct } from './format';

export const RoundChart: React.FC<{ run: Run; siteNames: Record<string, string> }> = ({ run, siteNames }) => {
  const metric = headlineMetric(run.config.task);
  const series = run.config.site_ids.map((siteId, i) => ({
    name: siteNames[siteId] || siteId,
    color: seriesColor(i),
    points: run.rounds.map((r) => {
      const value = r.sites.find((s) => s.site_id === siteId)?.[metric];
      return typeof value === 'number' ? value : null;
    }),
  }));
  series.push({ name: 'Consortium (weighted)', color: '#e2e8f0', points: run.rounds.map((r) => r.consortium[metric] ?? null) });
  return <LineChart series={series} yLabel={`Held-out ${METRIC_LABELS[metric]}`} />;
};

/** Everything a run produced: per-site results, fairness, release gate and egress counts. */
export const RunReport: React.FC<{ run: Run; sites: Site[] }> = ({ run, sites }) => {
  const names = Object.fromEntries(sites.map((s) => [s.site_id, s.name]));
  const metric = headlineMetric(run.config.task);
  const cfg = run.config;
  // Runs from before validation-based thresholds only have the test-curve recall.
  const atThreshold = run.consortium?.recall_at_threshold !== undefined;
  const thresholdCell = (m: Record<string, number | null | undefined>) =>
    atThreshold ? `${fmt(m.recall_at_threshold)} / ${fmt(m.specificity_at_threshold)}` : fmt(m.recall_at_spec70);

  return (
    <div className="stack">
      <div className="well small secondary">
        {cfg.task === 'progression' ? 'sMCI vs pMCI at 24 months' : 'CN / MCI / AD staging'} · {ALGORITHM_LABELS[cfg.algorithm]} ·{' '}
        {cfg.rounds} rounds × {cfg.local_epochs} local epoch(s) · batch {cfg.batch_size} · learning rate {cfg.learning_rate} ·{' '}
        {cfg.dp_enabled ? `DP-SGD (noise ${cfg.noise_multiplier}, clip ${cfg.clip_norm}, delta ${cfg.delta})` : 'no differential privacy'} · seed {cfg.seed}
      </div>

      {run.error && <div className="notice notice-error">{run.error}</div>}
      {run.rounds.length > 0 && <RoundChart run={run} siteNames={names} />}

      {run.sites && (
        <table className="table">
          <thead>
            <tr>
              <th>Site</th><th className="num">{atThreshold ? 'Train / val. / test' : 'Train / test'}</th>
              <th className="num">{METRIC_LABELS[metric]}</th>
              {cfg.task === 'progression' && <th className="num">{atThreshold ? 'Recall / spec. at threshold' : 'Recall @ spec. 0.70'}</th>}
              <th className="num">Trained alone</th><th className="num">Gain</th><th className="num">Epsilon</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(run.sites).map(([siteId, m]) => {
              const federated = m[metric];
              const alone = m[`local_only_${metric}`];
              const gain = federated !== null && alone !== null && alone !== undefined ? (federated as number) - (alone as number) : null;
              return (
                <tr key={siteId}>
                  <td>{names[siteId] || siteId}</td>
                  <td className="num">{m.num_train}{m.num_val !== undefined && <> / {m.num_val}</>} / {m.num_test}</td>
                  <td className="num">{fmt(federated)}</td>
                  {cfg.task === 'progression' && <td className="num">{thresholdCell(m)}</td>}
                  <td className="num">{fmt(alone)}</td>
                  <td className="num" style={{ color: gain === null ? undefined : gain >= 0 ? '#34d399' : '#f87171' }}>
                    {gain === null ? '-' : `${gain >= 0 ? '+' : ''}${(gain * 100).toFixed(1)} pts`}
                  </td>
                  <td className="num">{m.epsilon === null ? 'no DP' : fmt(m.epsilon, 2)}</td>
                </tr>
              );
            })}
            {run.consortium && (
              <tr>
                <td><strong>Consortium (sample-weighted)</strong></td><td />
                <td className="num"><strong>{fmt(run.consortium[metric])}</strong></td>
                {cfg.task === 'progression' && <td className="num">{thresholdCell(run.consortium)}</td>}
                <td colSpan={3} />
              </tr>
            )}
          </tbody>
        </table>
      )}

      {run.calibration && (
        <p className="small secondary">
          Probabilities are calibrated on each site's validation patients
          ({run.calibration.method === 'platt' ? 'Platt scaling' : 'temperature scaling'}), never on its test patients.
          {cfg.task === 'progression' && run.decision_threshold !== undefined && (
            <> The threshold {pct(run.decision_threshold, 1)} is the lowest estimate that keeps specificity at 0.70 or more on
            the validation patients; the test columns show what it achieves on new patients.
            Brier score {fmt(run.consortium?.brier)}, calibration error {fmt(run.consortium?.ece)}.</>
          )}
        </p>
      )}

      {run.fairness && (
        <div>
          <h3 className="secondary" style={{ marginBottom: '0.3rem' }}>Recall on converters by group (threshold {pct(run.decision_threshold, 1)})</h3>
          <table className="table">
            <tbody>
              {Object.entries(run.fairness.recall_by_group).map(([group, recall]) => (
                <tr key={group}>
                  <td>{group}</td>
                  <td className="num">{pct(recall)}</td>
                  <td className="num muted">{run.fairness!.positives_by_group[group]} converters</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="small secondary" style={{ marginTop: '0.3rem' }}>
            Recall gap across education bands:{' '}
            {run.fairness.education_recall_gap === null ? 'not enough converters to measure' : (
              <strong>{(run.fairness.education_recall_gap * 100).toFixed(1)} pts</strong>
            )}{' '}
            (PRD target 10 pts or less). Test groups are small, so this figure is noisy.
          </p>
        </div>
      )}

      {run.gate && (
        <div>
          <h3 className="secondary" style={{ marginBottom: '0.3rem' }}>
            Release gate: {run.gate.passed ? <StatusPill status="released" label="passed" /> : <StatusPill status="rejected" label="failed" />}
            {run.model_version && <span className="muted"> · stored as {run.model_version} ({run.model_status})</span>}
          </h3>
          <table className="table">
            <tbody>
              {run.gate.checks.map((c) => (
                <tr key={c.check}>
                  <td>{c.passed ? 'pass' : 'FAIL'}</td><td>{c.check}</td><td className="secondary">{c.detail}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {run.egress && (
        <p className="small secondary">
          Egress guard: {Object.entries(run.egress).map(([s, e]) => `${names[s] || s} sent ${e.payloads_sent} checked payloads, ${e.blocked} blocked`).join(' · ')}.
        </p>
      )}
    </div>
  );
};
