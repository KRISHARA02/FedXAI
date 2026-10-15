import React, { useState } from 'react';
import { ArrowDown, ArrowUp, ClipboardList, Info } from 'lucide-react';
import { Contribution, TaskResult } from '../types';
import { ShapChart } from './ShapChart';
import { riskTone } from './Clinical';
import { dateTime, pct } from './format';

const MIN_EFFECT = 0.01;
const TONE_COLOR: Record<string, string> = { red: '#f87171', amber: '#fbbf24', green: '#34d399', grey: '#64748b' };

const listOf = (items: Contribution[]) => items.map((c) => `${c.label} (${c.display_value})`).join(' and ');

/** Short summary from the stored result, so older assessments read the same way as new ones. */
export const clinicianSummary = (r: TaskResult) => {
  const parts: string[] = [];
  if (r.risk !== null && r.decision_threshold !== null) {
    parts.push(`Estimated probability of progression within 24 months: ${pct(r.risk)}, ${r.risk >= r.decision_threshold ? 'above' : 'below'} the model's decision threshold of ${pct(r.decision_threshold)}.`);
  }
  const measured = r.contributions.filter((c) => c.value !== null && Math.abs(c.contribution) >= MIN_EFFECT);
  const higher = measured.filter((c) => c.contribution > 0).slice(0, 2);
  const lower = measured.filter((c) => c.contribution < 0).slice(0, 2);
  if (higher.length) parts.push(`Measured inputs that pushed the estimate higher: ${listOf(higher)}.`);
  if (lower.length) parts.push(`Pushed it lower: ${listOf(lower)}.`);
  if (!higher.length && !lower.length) parts.push('No measured input moved the estimate by more than one point.');
  const missing = r.contributions.filter((c) => c.value === null);
  if (missing.length) parts.push(`${missing.length} of ${r.contributions.length} inputs were not measured, which limits the estimate.`);
  return parts.join(' ');
};

const RiskGauge: React.FC<{ result: TaskResult }> = ({ result }) => {
  const r = 52;
  const circumference = 2 * Math.PI * r;
  const color = TONE_COLOR[riskTone(result.risk, result.category, result.decision_threshold)];
  // Tick on the ring where the decision threshold sits (0% at the top, clockwise).
  const angle = ((result.decision_threshold ?? 0) * 360 - 90) * (Math.PI / 180);
  const tick = (radius: number) => [65 + radius * Math.cos(angle), 65 + radius * Math.sin(angle)];
  const [x1, y1] = tick(r - 10);
  const [x2, y2] = tick(r + 10);
  return (
    <svg viewBox="0 0 130 130" className="gauge" role="img"
         aria-label={`Estimated risk ${pct(result.risk)}, decision threshold ${pct(result.decision_threshold)}`}>
      <circle cx="65" cy="65" r={r} fill="none" stroke="var(--bg-raised)" strokeWidth="11" />
      <circle cx="65" cy="65" r={r} fill="none" stroke={color} strokeWidth="11" strokeLinecap="round"
              strokeDasharray={`${(result.risk ?? 0) * circumference} ${circumference}`} transform="rotate(-90 65 65)" />
      {result.decision_threshold !== null && <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--text)" strokeWidth="2.5" />}
      <text x="65" y="62" textAnchor="middle" className="gauge-sub">24-month risk</text>
      <text x="65" y="78" textAnchor="middle" className="gauge-sub">| = threshold</text>
    </svg>
  );
};

/**
 * The progression result in clinician order: risk, threshold, main contributors, data completeness,
 * plain-language summary, then the technical SHAP detail. `full` shows every factor and opens the detail.
 */
export const ProgressionExplanation: React.FC<{
  result: TaskResult; assessedAt: string | null; preview?: boolean; full?: boolean;
  onViewData: () => void; onViewDetail?: () => void;
}> = ({ result, assessedAt, preview, full = false, onViewData, onViewDetail }) => {
  const [showAll, setShowAll] = useState(full);
  const above = result.risk !== null && result.decision_threshold !== null && result.risk >= result.decision_threshold;
  const tone = riskTone(result.risk, result.category, result.decision_threshold);
  const total = result.contributions.length;
  const missing = result.contributions.filter((c) => c.value === null);
  const ranked = showAll ? result.contributions : result.contributions.slice(0, 6);
  const higher = ranked.filter((c) => c.contribution > 0);
  const lower = ranked.filter((c) => c.contribution < 0);
  const scale = Math.max(...result.contributions.map((c) => Math.abs(c.contribution)), 0.01);

  return (
    <div className="stack explanation">
      {/* 1-2. Risk and threshold */}
      <div className="risk-hero">
        <RiskGauge result={result} />
        <div className="stack" style={{ gap: '0.45rem' }}>
          <span className="small secondary">Estimated probability of progression within 24 months</span>
          <span className="risk-big" style={{ color: TONE_COLOR[tone] }}>{pct(result.risk)}</span>
          {result.risk_12m != null && <span className="small secondary">Within 12 months: <strong>{pct(result.risk_12m)}</strong></span>}
          <span>Decision threshold: <strong>{pct(result.decision_threshold)}</strong></span>
          <span className={`risk-label risk-${tone}`}>{above ? 'Above model decision threshold' : 'Below model decision threshold'}</span>
          <span className="small muted">
            Model: <span className="mono">{result.model_version}</span> · {preview ? 'Preview, not saved' : <>Assessed: {dateTime(assessedAt)}</>}
          </span>
        </div>
      </div>

      {/* 3. Main contributors */}
      <div className="stack" style={{ gap: '0.5rem' }}>
        <div className="row" style={{ justifyContent: 'space-between' }}>
          <h3>What influenced the model estimate?</h3>
          <button className="link-btn" onClick={onViewData}><ClipboardList size={13} /> View patient data</button>
        </div>
        <p className="small secondary">
          The following features contributed most to the model estimate. The bars show how each input contributed to the
          model's estimate, in percentage points of the probability.
        </p>
        <div className="contrib-group">
          <div className="contrib-head" style={{ color: 'var(--raises)' }}><ArrowUp size={13} /> Pushing the estimate higher</div>
          {higher.length ? <ShapChart contributions={higher} limit={higher.length} scale={scale} points note={false} />
            : <p className="small muted">None among the factors shown.</p>}
        </div>
        <div className="contrib-group">
          <div className="contrib-head" style={{ color: 'var(--lowers)' }}><ArrowDown size={13} /> Pushing the estimate lower</div>
          {lower.length ? <ShapChart contributions={lower} limit={lower.length} scale={scale} points note={false} />
            : <p className="small muted">None among the factors shown.</p>}
        </div>
        {total > 6 && (
          <button className="link-btn" onClick={() => setShowAll(!showAll)}>{showAll ? 'Show the top 6 factors' : `View all ${total} factors`}</button>
        )}
      </div>

      {/* 4. Data completeness */}
      <div className="well stack" style={{ gap: '0.3rem' }}>
        <div className="row" style={{ justifyContent: 'space-between' }}>
          <strong className="small">Data completeness</strong>
          <span className={`pill pill-${missing.length === 0 ? 'green' : 'amber'}`}>{total - missing.length} / {total} variables available</span>
        </div>
        {missing.length > 0 && (
          <>
            <span className="small secondary">{missing.length} variable{missing.length === 1 ? '' : 's'} unavailable: {missing.map((c) => c.label).join(', ')}.</span>
            <span className="small muted">
              The contribution shown for a missing input reflects how the model handles missing inputs. It does not mean the missing
              measurement is clinically beneficial or harmful.
            </span>
          </>
        )}
      </div>

      {/* 5. Plain-language summary */}
      <div className="well">
        <div className="small muted" style={{ marginBottom: '0.2rem' }}>Plain-language summary</div>
        {clinicianSummary(result)}
      </div>
      <p className="small muted row" style={{ gap: '0.4rem', flexWrap: 'nowrap', alignItems: 'flex-start' }}>
        <Info size={13} style={{ flex: 'none', marginTop: 3 }} />
        These contributions describe model behaviour and do not establish that a factor caused or prevented disease progression.
        The estimate supports clinical judgement and does not establish a diagnosis.
      </p>

      {/* 6. Technical detail */}
      {onViewDetail && !full ? (
        <button className="link-btn" onClick={onViewDetail}>Detailed explanation &rarr;</button>
      ) : (
        <TechnicalDetail result={result} open={full} />
      )}
    </div>
  );
};

/** Raw SHAP values and model internals, kept for audit and research; collapsed by default. */
export const TechnicalDetail: React.FC<{ result: TaskResult; open?: boolean }> = ({ result, open }) => (
  <details className="well" open={open}>
    <summary><strong className="small">Detailed explanation (technical)</strong></summary>
    <div className="stack" style={{ marginTop: '0.6rem' }}>
      <p className="small secondary">
        Contributions are Shapley values (SHAP) on the model's calibrated probability. They add up to this patient's estimate
        minus the estimate for the consortium reference input ({pct(result.baseline, 1)}).
      </p>
      <table className="table small">
        <thead><tr><th>Input</th><th>Value</th><th>Unit</th><th className="num">SHAP contribution</th></tr></thead>
        <tbody>
          {result.contributions.map((c) => (
            <tr key={c.feature}>
              <td>{c.label}</td>
              <td>{c.value === null ? <span className="not-measured">not measured</span> : c.display_value}</td>
              <td className="muted">{c.unit}</td>
              <td className="num">{c.contribution >= 0 ? '+' : ''}{c.contribution.toFixed(4)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <dl className="tech-list small">
        <dt>Reference estimate (baseline)</dt><dd>{pct(result.baseline, 1)}</dd>
        <dt>Class probabilities</dt><dd>{Object.entries(result.probabilities).map(([k, v]) => `${k} ${pct(v, 1)}`).join(' · ')}</dd>
        {result.decision_threshold !== null && (
          <>
            <dt>Distance from threshold</dt>
            <dd>
              {result.confidence.toFixed(2)}. 0 means the estimate sits on the decision threshold, 1 means it is at 0% or 100%.
              Earlier screens called this "confidence"; it is not a validated confidence or uncertainty measure.
            </dd>
          </>
        )}
        <dt>Model file</dt><dd className="mono">{result.model_version} · sha256 {result.model_sha256.slice(0, 16)}…</dd>
      </dl>
    </div>
  </details>
);
