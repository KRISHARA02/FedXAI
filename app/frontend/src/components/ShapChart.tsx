import React from 'react';
import { Contribution } from '../types';

/** Signed SHAP contributions, largest first. Red raises the estimate, blue lowers it.
 *  `scale` shares one bar scale between several charts; `points` shows values as percentage points of the
 *  probability instead of raw SHAP numbers (the clinician view). */
export const ShapChart: React.FC<{ contributions: Contribution[]; limit?: number; scale?: number; points?: boolean; note?: boolean }> = ({
  contributions, limit = 10, scale, points = false, note = true,
}) => {
  const shown = contributions.slice(0, limit);
  const max = scale ?? Math.max(...shown.map((c) => Math.abs(c.contribution)), 0.01);
  return (
    <div>
      {shown.map((c) => {
        const width = `${(Math.abs(c.contribution) / max) * 50}%`;
        return (
          <div className="shap-row" key={c.feature} title={`${c.label}: ${c.display_value}`}>
            <span>
              {c.label}{' '}
              {c.value === null ? <span className="not-measured">not measured</span> : <span className="muted">{c.display_value}</span>}
            </span>
            <div className="shap-track">
              <div className={`shap-bar ${c.contribution >= 0 ? 'up' : 'down'}${c.value === null ? ' missing' : ''}`} style={{ width }} />
            </div>
            <span className="mono right">
              {c.contribution >= 0 ? '+' : ''}{points ? `${(c.contribution * 100).toFixed(1)} pts` : c.contribution.toFixed(3)}
            </span>
          </div>
        );
      })}
      {note && contributions.length > limit && (
        <p className="small muted" style={{ marginTop: '0.35rem' }}>
          {contributions.length - limit} smaller contributions not shown (all are in the exported report).
        </p>
      )}
    </div>
  );
};
