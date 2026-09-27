import React from 'react';
import { Contribution } from '../types';

/** Signed SHAP contributions, largest first. Red raises the estimate, blue lowers it. */
export const ShapChart: React.FC<{ contributions: Contribution[]; limit?: number }> = ({ contributions, limit = 10 }) => {
  const shown = contributions.slice(0, limit);
  const scale = Math.max(...shown.map((c) => Math.abs(c.contribution)), 0.01);
  return (
    <div>
      {shown.map((c) => {
        const width = `${(Math.abs(c.contribution) / scale) * 50}%`;
        return (
          <div className="shap-row" key={c.feature} title={`${c.label}: ${c.display_value}`}>
            <span>
              {c.label}
              <span className="muted"> {c.value === null ? '(not measured)' : c.display_value}</span>
            </span>
            <div className="shap-track">
              <div className={`shap-bar ${c.contribution >= 0 ? 'up' : 'down'}`} style={{ width }} />
            </div>
            <span className="mono right">{c.contribution >= 0 ? '+' : ''}{c.contribution.toFixed(3)}</span>
          </div>
        );
      })}
      {contributions.length > limit && (
        <p className="small muted" style={{ marginTop: '0.35rem' }}>
          {contributions.length - limit} smaller contributions not shown (all are in the exported report).
        </p>
      )}
    </div>
  );
};
