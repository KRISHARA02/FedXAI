import React from 'react';
import { FeatureSpec, Values } from '../types';

interface Props {
  features: FeatureSpec[];
  values: Values;
  onChange: (values: Values) => void;
}

/** Inputs for the measurements recorded at a visit, grouped as in PRD section 4.3. Empty = not measured. */
export const ValuesForm: React.FC<Props> = ({ features, values, onChange }) => {
  const perVisit = features.filter((f) => f.per_visit);
  const groups = Array.from(new Set(perVisit.map((f) => f.group)));
  return (
    <div className="stack">
      {groups.map((group) => (
        <div key={group}>
          <h3 className="secondary" style={{ marginBottom: '0.5rem' }}>{group}</h3>
          <div className="form-grid">
            {perVisit.filter((f) => f.group === group).map((f) => (
              <label className="field" key={f.name} title={`Accepted range ${f.low} to ${f.high}`}>
                {f.label} <span className="muted">({f.unit})</span>
                <input
                  className="input mono"
                  type="number"
                  step="any"
                  min={f.low}
                  max={f.high}
                  value={values[f.name] ?? ''}
                  placeholder="not measured"
                  onChange={(e) => onChange({ ...values, [f.name]: e.target.value === '' ? null : Number(e.target.value) })}
                />
              </label>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
};
