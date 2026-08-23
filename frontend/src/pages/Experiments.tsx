import React from 'react';
import { StatusBadge } from '../components/StatusBadge';

export const Experiments: React.FC = () => {
  return (
    <div style={{ padding: '2rem', maxWidth: '1200px', margin: '0 auto' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.5rem' }}>
        <div>
          <h2 style={{ color: '#f8fafc', margin: 0 }}>Research Experiments & Runs</h2>
          <p style={{ color: '#94a3b8', margin: '0.25rem 0 0 0' }}>
            Experiment history, hyperparameter tracking, and comparative diagnostic performance metric logs.
          </p>
        </div>
        <StatusBadge status="Not Implemented" />
      </div>

      <div style={{ background: '#1e293b', border: '1px border #334155', borderRadius: '8px', padding: '3rem', textAlign: 'center' }}>
        <div style={{ fontSize: '2.5rem', marginBottom: '1rem' }}>📊</div>
        <h3 style={{ color: '#f8fafc', marginTop: 0 }}>No Experiments Tracked Yet</h3>
        <p style={{ color: '#94a3b8', maxWidth: '600px', margin: '0 auto 1.5rem auto', lineHeight: 1.6 }}>
          Run logs and model checkpoint evaluations will be automatically logged and displayed here upon running benchmark comparisons.
        </p>
        <span style={{ background: '#334155', color: '#cbd5e1', padding: '0.4rem 1rem', borderRadius: '6px', fontSize: '0.85rem' }}>
          Checkpoints saved in experiments/
        </span>
      </div>
    </div>
  );
};
