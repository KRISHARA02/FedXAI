import React, { useEffect, useState } from 'react';
import { apiService } from '../services/api';
import { DatasetDetail } from '../types';
import { StatusBadge } from '../components/StatusBadge';

export const Datasets: React.FC = () => {
  const [datasets, setDatasets] = useState<DatasetDetail[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiService
      .getDatasets()
      .then((data) => {
        setDatasets(data.datasets);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.message || 'Failed to load dataset registry');
        setLoading(false);
      });
  }, []);

  if (loading) return <div style={{ padding: '2rem', color: '#94a3b8' }}>Loading dataset registry...</div>;
  if (error) return <div style={{ padding: '2rem', color: '#f87171' }}>Error: {error}</div>;

  return (
    <div style={{ padding: '2rem', maxWidth: '1200px', margin: '0 auto' }}>
      <h2 style={{ color: '#f8fafc', marginBottom: '0.5rem' }}>Dataset Registry</h2>
      <p style={{ color: '#94a3b8', marginBottom: '2rem' }}>
        Synthetic Mock ADNI datasets used for development prior to real ADNI integration.
      </p>

      {datasets.map((ds) => (
        <div key={ds.id} style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '1.5rem', marginBottom: '1.5rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
            <div>
              <h3 style={{ margin: 0, color: '#f8fafc' }}>{ds.name}</h3>
              <span style={{ fontSize: '0.8rem', color: '#94a3b8' }}>
                {ds.is_mock ? 'Synthetic Mock Dataset (Phase 1)' : 'Real ADNI Dataset'}
              </span>
            </div>
            <StatusBadge status="Ready" />
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '1rem', background: '#0f172a', padding: '1rem', borderRadius: '6px', marginBottom: '1.5rem' }}>
            <div>
              <span style={{ fontSize: '0.75rem', color: '#64748b', display: 'block' }}>SUBJECT COUNT</span>
              <strong style={{ color: '#38bdf8', fontSize: '1.1rem' }}>{ds.num_subjects} Subjects</strong>
            </div>
            <div>
              <span style={{ fontSize: '0.75rem', color: '#64748b', display: 'block' }}>TOTAL SAMPLES (VISITS)</span>
              <strong style={{ color: '#4ade80', fontSize: '1.1rem' }}>{ds.num_samples} Visits</strong>
            </div>
            <div>
              <span style={{ fontSize: '0.75rem', color: '#64748b', display: 'block' }}>VISIT CODES</span>
              <strong style={{ color: '#cbd5e1' }}>{ds.visits.join(', ')}</strong>
            </div>
            <div>
              <span style={{ fontSize: '0.75rem', color: '#64748b', display: 'block' }}>MRI SPATIAL SHAPE</span>
              <strong style={{ color: '#f43f5e' }}>[{ds.mri_shape.join(', ')}]</strong>
            </div>
          </div>

          <div style={{ marginBottom: '1rem' }}>
            <h4 style={{ margin: '0 0 0.5rem 0', color: '#cbd5e1', fontSize: '0.9rem' }}>Clinical & Cognitive Metrics ({ds.clinical_features.length} Features):</h4>
            <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
              {ds.clinical_features.map((feat) => (
                <span key={feat} style={{ background: '#334155', color: '#f1f5f9', padding: '0.2rem 0.6rem', borderRadius: '4px', fontSize: '0.8rem' }}>
                  {feat}
                </span>
              ))}
            </div>
          </div>

          <div>
            <h4 style={{ margin: '0 0 0.5rem 0', color: '#cbd5e1', fontSize: '0.9rem' }}>Target Classes ({ds.num_classes}):</h4>
            <div style={{ display: 'flex', gap: '0.5rem' }}>
              {ds.class_names.map((name, idx) => (
                <span key={name} style={{ background: '#0284c7', color: '#ffffff', padding: '0.2rem 0.6rem', borderRadius: '4px', fontSize: '0.8rem', fontWeight: 600 }}>
                  {idx}: {name}
                </span>
              ))}
            </div>
          </div>
        </div>
      ))}
    </div>
  );
};
