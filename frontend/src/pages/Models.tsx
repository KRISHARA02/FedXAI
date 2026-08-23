import React, { useEffect, useState } from 'react';
import { apiService } from '../services/api';
import { ModelDetail } from '../types';
import { StatusBadge } from '../components/StatusBadge';

export const Models: React.FC = () => {
  const [models, setModels] = useState<ModelDetail[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiService
      .getModels()
      .then((data) => {
        setModels(data.models);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.message || 'Failed to load model registry');
        setLoading(false);
      });
  }, []);

  if (loading) return <div style={{ padding: '2rem', color: '#94a3b8' }}>Loading model registry...</div>;
  if (error) return <div style={{ padding: '2rem', color: '#f87171' }}>Error: {error}</div>;

  return (
    <div style={{ padding: '2rem', maxWidth: '1200px', margin: '0 auto' }}>
      <h2 style={{ color: '#f8fafc', marginBottom: '0.5rem' }}>Model Registry & Architectures</h2>
      <p style={{ color: '#94a3b8', marginBottom: '2rem' }}>
        Modular deep learning feature encoders, multimodal fusion networks, and federated learning orchestrators.
      </p>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.5rem' }}>
        {models.map((model) => (
          <div
            key={model.id}
            style={{
              background: '#1e293b',
              border: '1px solid #334155',
              borderRadius: '8px',
              padding: '1.5rem',
              display: 'flex',
              flexDirection: 'column',
              justifyContent: 'space-between',
            }}
          >
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '1rem' }}>
                <h3 style={{ margin: 0, color: '#f8fafc', fontSize: '1.1rem' }}>{model.name}</h3>
                <StatusBadge status={model.status} />
              </div>
              <p style={{ fontSize: '0.85rem', color: '#cbd5e1', lineHeight: 1.5, marginBottom: '1.5rem' }}>
                {model.description}
              </p>
            </div>

            <div style={{ borderTop: '1px solid #334155', paddingTop: '1rem', display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', color: '#94a3b8' }}>
              <div>
                <span>Architecture:</span> <strong style={{ color: '#38bdf8' }}>{model.architecture}</strong>
              </div>
              {model.feature_dim > 0 && (
                <div>
                  <span>Feature Dim:</span> <strong style={{ color: '#4ade80' }}>{model.feature_dim}d</strong>
                </div>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
