import React, { useEffect, useState } from 'react';
import { apiService } from '../services/api';
import { ProjectStatusResponse } from '../types';
import { StatusBadge } from '../components/StatusBadge';

export const Dashboard: React.FC = () => {
  const [status, setStatus] = useState<ProjectStatusResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiService
      .getStatus()
      .then((data) => {
        setStatus(data);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.message || 'Failed to fetch system status from FastAPI backend');
        setLoading(false);
      });
  }, []);

  if (loading) {
    return <div style={{ padding: '2rem', color: '#94a3b8' }}>Loading project status...</div>;
  }

  if (error) {
    return (
      <div style={{ padding: '2rem', color: '#f87171', background: '#451a1a', borderRadius: '8px', margin: '2rem' }}>
        <h3>Error Connecting to Backend API</h3>
        <p>{error}</p>
        <p style={{ fontSize: '0.85rem', color: '#fca5a5' }}>
          Please make sure FastAPI backend is running via <code>uvicorn backend.app.main:app --port 8000</code>.
        </p>
      </div>
    );
  }

  return (
    <div style={{ padding: '2rem', maxWidth: '1200px', margin: '0 auto' }}>
      <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '1.5rem', marginBottom: '2rem' }}>
        <h2 style={{ margin: '0 0 0.5rem 0', color: '#f8fafc' }}>FedXAI System Overview</h2>
        <p style={{ color: '#94a3b8', margin: '0 0 1rem 0' }}>
          Privacy-Preserving Multimodal Deep Learning Framework for Alzheimer's Disease Diagnosis using ADNI-style Structural MRI and Tabular Clinical Data.
        </p>
        <div style={{ display: 'flex', gap: '1.5rem', flexWrap: 'wrap' }}>
          <div>
            <span style={{ fontSize: '0.8rem', color: '#64748b' }}>CURRENT STAGE</span>
            <div style={{ color: '#38bdf8', fontWeight: 600 }}>{status?.current_phase}</div>
          </div>
          <div>
            <span style={{ fontSize: '0.8rem', color: '#64748b' }}>Active Models</span>
            <div style={{ color: '#4ade80', fontWeight: 600 }}>MRI Encoder & Clinical MLP</div>
          </div>
        </div>
      </div>

      <h3 style={{ color: '#f8fafc', marginBottom: '1rem' }}>Active ML Components</h3>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', gap: '1rem', marginBottom: '2.5rem' }}>
        {status &&
          Object.entries(status.active_components).map(([key, val]) => (
            <div key={key} style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '1.25rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.5rem' }}>
                <span style={{ color: '#cbd5e1', fontWeight: 600, textTransform: 'capitalize' }}>
                  {key.replace('_', ' ')}
                </span>
                <StatusBadge status={val} />
              </div>
              <p style={{ fontSize: '0.8rem', color: '#64748b', margin: 0 }}>
                {val === 'Ready' ? 'Operational in ml/ package' : 'Scheduled for upcoming development phase'}
              </p>
            </div>
          ))}
      </div>

      <h3 style={{ color: '#f8fafc', marginBottom: '1rem' }}>Project Roadmap & Phases</h3>
      <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', overflow: 'hidden' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.9rem' }}>
          <thead>
            <tr style={{ background: '#0f172a', color: '#94a3b8', borderBottom: '1px solid #334155' }}>
              <th style={{ padding: '0.75rem 1rem' }}>Phase</th>
              <th style={{ padding: '0.75rem 1rem' }}>Name</th>
              <th style={{ padding: '0.75rem 1rem' }}>Status</th>
            </tr>
          </thead>
          <tbody>
            {status?.phases.map((p) => (
              <tr key={p.phase} style={{ borderBottom: '1px solid #334155' }}>
                <td style={{ padding: '0.75rem 1rem', color: '#38bdf8', fontWeight: 600 }}>Phase {p.phase}</td>
                <td style={{ padding: '0.75rem 1rem', color: '#e2e8f0' }}>{p.name}</td>
                <td style={{ padding: '0.75rem 1rem' }}>
                  <StatusBadge status={p.status} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
