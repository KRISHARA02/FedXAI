import React, { useEffect, useState } from 'react';
import { explainabilityService } from '../services/explainabilityService';
import { ExplainabilityResponse } from '../types';

export const Explainability: React.FC = () => {
  const [checkpoints, setCheckpoints] = useState<Array<{ id: string; label: string; path: string; filename: string }>>([]);
  const [selectedCheckpoint, setSelectedCheckpoint] = useState<string>('');
  const [sampleIndex, setSampleIndex] = useState<number>(0);

  const [report, setReport] = useState<ExplainabilityResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    explainabilityService
      .getAvailableCheckpoints()
      .then((data) => {
        setCheckpoints(data);
        if (data.length > 0) {
          setSelectedCheckpoint(data[0].path);
        }
      })
      .catch((err) => {
        setError(err.message || 'Failed to fetch model checkpoints');
      });
  }, []);

  const handleGenerateExplanation = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);

    try {
      const res = await explainabilityService.generateExplanation({
        checkpoint_path: selectedCheckpoint || undefined,
        sample_index: Number(sampleIndex),
      });
      setReport(res);
      setLoading(false);
    } catch (err: any) {
      setError(err.message || 'Failed to generate XAI explanation report');
      setLoading(false);
    }
  };

  return (
    <div style={{ padding: '2rem', maxWidth: '1200px', margin: '0 auto' }}>
      <h2 style={{ color: '#f8fafc', marginBottom: '0.5rem' }}>Explainable AI (XAI) Diagnostic Dashboard</h2>
      <p style={{ color: '#94a3b8', marginBottom: '2rem' }}>
        Interpret predictions from global federated model checkpoints using 3D Grad-CAM neuroimaging heatmaps, SHAP tabular feature attributions, and multimodal modality contributions.
      </p>

      {error && (
        <div style={{ background: '#451a1a', border: '1px solid #991b1b', color: '#fca5a5', padding: '1rem', borderRadius: '8px', marginBottom: '1.5rem' }}>
          <strong>Error:</strong> {error}
        </div>
      )}

      {/* 1. SELECTION FORM */}
      <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '1.5rem', marginBottom: '2rem' }}>
        <h3 style={{ margin: '0 0 1.25rem 0', color: '#f8fafc', fontSize: '1.1rem' }}>Select Checkpoint & Test Subject Sample</h3>
        <form onSubmit={handleGenerateExplanation} style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '1.25rem', alignItems: 'end' }}>
          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              Model Checkpoint
            </label>
            <select
              value={selectedCheckpoint}
              onChange={(e) => setSelectedCheckpoint(e.target.value)}
              disabled={loading}
              style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
            >
              {checkpoints.length === 0 ? (
                <option value="">No checkpoints found in experiments/</option>
              ) : (
                checkpoints.map((ckpt) => (
                  <option key={ckpt.id} value={ckpt.path}>
                    {ckpt.label}
                  </option>
                ))
              )}
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              Test Patient Sample Index (#)
            </label>
            <input
              type="number"
              min={0}
              max={1000}
              value={sampleIndex}
              onChange={(e) => setSampleIndex(Number(e.target.value))}
              disabled={loading}
              style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
            />
          </div>

          <div>
            <button
              type="submit"
              disabled={loading || checkpoints.length === 0}
              style={{
                width: '100%',
                background: loading || checkpoints.length === 0 ? '#475569' : '#0284c7',
                color: '#ffffff',
                border: 'none',
                padding: '0.65rem 1rem',
                borderRadius: '6px',
                fontWeight: 600,
                cursor: loading || checkpoints.length === 0 ? 'not-allowed' : 'pointer',
              }}
            >
              {loading ? 'Computing XAI...' : 'GENERATE EXPLANATIONS'}
            </button>
          </div>
        </form>
      </div>

      {/* 2. EXPLANATION RESULTS VIEW */}
      {report && (
        <div>
          {/* Diagnostic Summary */}
          <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '1.5rem', marginBottom: '2rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
              <div>
                <span style={{ fontSize: '0.8rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Diagnosed Prediction</span>
                <h3 style={{ margin: '0.2rem 0', color: '#38bdf8', fontSize: '1.6rem' }}>{report.prediction.class_name}</h3>
                <span style={{ fontSize: '0.85rem', color: '#cbd5e1' }}>
                  Model Confidence: <strong style={{ color: '#4ade80' }}>{(report.prediction.confidence * 100).toFixed(1)}%</strong>
                </span>
              </div>

              <div style={{ background: '#0f172a', border: '1px solid #334155', padding: '0.75rem 1.25rem', borderRadius: '6px', fontSize: '0.8rem', color: '#cbd5e1' }}>
                <div>Checkpoint: <code style={{ color: '#38bdf8' }}>{report.model_info.checkpoint_path}</code></div>
                <div>Model Type: <strong>{report.model_info.model_type}</strong> (Round: {report.model_info.federated_round})</div>
              </div>
            </div>
          </div>

          {/* 3D MRI Grad-CAM & Multimodal Modality Share */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.5rem', marginBottom: '2rem' }}>
            {/* 3D Grad-CAM Views */}
            <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '1.5rem' }}>
              <h4 style={{ margin: '0 0 0.25rem 0', color: '#f8fafc', fontSize: '1rem' }}>3D MRI Grad-CAM Heatmaps</h4>
              <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block', marginBottom: '1rem' }}>
                Spatial activations highlighted on target layer <code>{report.imaging_explanation.target_layer}</code>
              </span>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '0.75rem' }}>
                <div>
                  <img src={report.imaging_explanation.slice_images.axial} alt="Axial Slice" style={{ width: '100%', borderRadius: '4px' }} />
                  <span style={{ fontSize: '0.7rem', color: '#cbd5e1', display: 'block', textAlign: 'center', marginTop: '0.2rem' }}>Axial View</span>
                </div>
                <div>
                  <img src={report.imaging_explanation.slice_images.sagittal} alt="Sagittal Slice" style={{ width: '100%', borderRadius: '4px' }} />
                  <span style={{ fontSize: '0.7rem', color: '#cbd5e1', display: 'block', textAlign: 'center', marginTop: '0.2rem' }}>Sagittal View</span>
                </div>
                <div>
                  <img src={report.imaging_explanation.slice_images.coronal} alt="Coronal Slice" style={{ width: '100%', borderRadius: '4px' }} />
                  <span style={{ fontSize: '0.7rem', color: '#cbd5e1', display: 'block', textAlign: 'center', marginTop: '0.2rem' }}>Coronal View</span>
                </div>
              </div>
            </div>

            {/* Multimodal Modality Contribution Gauge */}
            <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '1.5rem', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
              <div>
                <h4 style={{ margin: '0 0 0.25rem 0', color: '#f8fafc', fontSize: '1rem' }}>Multimodal Modality Contributions</h4>
                <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block', marginBottom: '1.5rem' }}>
                  {report.multimodal_explanation.explanation_note}
                </span>

                <div style={{ marginBottom: '1.25rem' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem' }}>
                    <span>3D MRI Structural Brain Features</span>
                    <strong style={{ color: '#38bdf8' }}>{report.multimodal_explanation.contributions.mri_percentage}%</strong>
                  </div>
                  <div style={{ width: '100%', height: '12px', background: '#0f172a', borderRadius: '6px', overflow: 'hidden' }}>
                    <div style={{ width: `${report.multimodal_explanation.contributions.mri_percentage}%`, height: '100%', background: '#38bdf8' }} />
                  </div>
                </div>

                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem' }}>
                    <span>Tabular Clinical & Cognitive Tests</span>
                    <strong style={{ color: '#a855f7' }}>{report.multimodal_explanation.contributions.clinical_percentage}%</strong>
                  </div>
                  <div style={{ width: '100%', height: '12px', background: '#0f172a', borderRadius: '6px', overflow: 'hidden' }}>
                    <div style={{ width: `${report.multimodal_explanation.contributions.clinical_percentage}%`, height: '100%', background: '#a855f7' }} />
                  </div>
                </div>
              </div>

              <p style={{ fontSize: '0.75rem', color: '#64748b', margin: '1.5rem 0 0 0', fontStyle: 'italic' }}>
                Note: XAI outputs reflect model-attributed feature attributions and do not replace professional clinical diagnosis.
              </p>
            </div>
          </div>

          {/* Clinical Tabular Feature Importance Bar Chart */}
          <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '1.5rem' }}>
            <h4 style={{ margin: '0 0 0.25rem 0', color: '#f8fafc', fontSize: '1rem' }}>Clinical Feature Importance (SHAP / Perturbation Attribution)</h4>
            <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block', marginBottom: '1.25rem' }}>
              Positive values push prediction towards {report.prediction.class_name}; negative values push away.
            </span>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
              {report.clinical_explanation.features.map((feat) => {
                const isPos = feat.direction === 'positive';
                const absVal = Math.min(Math.abs(feat.importance) * 100, 100);
                return (
                  <div key={feat.feature} style={{ display: 'grid', gridTemplateColumns: '120px 80px 1fr 60px', alignItems: 'center', gap: '1rem', fontSize: '0.85rem' }}>
                    <span style={{ color: '#f8fafc', fontWeight: 600 }}>{feat.feature.toUpperCase()}</span>
                    <span style={{ color: '#94a3b8' }}>val: {feat.value}</span>
                    <div style={{ width: '100%', height: '8px', background: '#0f172a', borderRadius: '4px', overflow: 'hidden' }}>
                      <div
                        style={{
                          width: `${absVal}%`,
                          height: '100%',
                          background: isPos ? '#22c55e' : '#ef4444',
                        }}
                      />
                    </div>
                    <span style={{ color: isPos ? '#4ade80' : '#f87171', textAlign: 'right', fontWeight: 600 }}>
                      {isPos ? `+${feat.importance.toFixed(3)}` : feat.importance.toFixed(3)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
