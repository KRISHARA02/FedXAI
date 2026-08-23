import React, { useEffect, useState } from 'react';
import { StatusBadge } from '../components/StatusBadge';
import { trainingService } from '../services/trainingService';
import { EpochMetrics, TrainingJobStatusResponse } from '../types';

export const Training: React.FC = () => {
  // Form State
  const [model, setModel] = useState<string>('multimodal');
  const [epochs, setEpochs] = useState<number>(5);
  const [batchSize, setBatchSize] = useState<number>(16);
  const [learningRate, setLearningRate] = useState<number>(0.001);

  // Active Job & Monitoring State
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<TrainingJobStatusResponse | null>(null);
  const [metricsHistory, setMetricsHistory] = useState<EpochMetrics[]>([]);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // Polling loop for active job
  useEffect(() => {
    if (!activeJobId) return;

    let isSubscribed = true;

    const poll = async () => {
      try {
        const res = await trainingService.getJobStatus(activeJobId);
        if (!isSubscribed) return;

        setJobStatus(res);

        // Fetch metrics history
        const metricsRes = await trainingService.getJobMetrics(activeJobId);
        if (isSubscribed) {
          setMetricsHistory(metricsRes);
        }

        // Keep polling if running or queued
        if (res.status === 'running' || res.status === 'queued') {
          setTimeout(poll, 1500);
        }
      } catch (err: any) {
        if (isSubscribed) {
          setError(err.message || 'Error polling training status');
        }
      }
    };

    poll();

    return () => {
      isSubscribed = false;
    };
  }, [activeJobId]);

  const handleStartTraining = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError(null);

    try {
      const res = await trainingService.startTraining({
        model,
        epochs: Number(epochs),
        batch_size: Number(batchSize),
        learning_rate: Number(learningRate),
      });

      setActiveJobId(res.job_id);
      setSubmitting(false);
    } catch (err: any) {
      setError(err.message || 'Failed to submit training job');
      setSubmitting(false);
    }
  };

  const handleCancelTraining = async () => {
    if (!activeJobId) return;
    try {
      await trainingService.cancelJob(activeJobId);
    } catch (err: any) {
      setError(err.message || 'Failed to cancel job');
    }
  };

  const progressPercent = jobStatus
    ? Math.min(Math.round((jobStatus.current_epoch / jobStatus.total_epochs) * 100), 100)
    : 0;

  return (
    <div style={{ padding: '2rem', maxWidth: '1200px', margin: '0 auto' }}>
      <h2 style={{ color: '#f8fafc', marginBottom: '0.5rem' }}>Centralized Training Orchestrator</h2>
      <p style={{ color: '#94a3b8', marginBottom: '2rem' }}>
        Configure, launch, and monitor deep learning training jobs with real-time metric tracking and experiment checkpointing.
      </p>

      {error && (
        <div style={{ background: '#451a1a', border: '1px solid #991b1b', color: '#fca5a5', padding: '1rem', borderRadius: '8px', marginBottom: '1.5rem' }}>
          <strong>Error:</strong> {error}
        </div>
      )}

      {/* 1. TRAINING CONFIGURATION FORM */}
      <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '1.5rem', marginBottom: '2rem' }}>
        <h3 style={{ margin: '0 0 1.25rem 0', color: '#f8fafc', fontSize: '1.1rem' }}>Configure & Launch Training Job</h3>
        <form onSubmit={handleStartTraining} style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '1.25rem', alignItems: 'end' }}>
          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              Target Model Architecture
            </label>
            <select
              value={model}
              onChange={(e) => setModel(e.target.value)}
              disabled={submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
              style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
            >
              <option value="multimodal">Multimodal Feature Fusion (Recommended)</option>
              <option value="mri">3D Structural MRI Encoder</option>
              <option value="clinical">Tabular Clinical MLP</option>
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              Epochs ({epochs})
            </label>
            <input
              type="number"
              min={1}
              max={100}
              value={epochs}
              onChange={(e) => setEpochs(Number(e.target.value))}
              disabled={submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
              style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
            />
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              Batch Size
            </label>
            <select
              value={batchSize}
              onChange={(e) => setBatchSize(Number(e.target.value))}
              disabled={submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
              style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
            >
              <option value={8}>8 Samples</option>
              <option value={16}>16 Samples</option>
              <option value={32}>32 Samples</option>
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              Learning Rate
            </label>
            <input
              type="number"
              step={0.0001}
              min={0.0001}
              max={0.1}
              value={learningRate}
              onChange={(e) => setLearningRate(Number(e.target.value))}
              disabled={submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
              style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
            />
          </div>

          <div>
            <button
              type="submit"
              disabled={submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
              style={{
                width: '100%',
                background: submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued') ? '#475569' : '#0284c7',
                color: '#ffffff',
                border: 'none',
                padding: '0.65rem 1rem',
                borderRadius: '6px',
                fontWeight: 600,
                cursor: submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued') ? 'not-allowed' : 'pointer',
              }}
            >
              {submitting ? 'Submitting...' : 'START TRAINING'}
            </button>
          </div>
        </form>
      </div>

      {/* 2. ACTIVE JOB MONITORING VIEW */}
      {jobStatus && (
        <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '1.5rem', marginBottom: '2rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem', flexWrap: 'wrap', gap: '1rem' }}>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                <h3 style={{ margin: 0, color: '#f8fafc' }}>Job: {jobStatus.job_id}</h3>
                <StatusBadge status={jobStatus.status} />
              </div>
              <span style={{ fontSize: '0.8rem', color: '#94a3b8' }}>
                Model: <strong>{jobStatus.model}</strong> | Created: {new Date(jobStatus.created_at).toLocaleTimeString()}
              </span>
            </div>

            {(jobStatus.status === 'running' || jobStatus.status === 'queued') && (
              <button
                onClick={handleCancelTraining}
                style={{ background: '#991b1b', color: '#fca5a5', border: '1px solid #b91c1c', padding: '0.4rem 0.9rem', borderRadius: '6px', cursor: 'pointer', fontWeight: 600, fontSize: '0.85rem' }}
              >
                Cancel Training
              </button>
            )}
          </div>

          {/* Progress Bar */}
          <div style={{ marginBottom: '1.5rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem' }}>
              <span>Training Progress (Epoch {jobStatus.current_epoch} / {jobStatus.total_epochs})</span>
              <span>{progressPercent}%</span>
            </div>
            <div style={{ width: '100%', height: '10px', background: '#0f172a', borderRadius: '5px', overflow: 'hidden' }}>
              <div
                style={{
                  width: `${progressPercent}%`,
                  height: '100%',
                  background: jobStatus.status === 'completed' ? '#22c55e' : jobStatus.status === 'failed' ? '#ef4444' : '#38bdf8',
                  transition: 'width 0.3s ease',
                }}
              />
            </div>
          </div>

          {/* Live Metric Cards */}
          {jobStatus.latest_metrics && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: '1rem', marginBottom: '1.5rem' }}>
              <div style={{ background: '#0f172a', padding: '1rem', borderRadius: '6px', border: '1px solid #334155' }}>
                <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block' }}>TRAIN LOSS</span>
                <strong style={{ color: '#f43f5e', fontSize: '1.2rem' }}>{jobStatus.latest_metrics.train_loss.toFixed(4)}</strong>
              </div>
              <div style={{ background: '#0f172a', padding: '1rem', borderRadius: '6px', border: '1px solid #334155' }}>
                <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block' }}>VAL LOSS</span>
                <strong style={{ color: '#fb923c', fontSize: '1.2rem' }}>{jobStatus.latest_metrics.val_loss.toFixed(4)}</strong>
              </div>
              <div style={{ background: '#0f172a', padding: '1rem', borderRadius: '6px', border: '1px solid #334155' }}>
                <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block' }}>ACCURACY</span>
                <strong style={{ color: '#38bdf8', fontSize: '1.2rem' }}>{(jobStatus.latest_metrics.accuracy * 100).toFixed(1)}%</strong>
              </div>
              <div style={{ background: '#0f172a', padding: '1rem', borderRadius: '6px', border: '1px solid #334155' }}>
                <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block' }}>F1 SCORE</span>
                <strong style={{ color: '#4ade80', fontSize: '1.2rem' }}>{jobStatus.latest_metrics.f1.toFixed(4)}</strong>
              </div>
              <div style={{ background: '#0f172a', padding: '1rem', borderRadius: '6px', border: '1px solid #334155' }}>
                <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block' }}>ROC-AUC</span>
                <strong style={{ color: '#a855f7', fontSize: '1.2rem' }}>{jobStatus.latest_metrics.roc_auc.toFixed(4)}</strong>
              </div>
            </div>
          )}

          {/* SVG Metrics Trend Visualizations */}
          {metricsHistory.length > 0 && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: '1.5rem', background: '#0f172a', padding: '1.25rem', borderRadius: '8px' }}>
              <div>
                <h4 style={{ margin: '0 0 0.5rem 0', color: '#cbd5e1', fontSize: '0.85rem' }}>Loss Curve (Train vs Validation)</h4>
                <svg width="100%" height="120" viewBox="0 0 300 120" style={{ background: '#1e293b', borderRadius: '6px' }}>
                  {metricsHistory.map((m, idx) => {
                    const x = (idx / Math.max(metricsHistory.length - 1, 1)) * 260 + 20;
                    const yTrain = 110 - Math.min(m.train_loss, 2.0) * 45;
                    const yVal = 110 - Math.min(m.val_loss, 2.0) * 45;
                    return (
                      <g key={idx}>
                        <circle cx={x} cy={yTrain} r="4" fill="#f43f5e" />
                        <circle cx={x} cy={yVal} r="4" fill="#fb923c" />
                      </g>
                    );
                  })}
                </svg>
                <div style={{ display: 'flex', gap: '1rem', fontSize: '0.75rem', marginTop: '0.4rem' }}>
                  <span style={{ color: '#f43f5e' }}>● Train Loss</span>
                  <span style={{ color: '#fb923c' }}>● Val Loss</span>
                </div>
              </div>

              <div>
                <h4 style={{ margin: '0 0 0.5rem 0', color: '#cbd5e1', fontSize: '0.85rem' }}>Validation Metric (F1 Score)</h4>
                <svg width="100%" height="120" viewBox="0 0 300 120" style={{ background: '#1e293b', borderRadius: '6px' }}>
                  {metricsHistory.map((m, idx) => {
                    const x = (idx / Math.max(metricsHistory.length - 1, 1)) * 260 + 20;
                    const yF1 = 110 - m.f1 * 90;
                    return <circle key={idx} cx={x} cy={yF1} r="5" fill="#4ade80" />;
                  })}
                </svg>
                <div style={{ display: 'flex', gap: '1rem', fontSize: '0.75rem', marginTop: '0.4rem' }}>
                  <span style={{ color: '#4ade80' }}>● Validation F1 Score</span>
                </div>
              </div>
            </div>
          )}

          {/* Completed Checkpoint Summary */}
          {jobStatus.status === 'completed' && jobStatus.best_metrics && (
            <div style={{ marginTop: '1.5rem', background: '#064e3b', border: '1px solid #047857', borderRadius: '8px', padding: '1.25rem', color: '#ecfdf5' }}>
              <h4 style={{ margin: '0 0 0.5rem 0', color: '#6ee7b7' }}>🎉 Training Completed & Checkpoint Saved</h4>
              <p style={{ margin: '0 0 0.5rem 0', fontSize: '0.85rem' }}>
                Best Validation F1: <strong>{jobStatus.best_metrics.f1.toFixed(4)}</strong> (Epoch {jobStatus.best_metrics.epoch}) | ROC-AUC: <strong>{jobStatus.best_metrics.roc_auc.toFixed(4)}</strong>
              </p>
              <div style={{ fontSize: '0.8rem', background: '#022c22', padding: '0.5rem 0.75rem', borderRadius: '4px' }}>
                Checkpoint File: <code>{jobStatus.checkpoint_path}</code><br />
                Experiment Folder: <code>{jobStatus.experiment_dir}</code>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
