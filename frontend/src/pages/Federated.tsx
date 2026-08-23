import React, { useEffect, useState } from 'react';
import { StatusBadge } from '../components/StatusBadge';
import { federatedService } from '../services/federatedService';
import { FederatedJobStatusResponse, FederatedRoundMetrics } from '../types';

export const Federated: React.FC = () => {
  // Form State
  const [numClients, setNumClients] = useState<number>(3);
  const [clientsPerRound, setClientsPerRound] = useState<number>(3);
  const [numRounds, setNumRounds] = useState<number>(5);
  const [localEpochs, setLocalEpochs] = useState<number>(2);
  const [learningRate, setLearningRate] = useState<number>(0.001);
  const [algorithm, setAlgorithm] = useState<string>('fedavg');
  const [partitionStrategy, setPartitionStrategy] = useState<string>('iid');
  const [modelType, setModelType] = useState<string>('multimodal');

  // Privacy State (Phase 8)
  const [dpEnabled, setDpEnabled] = useState<boolean>(true);
  const [dpClipNorm, setDpClipNorm] = useState<number>(1.0);
  const [dpNoiseMultiplier, setDpNoiseMultiplier] = useState<number>(1.1);

  // Distributed gRPC State (Phase 9)
  const [flMode, setFlMode] = useState<string>('distributed');
  const [grpcPort, setGrpcPort] = useState<number>(50051);

  // Job Monitoring State
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<FederatedJobStatusResponse | null>(null);
  const [roundsHistory, setRoundsHistory] = useState<FederatedRoundMetrics[]>([]);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // Polling loop
  useEffect(() => {
    if (!activeJobId) return;

    let isSubscribed = true;

    const poll = async () => {
      try {
        const res = await federatedService.getJobStatus(activeJobId);
        if (!isSubscribed) return;

        setJobStatus(res);

        const roundsRes = await federatedService.getJobRounds(activeJobId);
        if (isSubscribed) {
          setRoundsHistory(roundsRes);
        }

        if (res.status === 'running' || res.status === 'queued') {
          setTimeout(poll, 1500);
        }
      } catch (err: any) {
        if (isSubscribed) {
          setError(err.message || 'Error polling federated status');
        }
      }
    };

    poll();

    return () => {
      isSubscribed = false;
    };
  }, [activeJobId]);

  const handleStartSimulation = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError(null);

    try {
      const res = await federatedService.startSimulation({
        num_clients: Number(numClients),
        clients_per_round: Number(clientsPerRound),
        num_rounds: Number(numRounds),
        local_epochs: Number(localEpochs),
        learning_rate: Number(learningRate),
        algorithm,
        partition_strategy: partitionStrategy,
        model: modelType,
        dp_enabled: dpEnabled,
        dp_clip_norm: Number(dpClipNorm),
        dp_noise_multiplier: Number(dpNoiseMultiplier),
        dp_delta: 0.00001,
        fl_mode: flMode,
        grpc_port: Number(grpcPort),
      });

      setActiveJobId(res.job_id);
      setSubmitting(false);
    } catch (err: any) {
      setError(err.message || 'Failed to submit federated simulation job');
      setSubmitting(false);
    }
  };

  const handleStopSimulation = async () => {
    if (!activeJobId) return;
    try {
      await federatedService.stopJob(activeJobId);
    } catch (err: any) {
      setError(err.message || 'Failed to stop federated simulation');
    }
  };

  const progressPercent = jobStatus
    ? Math.min(Math.round((jobStatus.current_round / jobStatus.total_rounds) * 100), 100)
    : 0;

  return (
    <div style={{ padding: '2rem', maxWidth: '1200px', margin: '0 auto' }}>
      <h2 style={{ color: '#f8fafc', marginBottom: '0.5rem' }}>Real Distributed Federated Learning Orchestrator (gRPC)</h2>
      <p style={{ color: '#94a3b8', marginBottom: '2rem' }}>
        Orchestrate multi-hospital federated learning across networked gRPC client processes using FedAvg parameter aggregation, Differential Privacy (DP) clipping, and binary Protobuf tensor transport.
      </p>

      {error && (
        <div style={{ background: '#451a1a', border: '1px solid #991b1b', color: '#fca5a5', padding: '1rem', borderRadius: '8px', marginBottom: '1.5rem' }}>
          <strong>Error:</strong> {error}
        </div>
      )}

      {/* 1. CONFIGURATION FORM */}
      <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '1.5rem', marginBottom: '2rem' }}>
        <h3 style={{ margin: '0 0 1.25rem 0', color: '#f8fafc', fontSize: '1.1rem' }}>Distributed gRPC & Privacy Configuration</h3>
        <form onSubmit={handleStartSimulation} style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '1.25rem', alignItems: 'end' }}>
          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              Execution Mode
            </label>
            <select
              value={flMode}
              onChange={(e) => setFlMode(e.target.value)}
              disabled={submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
              style={{ width: '100%', background: '#0f172a', border: '1px solid #38bdf8', color: '#38bdf8', padding: '0.6rem', borderRadius: '6px', fontWeight: 600 }}
            >
              <option value="distributed">Distributed Network (gRPC Transport)</option>
              <option value="simulated">Simulated In-Process (Local)</option>
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              gRPC Listening Port
            </label>
            <input
              type="number"
              value={grpcPort}
              onChange={(e) => setGrpcPort(Number(e.target.value))}
              disabled={flMode !== 'distributed' || submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
              style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
            />
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              Target Architecture
            </label>
            <select
              value={modelType}
              onChange={(e) => setModelType(e.target.value)}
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
              Hospital Client Nodes
            </label>
            <select
              value={numClients}
              onChange={(e) => {
                const val = Number(e.target.value);
                setNumClients(val);
                if (clientsPerRound > val) setClientsPerRound(val);
              }}
              disabled={submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
              style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
            >
              <option value={3}>3 Hospital Nodes (A:60%, B:25%, C:15%)</option>
              <option value={5}>5 Hospital Nodes</option>
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              Aggregation Algorithm
            </label>
            <select
              value={algorithm}
              onChange={(e) => setAlgorithm(e.target.value)}
              disabled={submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
              style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
            >
              <option value="fedavg">FedAvg (Baseline)</option>
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              Federated Rounds ({numRounds})
            </label>
            <input
              type="number"
              min={1}
              max={100}
              value={numRounds}
              onChange={(e) => setNumRounds(Number(e.target.value))}
              disabled={submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
              style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
            />
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              Local Epochs per Round
            </label>
            <input
              type="number"
              min={1}
              max={20}
              value={localEpochs}
              onChange={(e) => setLocalEpochs(Number(e.target.value))}
              disabled={submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
              style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
            />
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              Local Learning Rate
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

          {/* Differential Privacy Section */}
          <div style={{ gridColumn: '1 / -1', background: '#0f172a', padding: '1rem', borderRadius: '6px', border: '1px solid #334155', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '1rem', alignItems: 'center' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <input
                type="checkbox"
                id="dp_toggle"
                checked={dpEnabled}
                onChange={(e) => setDpEnabled(e.target.checked)}
                disabled={submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
                style={{ width: '18px', height: '18px', cursor: 'pointer' }}
              />
              <label htmlFor="dp_toggle" style={{ color: '#38bdf8', fontWeight: 600, fontSize: '0.9rem', cursor: 'pointer' }}>
                Enable Differential Privacy (DP)
              </label>
            </div>

            <div>
              <label style={{ display: 'block', fontSize: '0.75rem', color: '#94a3b8', marginBottom: '0.2rem' }}>
                Clip Norm Threshold (C)
              </label>
              <input
                type="number"
                step={0.1}
                min={0.1}
                max={10.0}
                value={dpClipNorm}
                onChange={(e) => setDpClipNorm(Number(e.target.value))}
                disabled={!dpEnabled || submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
                style={{ width: '100%', background: '#1e293b', border: '1px solid #334155', color: '#f8fafc', padding: '0.4rem', borderRadius: '4px' }}
              />
            </div>

            <div>
              <label style={{ display: 'block', fontSize: '0.75rem', color: '#94a3b8', marginBottom: '0.2rem' }}>
                Gaussian Noise Scale (σ)
              </label>
              <input
                type="number"
                step={0.1}
                min={0.0}
                max={5.0}
                value={dpNoiseMultiplier}
                onChange={(e) => setDpNoiseMultiplier(Number(e.target.value))}
                disabled={!dpEnabled || submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
                style={{ width: '100%', background: '#1e293b', border: '1px solid #334155', color: '#f8fafc', padding: '0.4rem', borderRadius: '4px' }}
              />
            </div>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
              Data Partition Strategy
            </label>
            <select
              value={partitionStrategy}
              onChange={(e) => setPartitionStrategy(e.target.value)}
              disabled={submitting || (jobStatus?.status === 'running' || jobStatus?.status === 'queued')}
              style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
            >
              <option value="iid">IID (Uniform Subject Partition)</option>
              <option value="non_iid">Non-IID (Skewed Class Partition)</option>
            </select>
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
              {submitting ? 'Initializing...' : 'START SIMULATION'}
            </button>
          </div>
        </form>
      </div>

      {/* 2. ACTIVE SIMULATION & PRIVACY ACCOUNTING MONITOR */}
      {jobStatus && (
        <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '1.5rem', marginBottom: '2rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem', flexWrap: 'wrap', gap: '1rem' }}>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                <h3 style={{ margin: 0, color: '#f8fafc' }}>FL Job: {jobStatus.job_id}</h3>
                <StatusBadge status={jobStatus.status} />
              </div>
              <span style={{ fontSize: '0.8rem', color: '#94a3b8' }}>
                Mode: <strong style={{ color: '#38bdf8' }}>{jobStatus.configuration.fl_mode?.toUpperCase() || 'SIMULATED'}</strong> | Algorithm: <strong>FedAvg</strong> | DP: <strong style={{ color: jobStatus.configuration.dp_enabled ? '#4ade80' : '#f87171' }}>{jobStatus.configuration.dp_enabled ? 'ENABLED' : 'DISABLED'}</strong> | gRPC Port: <strong>{jobStatus.configuration.grpc_port || 50051}</strong>
              </span>
            </div>

            {(jobStatus.status === 'running' || jobStatus.status === 'queued') && (
              <button
                onClick={handleStopSimulation}
                style={{ background: '#991b1b', color: '#fca5a5', border: '1px solid #b91c1c', padding: '0.4rem 0.9rem', borderRadius: '6px', cursor: 'pointer', fontWeight: 600, fontSize: '0.85rem' }}
              >
                Stop Simulation
              </button>
            )}
          </div>

          {/* Progress Bar */}
          <div style={{ marginBottom: '1.5rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', color: '#cbd5e1', marginBottom: '0.4rem' }}>
              <span>Federated Round Progress (Round {jobStatus.current_round} / {jobStatus.total_rounds})</span>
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

          {/* Privacy Budget Accounting Card */}
          {jobStatus.privacy_accounting && (
            <div style={{ background: '#0f172a', border: '1px solid #0284c7', borderRadius: '6px', padding: '1rem', marginBottom: '1.5rem' }}>
              <h4 style={{ margin: '0 0 0.5rem 0', color: '#38bdf8', fontSize: '0.9rem' }}>🛡️ Differential Privacy Budget Accounting (Rényi DP)</h4>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: '1rem', fontSize: '0.8rem', color: '#cbd5e1' }}>
                <div>Epsilon (ε): <strong style={{ color: '#4ade80', fontSize: '1.1rem' }}>{jobStatus.privacy_accounting.epsilon}</strong></div>
                <div>Delta (δ): <strong style={{ color: '#a855f7' }}>{jobStatus.privacy_accounting.delta}</strong></div>
                <div>Clip Norm (C): <strong>{jobStatus.privacy_accounting.clip_norm}</strong></div>
                <div>Noise Scale (σ): <strong>{jobStatus.privacy_accounting.noise_multiplier}</strong></div>
              </div>
            </div>
          )}

          {/* Hospital Client Cards */}
          {jobStatus.latest_round_metrics && (
            <div style={{ marginBottom: '1.5rem' }}>
              <h4 style={{ margin: '0 0 0.75rem 0', color: '#cbd5e1', fontSize: '0.9rem' }}>Participating Hospital Clients (Round {jobStatus.latest_round_metrics.round}):</h4>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '1rem' }}>
                {jobStatus.latest_round_metrics.client_updates.map((client) => (
                  <div key={client.client_id} style={{ background: '#0f172a', border: '1px solid #334155', borderRadius: '6px', padding: '1rem' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.5rem' }}>
                      <strong style={{ color: '#38bdf8', fontSize: '0.9rem' }}>{client.client_name}</strong>
                      <StatusBadge status={client.status === 'success' ? 'Completed' : 'Failed'} />
                    </div>
                    <div style={{ fontSize: '0.8rem', color: '#94a3b8', display: 'flex', flexDirection: 'column', gap: '0.2rem' }}>
                      <span>Samples: <strong style={{ color: '#f8fafc' }}>{client.num_samples}</strong></span>
                      <span>Local Train Loss: <strong style={{ color: '#f43f5e' }}>{client.metrics.train_loss?.toFixed(4) || 'N/A'}</strong></span>
                      <span>Local Val F1: <strong style={{ color: '#4ade80' }}>{client.metrics.f1?.toFixed(4) || 'N/A'}</strong></span>
                      {client.privacy_meta && (
                        <span style={{ fontSize: '0.75rem', color: '#64748b' }}>
                          L2 Norm: {client.privacy_meta.update_l2_norm} | Clipped: {client.privacy_meta.is_clipped ? 'Yes' : 'No'}
                        </span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Global Aggregated Metrics */}
          {jobStatus.latest_round_metrics && (
            <div>
              <h4 style={{ margin: '0 0 0.75rem 0', color: '#cbd5e1', fontSize: '0.9rem' }}>FedAvg Aggregated Global Model Metrics:</h4>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: '1rem', marginBottom: '1.5rem' }}>
                <div style={{ background: '#0f172a', padding: '1rem', borderRadius: '6px', border: '1px solid #334155' }}>
                  <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block' }}>GLOBAL LOSS</span>
                  <strong style={{ color: '#fb923c', fontSize: '1.2rem' }}>{jobStatus.latest_round_metrics.global_metrics.val_loss?.toFixed(4) || 'N/A'}</strong>
                </div>
                <div style={{ background: '#0f172a', padding: '1rem', borderRadius: '6px', border: '1px solid #334155' }}>
                  <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block' }}>GLOBAL ACCURACY</span>
                  <strong style={{ color: '#38bdf8', fontSize: '1.2rem' }}>{((jobStatus.latest_round_metrics.global_metrics.accuracy || 0) * 100).toFixed(1)}%</strong>
                </div>
                <div style={{ background: '#0f172a', padding: '1rem', borderRadius: '6px', border: '1px solid #334155' }}>
                  <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block' }}>GLOBAL F1 SCORE</span>
                  <strong style={{ color: '#4ade80', fontSize: '1.2rem' }}>{jobStatus.latest_round_metrics.global_metrics.f1_score?.toFixed(4) || 'N/A'}</strong>
                </div>
                <div style={{ background: '#0f172a', padding: '1rem', borderRadius: '6px', border: '1px solid #334155' }}>
                  <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block' }}>GLOBAL ROC-AUC</span>
                  <strong style={{ color: '#a855f7', fontSize: '1.2rem' }}>{jobStatus.latest_round_metrics.global_metrics.roc_auc?.toFixed(4) || 'N/A'}</strong>
                </div>
              </div>
            </div>
          )}

          {/* SVG Round Metrics Trend Chart */}
          {roundsHistory.length > 0 && (
            <div style={{ background: '#0f172a', padding: '1.25rem', borderRadius: '8px' }}>
              <h4 style={{ margin: '0 0 0.5rem 0', color: '#cbd5e1', fontSize: '0.85rem' }}>Global Performance Convergence Across Rounds</h4>
              <svg width="100%" height="120" viewBox="0 0 300 120" style={{ background: '#1e293b', borderRadius: '6px' }}>
                {roundsHistory.map((r, idx) => {
                  const x = (idx / Math.max(roundsHistory.length - 1, 1)) * 260 + 20;
                  const f1 = r.global_metrics.f1_score || 0.0;
                  const yF1 = 110 - f1 * 90;
                  return <circle key={idx} cx={x} cy={yF1} r="5" fill="#38bdf8" />;
                })}
              </svg>
              <div style={{ display: 'flex', gap: '1rem', fontSize: '0.75rem', marginTop: '0.4rem' }}>
                <span style={{ color: '#38bdf8' }}>● Global F1 Score per Round</span>
              </div>
            </div>
          )}

          {/* Completed Checkpoint Summary */}
          {jobStatus.status === 'completed' && (
            <div style={{ marginTop: '1.5rem', background: '#064e3b', border: '1px solid #047857', borderRadius: '8px', padding: '1.25rem', color: '#ecfdf5' }}>
              <h4 style={{ margin: '0 0 0.5rem 0', color: '#6ee7b7' }}>🎉 Real Distributed Federated Simulation Completed</h4>
              <p style={{ margin: '0 0 0.5rem 0', fontSize: '0.85rem' }}>
                Best Global F1 Score: <strong>{jobStatus.best_global_f1.toFixed(4)}</strong> | DP Epsilon: <strong>{jobStatus.privacy_accounting?.epsilon}</strong>
              </p>
              <div style={{ fontSize: '0.8rem', background: '#022c22', padding: '0.5rem 0.75rem', borderRadius: '4px' }}>
                Experiment Folder: <code>{jobStatus.experiment_dir}</code>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
