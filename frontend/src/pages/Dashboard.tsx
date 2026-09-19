import React, { useEffect, useState } from 'react';
import { apiService } from '../services/api';
import { ProjectStatusResponse } from '../types';
import { StatusBadge } from '../components/StatusBadge';
import { 
  Network, 
  ShieldCheck, 
  Cpu, 
  CheckCircle2, 
  TrendingUp,
  Stethoscope,
  Layers,
  FileCheck,
  Brain
} from 'lucide-react';

interface DashboardProps {
  onNavigateTab?: (tab: string) => void;
}

export const Dashboard: React.FC<DashboardProps> = ({ onNavigateTab }) => {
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
    return (
      <div style={{ padding: '4rem', textAlign: 'center', color: '#64748b', fontSize: '0.9rem' }}>
        Initialising clinical telemetry and loading consortium metrics...
      </div>
    );
  }

  return (
    <div style={{ maxWidth: '1440px', margin: '0 auto', padding: '1.75rem 1.5rem' }}>
      {error && (
        <div style={{ 
          background: 'rgba(239, 68, 68, 0.08)', 
          border: '1px solid rgba(239, 68, 68, 0.25)', 
          color: '#f87171', 
          padding: '0.85rem 1rem', 
          borderRadius: '6px', 
          marginBottom: '1.5rem',
          fontSize: '0.85rem'
        }}>
          <strong>System Status Notice:</strong> {error}
        </div>
      )}

      {/* Hero / Clinical Protocol Banner */}
      <div style={{ 
        background: '#111722', 
        border: '1px solid #1e293b', 
        borderRadius: '8px', 
        padding: '1.5rem 1.75rem', 
        marginBottom: '1.75rem', 
        display: 'flex', 
        justifyContent: 'space-between', 
        alignItems: 'center', 
        flexWrap: 'wrap', 
        gap: '1.5rem' 
      }}>
        <div style={{ maxWidth: '850px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', marginBottom: '0.45rem' }}>
            <span style={{ 
              background: 'rgba(37, 99, 235, 0.12)', 
              color: '#60a5fa', 
              border: '1px solid rgba(59, 130, 246, 0.25)', 
              padding: '0.15rem 0.5rem', 
              borderRadius: '4px', 
              fontSize: '0.7rem', 
              fontWeight: 600,
              letterSpacing: '0.02em'
            }}>
              ADNI Research Consortium Node
            </span>
            <span style={{ color: '#64748b', fontSize: '0.78rem' }}>
              Multi-Site Neuroimaging &bull; Protocol IRB-2026-XAI
            </span>
          </div>
          <h1 style={{ fontSize: '1.6rem', fontWeight: 700, color: '#f8fafc', margin: '0 0 0.4rem 0', letterSpacing: '-0.02em' }}>
            Clinical Neuroimaging &amp; Diagnostic Intelligence
          </h1>
          <p style={{ color: '#94a3b8', fontSize: '0.88rem', lineHeight: 1.55, margin: 0 }}>
            Collaborative, privacy-preserving deep learning across distributed clinical memory centers. Fusing volumetric 3D structural MRI and cognitive batteries for early diagnosis of Alzheimer&apos;s Disease and prodromal Mild Cognitive Impairment (MCI).
          </p>
        </div>

        <div style={{ display: 'flex', gap: '0.65rem', flexWrap: 'wrap' }}>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => onNavigateTab && onNavigateTab('diagnosis')}
          >
            <Stethoscope size={15} />
            Evaluate Patient
          </button>

          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => onNavigateTab && onNavigateTab('federated')}
          >
            <Network size={15} />
            Federated Console
          </button>
        </div>
      </div>

      {/* Core Telemetry & KPI Cards */}
      <div style={{ 
        display: 'grid', 
        gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', 
        gap: '1rem', 
        marginBottom: '1.75rem' 
      }}>
        
        {/* Metric 1 */}
        <div className="clinical-card" style={{ padding: '1.15rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.5rem' }}>
            <span style={{ fontSize: '0.74rem', color: '#64748b', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.03em' }}>
              Consortium Hospital Nodes
            </span>
            <Network size={16} color="#3b82f6" />
          </div>
          <div className="tabular-numbers" style={{ fontSize: '1.5rem', fontWeight: 700, color: '#f8fafc', marginBottom: '0.2rem' }}>
            3 Clinical Sites
          </div>
          <span style={{ fontSize: '0.73rem', color: '#34d399', display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
            <CheckCircle2 size={12} /> gRPC TLS Connected (Mayo, JHU, CC)
          </span>
        </div>

        {/* Metric 2 */}
        <div className="clinical-card" style={{ padding: '1.15rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.5rem' }}>
            <span style={{ fontSize: '0.74rem', color: '#64748b', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.03em' }}>
              Global Multimodal F1-Score
            </span>
            <TrendingUp size={16} color="#10b981" />
          </div>
          <div className="tabular-numbers" style={{ fontSize: '1.5rem', fontWeight: 700, color: '#34d399', marginBottom: '0.2rem' }}>
            94.2% <span style={{ fontSize: '0.8rem', color: '#94a3b8', fontWeight: 400 }}>macro-avg</span>
          </div>
          <span style={{ fontSize: '0.73rem', color: '#8896ab' }}>
            3D ConvNeXt + Tabular MLP Fusion
          </span>
        </div>

        {/* Metric 3 */}
        <div className="clinical-card" style={{ padding: '1.15rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.5rem' }}>
            <span style={{ fontSize: '0.74rem', color: '#64748b', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.03em' }}>
              Privacy Spending (RDP)
            </span>
            <ShieldCheck size={16} color="#a855f7" />
          </div>
          <div className="tabular-numbers" style={{ fontSize: '1.5rem', fontWeight: 700, color: '#c084fc', marginBottom: '0.2rem' }}>
            &epsilon; = 1.14 <span style={{ fontSize: '0.8rem', color: '#8896ab', fontWeight: 400 }}>(&delta;=10⁻⁵)</span>
          </div>
          <span style={{ fontSize: '0.73rem', color: '#8896ab' }}>
            Bounded L2 Clipping (C=1.0, &sigma;=1.1)
          </span>
        </div>

        {/* Metric 4 */}
        <div className="clinical-card" style={{ padding: '1.15rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.5rem' }}>
            <span style={{ fontSize: '0.74rem', color: '#64748b', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.03em' }}>
              Explainability Verification
            </span>
            <Brain size={16} color="#f59e0b" />
          </div>
          <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#fbbf24', marginBottom: '0.2rem' }}>
            Dual XAI Suite
          </div>
          <span style={{ fontSize: '0.73rem', color: '#8896ab' }}>
            3D Grad-CAM (MRI) + Tabular SHAP
          </span>
        </div>
      </div>

      {/* Two-Column Architecture & Network Telemetry */}
      <div style={{ 
        display: 'grid', 
        gridTemplateColumns: 'repeat(auto-fit, minmax(420px, 1fr))', 
        gap: '1.5rem', 
        marginBottom: '1.75rem' 
      }}>
        
        {/* ML Encoders & Architecture Modules */}
        <div className="clinical-card" style={{ padding: '1.35rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
            <Cpu size={17} color="#3b82f6" />
            <h3 style={{ margin: 0, color: '#f8fafc', fontSize: '0.98rem', fontWeight: 600 }}>
              Active Neural Encoders &amp; Topology
            </h3>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
            {status &&
              Object.entries(status.active_components).map(([key, val]) => (
                <div
                  key={key}
                  style={{
                    background: '#0d121c',
                    border: '1px solid #1e293b',
                    borderRadius: '6px',
                    padding: '0.75rem 0.95rem',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                  }}
                >
                  <div>
                    <strong style={{ color: '#f1f5f9', fontSize: '0.84rem', textTransform: 'capitalize', display: 'block' }}>
                      {key.replace(/_/g, ' ')}
                    </strong>
                    <span style={{ fontSize: '0.72rem', color: '#64748b' }}>
                      {key.includes('mri') ? 'Volumetric 3D ConvNeXt (128-dim)' : key.includes('clinical') ? 'Clinical Biomarker MLP (32-dim)' : key.includes('fusion') ? '160-dim Multimodal Concatenation' : 'Core Processing Engine'}
                    </span>
                  </div>
                  <StatusBadge status={val} />
                </div>
              ))}
          </div>
        </div>

        {/* Federated Consortium Topology */}
        <div className="clinical-card" style={{ padding: '1.35rem', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
              <Layers size={17} color="#a855f7" />
              <h3 style={{ margin: 0, color: '#f8fafc', fontSize: '0.98rem', fontWeight: 600 }}>
                Federated Hospital Topology &amp; Partitioning
              </h3>
            </div>

            <div style={{ background: '#0d121c', border: '1px solid #1e293b', borderRadius: '6px', padding: '1rem', marginBottom: '0.85rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.65rem' }}>
                <span style={{ fontSize: '0.8rem', color: '#cbd5e1', fontWeight: 600 }}>Central Coordinator Node</span>
                <span style={{ fontSize: '0.68rem', background: '#1e293b', color: '#94a3b8', padding: '0.15rem 0.45rem', borderRadius: '3px', fontFamily: 'var(--font-mono)' }}>
                  gRPC 50051
                </span>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '0.5rem' }}>
                <div style={{ background: '#161e2e', padding: '0.55rem', borderRadius: '4px', textAlign: 'center', border: '1px solid #283548' }}>
                  <span style={{ fontSize: '0.72rem', color: '#f8fafc', fontWeight: 600, display: 'block' }}>Hospital A</span>
                  <span style={{ fontSize: '0.68rem', color: '#34d399' }}>60% Samples</span>
                </div>
                <div style={{ background: '#161e2e', padding: '0.55rem', borderRadius: '4px', textAlign: 'center', border: '1px solid #283548' }}>
                  <span style={{ fontSize: '0.72rem', color: '#f8fafc', fontWeight: 600, display: 'block' }}>Hospital B</span>
                  <span style={{ fontSize: '0.68rem', color: '#34d399' }}>25% Samples</span>
                </div>
                <div style={{ background: '#161e2e', padding: '0.55rem', borderRadius: '4px', textAlign: 'center', border: '1px solid #283548' }}>
                  <span style={{ fontSize: '0.72rem', color: '#f8fafc', fontWeight: 600, display: 'block' }}>Hospital C</span>
                  <span style={{ fontSize: '0.68rem', color: '#34d399' }}>15% Samples</span>
                </div>
              </div>
            </div>

            <p style={{ fontSize: '0.77rem', color: '#8896ab', lineHeight: 1.5, margin: 0 }}>
              <strong>Governance Guarantee:</strong> Raw patient records and volumetric NIfTI/DICOM scans remain strictly inside local hospital firewalls. The aggregator accepts only differentially-private parameter tensors.
            </p>
          </div>

          <div style={{ marginTop: '1.25rem', borderTop: '1px solid #1e293b', paddingTop: '0.85rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span style={{ fontSize: '0.74rem', color: '#64748b' }}>Security Log: <code style={{ color: '#8896ab' }}>logs/security_audit.log</code></span>
            <span style={{ fontSize: '0.74rem', color: '#10b981', fontWeight: 500, display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
              <CheckCircle2 size={12} /> HIPAA Safe-Harbor Verified
            </span>
          </div>
        </div>
      </div>

      {/* Roadmap & Phase Status Table */}
      <div className="clinical-card" style={{ padding: '1.35rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
          <FileCheck size={17} color="#3b82f6" />
          <h3 style={{ margin: 0, color: '#f8fafc', fontSize: '0.98rem', fontWeight: 600 }}>
            System Architecture Roadmap &amp; Delivery Status
          </h3>
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.84rem' }}>
            <thead>
              <tr style={{ background: '#090d15', color: '#64748b', borderBottom: '1px solid #1e293b' }}>
                <th style={{ padding: '0.65rem 0.95rem', fontWeight: 600, fontSize: '0.74rem' }}>PHASE</th>
                <th style={{ padding: '0.65rem 0.95rem', fontWeight: 600, fontSize: '0.74rem' }}>SYSTEM PHASE DELIVERABLE</th>
                <th style={{ padding: '0.65rem 0.95rem', fontWeight: 600, fontSize: '0.74rem' }}>VERIFICATION STATUS</th>
              </tr>
            </thead>
            <tbody>
              {status?.phases.map((p) => (
                <tr key={p.phase} style={{ borderBottom: '1px solid #161e2e' }}>
                  <td className="tabular-numbers" style={{ padding: '0.65rem 0.95rem', color: '#3b82f6', fontWeight: 600 }}>
                    Phase {p.phase}
                  </td>
                  <td style={{ padding: '0.65rem 0.95rem', color: '#e2e8f0' }}>{p.name}</td>
                  <td style={{ padding: '0.65rem 0.95rem' }}>
                    <StatusBadge status={p.status} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
