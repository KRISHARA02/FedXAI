import React from 'react';

export type TabType =
  | 'dashboard'
  | 'datasets'
  | 'models'
  | 'training'
  | 'federated'
  | 'explainability'
  | 'experiments';

interface NavbarProps {
  activeTab: TabType;
  setActiveTab: (tab: TabType) => void;
  backendHealth: boolean | null;
}

export const Navbar: React.FC<NavbarProps> = ({ activeTab, setActiveTab, backendHealth }) => {
  const tabs: { id: TabType; label: string }[] = [
    { id: 'dashboard', label: 'Dashboard' },
    { id: 'datasets', label: 'Datasets' },
    { id: 'models', label: 'Models' },
    { id: 'training', label: 'Training' },
    { id: 'federated', label: 'Federated Learning' },
    { id: 'explainability', label: 'Explainability' },
    { id: 'experiments', label: 'Experiments' },
  ];

  return (
    <header style={{ backgroundColor: '#1e293b', borderBottom: '1px solid #334155', padding: '0.75rem 1.5rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
          <h1 style={{ margin: 0, fontSize: '1.4rem', color: '#38bdf8', fontWeight: 700, letterSpacing: '-0.02em' }}>
            FedXAI
          </h1>
          <span style={{ fontSize: '0.8rem', color: '#94a3b8', background: '#0f172a', padding: '0.2rem 0.5rem', borderRadius: '4px' }}>
            Multimodal Alzheimer's AI
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.85rem' }}>
          <span style={{ color: '#94a3b8' }}>Backend API:</span>
          <span
            style={{
              display: 'inline-block',
              width: '8px',
              height: '8px',
              borderRadius: '50%',
              backgroundColor: backendHealth === true ? '#22c55e' : backendHealth === false ? '#ef4444' : '#eab308',
            }}
          />
          <span style={{ color: backendHealth === true ? '#4ade80' : backendHealth === false ? '#f87171' : '#fde047' }}>
            {backendHealth === true ? 'Connected' : backendHealth === false ? 'Disconnected' : 'Checking...'}
          </span>
        </div>
      </div>

      <nav style={{ display: 'flex', gap: '0.5rem', overflowX: 'auto' }}>
        {tabs.map((tab) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              style={{
                background: isActive ? '#38bdf8' : 'transparent',
                color: isActive ? '#0f172a' : '#cbd5e1',
                border: 'none',
                padding: '0.4rem 0.9rem',
                borderRadius: '6px',
                fontWeight: isActive ? 600 : 500,
                fontSize: '0.875rem',
                cursor: 'pointer',
                transition: 'all 0.15s ease',
              }}
            >
              {tab.label}
            </button>
          );
        })}
      </nav>
    </header>
  );
};
