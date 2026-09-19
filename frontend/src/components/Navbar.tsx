import React, { useState } from 'react';
import { UserProfile } from '../types';
import { 
  Activity, 
  Brain, 
  Network, 
  Database, 
  Cpu, 
  Play, 
  FolderArchive, 
  LogOut, 
  ChevronDown, 
  Stethoscope,
  Building2,
  Shield
} from 'lucide-react';

export type TabType =
  | 'dashboard'
  | 'diagnosis'
  | 'explainability'
  | 'federated'
  | 'training'
  | 'datasets'
  | 'models'
  | 'experiments';

interface NavbarProps {
  activeTab: TabType;
  setActiveTab: (tab: TabType) => void;
  backendHealth: boolean | null;
  currentUser: UserProfile | null;
  onLogout: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({
  activeTab,
  setActiveTab,
  backendHealth,
  currentUser,
  onLogout,
}) => {
  const [profileDropdownOpen, setProfileDropdownOpen] = useState<boolean>(false);

  const tabs: Array<{ id: TabType; label: string; icon: React.ReactNode; badge?: string }> = [
    { id: 'dashboard', label: 'Clinical Overview', icon: <Activity size={15} /> },
    { id: 'diagnosis', label: 'Patient Diagnosis', icon: <Stethoscope size={15} />, badge: 'Active' },
    { id: 'explainability', label: 'XAI Visualizer', icon: <Brain size={15} /> },
    { id: 'federated', label: 'Federated Consortium', icon: <Network size={15} /> },
    { id: 'training', label: 'Model Training', icon: <Play size={15} /> },
    { id: 'datasets', label: 'ADNI Cohort Data', icon: <Database size={15} /> },
    { id: 'models', label: 'Model Registry', icon: <Cpu size={15} /> },
    { id: 'experiments', label: 'Audit & Artifacts', icon: <FolderArchive size={15} /> },
  ];

  return (
    <header style={{ 
      background: '#0d121c', 
      borderBottom: '1px solid #1e293b', 
      position: 'sticky', 
      top: 0, 
      zIndex: 50,
      boxShadow: '0 1px 3px rgba(0, 0, 0, 0.3)'
    }}>
      {/* Top Clinical Utility Bar */}
      <div style={{ 
        borderBottom: '1px solid rgba(255, 255, 255, 0.05)', 
        background: '#090d15',
        fontSize: '0.72rem',
        color: '#64748b',
        padding: '0.25rem 1.5rem'
      }}>
        <div style={{ 
          maxWidth: '1440px', 
          margin: '0 auto', 
          display: 'flex', 
          justifyContent: 'space-between', 
          alignItems: 'center' 
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '1.25rem' }}>
            <span><strong style={{ color: '#94a3b8' }}>Protocol:</strong> ADNI-Multimodal-2026</span>
            <span style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
              <Shield size={12} color="#10b981" />
              <span>HIPAA Safe-Harbor De-identified (45 CFR § 164.514)</span>
            </span>
            <span><strong style={{ color: '#94a3b8' }}>Consortium Node:</strong> Memorial Center #01 (Active)</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
            <span>gRPC Port: <code style={{ color: '#94a3b8', fontFamily: 'var(--font-mono)' }}>50051</code></span>
            <span>FastAPI: <code style={{ color: '#94a3b8', fontFamily: 'var(--font-mono)' }}>8000</code></span>
          </div>
        </div>
      </div>

      {/* Main Header Bar */}
      <div style={{ 
        maxWidth: '1440px', 
        margin: '0 auto', 
        padding: '0.7rem 1.5rem', 
        display: 'flex', 
        justifyContent: 'space-between', 
        alignItems: 'center' 
      }}>
        
        {/* Brand & Lab Title */}
        <div 
          style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', cursor: 'pointer' }} 
          onClick={() => setActiveTab('dashboard')}
        >
          <div style={{ 
            width: '36px', 
            height: '36px', 
            borderRadius: '6px', 
            background: '#1d4ed8', 
            border: '1px solid #3b82f6',
            display: 'flex', 
            alignItems: 'center', 
            justifyContent: 'center',
            color: '#ffffff',
            boxShadow: '0 1px 3px rgba(0, 0, 0, 0.4)'
          }}>
            <Brain size={20} />
          </div>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <span style={{ fontSize: '1.15rem', fontWeight: 700, color: '#f8fafc', letterSpacing: '-0.01em' }}>
                FedXAI
              </span>
              <span style={{ 
                fontSize: '0.68rem', 
                fontWeight: 600, 
                color: '#94a3b8', 
                background: '#1e293b', 
                padding: '0.1rem 0.4rem', 
                borderRadius: '4px',
                border: '1px solid rgba(255, 255, 255, 0.08)'
              }}>
                v0.1.0 • Clinical
              </span>
            </div>
            <span style={{ fontSize: '0.74rem', color: '#64748b', display: 'block' }}>
              Multimodal Neuroimaging &amp; Privacy-Preserving Diagnostics
            </span>
          </div>
        </div>

        {/* Right Status & User Menu */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
          
          {/* Real Backend Status Chip */}
          <div style={{ 
            display: 'flex', 
            alignItems: 'center', 
            gap: '0.45rem', 
            background: '#111722', 
            padding: '0.3rem 0.65rem', 
            borderRadius: '5px', 
            border: '1px solid #1e293b', 
            fontSize: '0.73rem' 
          }}>
            <div
              style={{
                width: '7px',
                height: '7px',
                borderRadius: '50%',
                backgroundColor: backendHealth === true ? '#10b981' : backendHealth === false ? '#ef4444' : '#f59e0b',
              }}
            />
            <span style={{ color: backendHealth === true ? '#cbd5e1' : '#fca5a5', fontWeight: 500 }}>
              {backendHealth === true ? 'Backend 200 OK' : backendHealth === false ? 'API Offline' : 'Connecting...'}
            </span>
          </div>

          {/* User Profile */}
          {currentUser && (
            <div style={{ position: 'relative' }}>
              <button
                type="button"
                onClick={() => setProfileDropdownOpen(!profileDropdownOpen)}
                style={{
                  background: '#111722',
                  border: '1px solid #1e293b',
                  borderRadius: '6px',
                  padding: '0.35rem 0.65rem',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.55rem',
                  cursor: 'pointer',
                  color: '#f8fafc',
                  transition: 'border-color 0.15s ease'
                }}
              >
                <div style={{ 
                  width: '24px', 
                  height: '24px', 
                  borderRadius: '4px', 
                  background: '#2563eb', 
                  display: 'flex', 
                  alignItems: 'center', 
                  justifyContent: 'center', 
                  fontWeight: 600, 
                  fontSize: '0.75rem', 
                  color: '#ffffff' 
                }}>
                  {currentUser.name.charAt(0)}
                </div>
                <div style={{ textAlign: 'left', minWidth: '100px' }}>
                  <div style={{ fontSize: '0.78rem', fontWeight: 600, color: '#f1f5f9' }}>{currentUser.name}</div>
                  <div style={{ fontSize: '0.68rem', color: '#64748b' }}>{currentUser.role}</div>
                </div>
                <ChevronDown size={13} color="#64748b" />
              </button>

              {/* Profile Dropdown */}
              {profileDropdownOpen && (
                <div style={{ 
                  position: 'absolute', 
                  right: 0, 
                  top: '115%', 
                  width: '260px', 
                  background: '#161e2e', 
                  border: '1px solid #283548', 
                  borderRadius: '8px', 
                  padding: '0.85rem', 
                  boxShadow: '0 8px 24px rgba(0,0,0,0.5)', 
                  zIndex: 100 
                }}>
                  <div style={{ paddingBottom: '0.6rem', marginBottom: '0.6rem', borderBottom: '1px solid #283548' }}>
                    <strong style={{ color: '#f8fafc', fontSize: '0.85rem', display: 'block' }}>{currentUser.name}</strong>
                    <span style={{ fontSize: '0.72rem', color: '#94a3b8', display: 'block' }}>{currentUser.email}</span>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', marginTop: '0.35rem' }}>
                      <span style={{ 
                        fontSize: '0.65rem', 
                        padding: '0.1rem 0.35rem', 
                        borderRadius: '3px', 
                        background: 'rgba(37, 99, 235, 0.2)', 
                        color: '#60a5fa', 
                        fontWeight: 600,
                        border: '1px solid rgba(59, 130, 246, 0.3)'
                      }}>
                        {currentUser.role}
                      </span>
                      <span style={{ fontSize: '0.7rem', color: '#cbd5e1' }}>{currentUser.title}</span>
                    </div>
                  </div>

                  <div style={{ fontSize: '0.72rem', color: '#94a3b8', marginBottom: '0.75rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                      <Building2 size={13} color="#64748b" />
                      <span>{currentUser.organization}</span>
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={() => {
                      setProfileDropdownOpen(false);
                      onLogout();
                    }}
                    style={{
                      width: '100%',
                      background: 'rgba(239, 68, 68, 0.1)',
                      color: '#f87171',
                      border: '1px solid rgba(239, 68, 68, 0.25)',
                      borderRadius: '5px',
                      padding: '0.45rem',
                      fontSize: '0.78rem',
                      fontWeight: 500,
                      cursor: 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      gap: '0.35rem',
                    }}
                  >
                    <LogOut size={13} />
                    Sign Out
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Navigation Sub-Bar */}
      <div style={{ 
        maxWidth: '1440px', 
        margin: '0 auto', 
        padding: '0 1.5rem', 
        display: 'flex', 
        gap: '0.25rem', 
        overflowX: 'auto',
        borderTop: '1px solid rgba(255, 255, 255, 0.04)'
      }}>
        {tabs.map((tab) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              style={{
                background: isActive ? '#161e2e' : 'transparent',
                color: isActive ? '#f8fafc' : '#8896ab',
                border: 'none',
                borderBottom: `2px solid ${isActive ? '#2563eb' : 'transparent'}`,
                padding: '0.65rem 0.85rem',
                fontSize: '0.8rem',
                fontWeight: isActive ? 600 : 500,
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: '0.45rem',
                whiteSpace: 'nowrap',
                transition: 'all 0.15s ease',
              }}
            >
              <span style={{ color: isActive ? '#3b82f6' : '#64748b' }}>{tab.icon}</span>
              {tab.label}
              {tab.badge && (
                <span style={{ 
                  fontSize: '0.62rem', 
                  padding: '0.1rem 0.35rem', 
                  borderRadius: '3px', 
                  background: 'rgba(16, 185, 129, 0.15)', 
                  color: '#34d399', 
                  fontWeight: 600,
                  border: '1px solid rgba(16, 185, 129, 0.3)'
                }}>
                  {tab.badge}
                </span>
              )}
            </button>
          );
        })}
      </div>
    </header>
  );
};
