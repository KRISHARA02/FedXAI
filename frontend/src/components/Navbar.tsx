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
  Building2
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
    { id: 'dashboard', label: 'Overview', icon: <Activity size={16} /> },
    { id: 'diagnosis', label: 'Patient Diagnosis', icon: <Stethoscope size={16} />, badge: 'LIVE' },
    { id: 'explainability', label: 'XAI Explorer', icon: <Brain size={16} /> },
    { id: 'federated', label: 'Federated Learning', icon: <Network size={16} /> },
    { id: 'training', label: 'Centralized Train', icon: <Play size={16} /> },
    { id: 'datasets', label: 'Datasets', icon: <Database size={16} /> },
    { id: 'models', label: 'Architectures', icon: <Cpu size={16} /> },
    { id: 'experiments', label: 'Experiments', icon: <FolderArchive size={16} /> },
  ];

  return (
    <header style={{ background: '#0f172a', borderBottom: '1px solid #1e293b', position: 'sticky', top: 0, zIndex: 50 }}>
      {/* TOP HEADER BAR */}
      <div style={{ maxWidth: '1440px', margin: '0 auto', padding: '0.75rem 1.5rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        
        {/* LOGO & TITLE */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', cursor: 'pointer' }} onClick={() => setActiveTab('dashboard')}>
          <div style={{ background: 'linear-gradient(135deg, #0284c7 0%, #38bdf8 100%)', padding: '0.5rem', borderRadius: '10px', display: 'flex', alignItems: 'center', justifyContent: 'center', boxShadow: '0 0 15px rgba(56, 189, 248, 0.3)' }}>
            <Activity size={22} color="#ffffff" />
          </div>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <span style={{ fontSize: '1.25rem', fontWeight: 800, color: '#f8fafc', letterSpacing: '-0.02em' }}>FedXAI</span>
              <span style={{ background: '#0284c720', color: '#38bdf8', fontSize: '0.7rem', fontWeight: 700, padding: '0.15rem 0.45rem', borderRadius: '4px', border: '1px solid #0284c740' }}>
                v0.1.0-MED
              </span>
            </div>
            <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block' }}>
              Federated Multimodal Medical Learning
            </span>
          </div>
        </div>

        {/* RIGHT STATUS & USER PROFILE */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '1.25rem' }}>
          
          {/* Backend Connectivity Status */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', background: '#1e293b', padding: '0.35rem 0.75rem', borderRadius: '999px', border: '1px solid #334155', fontSize: '0.75rem' }}>
            <div
              style={{
                width: '8px',
                height: '8px',
                borderRadius: '50%',
                backgroundColor: backendHealth === true ? '#22c55e' : backendHealth === false ? '#ef4444' : '#eab308',
                boxShadow: backendHealth === true ? '0 0 8px #22c55e' : 'none',
              }}
            />
            <span style={{ color: backendHealth === true ? '#e2e8f0' : '#fca5a5', fontWeight: 600 }}>
              {backendHealth === true ? 'FastAPI Online' : backendHealth === false ? 'API Disconnected' : 'Checking API...'}
            </span>
          </div>

          {/* User Profile Menu */}
          {currentUser && (
            <div style={{ position: 'relative' }}>
              <button
                type="button"
                onClick={() => setProfileDropdownOpen(!profileDropdownOpen)}
                style={{
                  background: '#1e293b',
                  border: '1px solid #334155',
                  borderRadius: '8px',
                  padding: '0.4rem 0.75rem',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.6rem',
                  cursor: 'pointer',
                  color: '#f8fafc',
                }}
              >
                <div style={{ width: '28px', height: '28px', borderRadius: '50%', background: '#0284c7', display: 'flex', alignItems: 'center', justifyContent: 'center', fontWeight: 700, fontSize: '0.8rem', color: '#ffffff' }}>
                  {currentUser.name.charAt(0)}
                </div>
                <div style={{ textAlign: 'left', display: 'none', minWidth: '120px' }}>
                  <div style={{ fontSize: '0.8rem', fontWeight: 600, color: '#f8fafc' }}>{currentUser.name}</div>
                  <div style={{ fontSize: '0.7rem', color: '#94a3b8' }}>{currentUser.organization}</div>
                </div>
                <ChevronDown size={14} color="#94a3b8" />
              </button>

              {/* Dropdown Card */}
              {profileDropdownOpen && (
                <div style={{ position: 'absolute', right: 0, top: '120%', width: '280px', background: '#1e293b', border: '1px solid #334155', borderRadius: '10px', padding: '1rem', boxShadow: '0 10px 25px rgba(0,0,0,0.5)', zIndex: 100 }}>
                  <div style={{ paddingBottom: '0.75rem', marginBottom: '0.75rem', borderBottom: '1px solid #334155' }}>
                    <strong style={{ color: '#f8fafc', fontSize: '0.9rem', display: 'block' }}>{currentUser.name}</strong>
                    <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block' }}>{currentUser.email}</span>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', marginTop: '0.4rem' }}>
                      <span style={{ fontSize: '0.68rem', padding: '0.1rem 0.4rem', borderRadius: '4px', background: '#0284c7', color: '#ffffff', fontWeight: 700 }}>
                        {currentUser.role}
                      </span>
                      <span style={{ fontSize: '0.72rem', color: '#cbd5e1' }}>{currentUser.title}</span>
                    </div>
                  </div>

                  <div style={{ fontSize: '0.75rem', color: '#94a3b8', marginBottom: '0.75rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', marginBottom: '0.2rem' }}>
                      <Building2 size={14} color="#38bdf8" />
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
                      background: '#451a1a',
                      color: '#fca5a5',
                      border: '1px solid #991b1b',
                      borderRadius: '6px',
                      padding: '0.5rem',
                      fontSize: '0.8rem',
                      fontWeight: 600,
                      cursor: 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      gap: '0.4rem',
                    }}
                  >
                    <LogOut size={14} />
                    Sign Out
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* NAVIGATION TABS */}
      <div style={{ maxWidth: '1440px', margin: '0 auto', padding: '0 1.5rem', display: 'flex', gap: '0.35rem', overflowX: 'auto' }}>
        {tabs.map((tab) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              style={{
                background: isActive ? '#1e293b' : 'transparent',
                color: isActive ? '#38bdf8' : '#94a3b8',
                border: 'none',
                borderBottom: `2px solid ${isActive ? '#38bdf8' : 'transparent'}`,
                padding: '0.75rem 1rem',
                fontSize: '0.85rem',
                fontWeight: isActive ? 700 : 500,
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: '0.5rem',
                whiteSpace: 'nowrap',
                transition: 'all 0.15s ease',
              }}
            >
              {tab.icon}
              {tab.label}
              {tab.badge && (
                <span style={{ fontSize: '0.65rem', padding: '0.1rem 0.35rem', borderRadius: '999px', background: '#0284c7', color: '#ffffff', fontWeight: 800 }}>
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
