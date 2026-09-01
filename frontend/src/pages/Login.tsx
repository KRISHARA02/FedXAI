import React, { useState } from 'react';
import { authService, DEMO_USERS } from '../services/authService';
import { UserProfile } from '../types';
import { ShieldCheck, Lock, Activity, User, ArrowRight, CheckCircle2 } from 'lucide-react';


interface LoginProps {
  onLoginSuccess: (user: UserProfile) => void;
}

export const Login: React.FC<LoginProps> = ({ onLoginSuccess }) => {
  const [selectedUser, setSelectedUser] = useState<string>(DEMO_USERS[0].id);
  const [email, setEmail] = useState<string>(DEMO_USERS[0].email);
  const [password, setPassword] = useState<string>('••••••••••••');
  const [customRole, setCustomRole] = useState<string>('RESEARCHER');

  const handleSelectDemoUser = (user: UserProfile) => {
    setSelectedUser(user.id);
    setEmail(user.email);
    setCustomRole(user.role);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const user = authService.loginAs(selectedUser);
    onLoginSuccess(user);
  };

  return (
    <div style={{ minHeight: '100vh', background: 'radial-gradient(ellipse at top, #1e293b 0%, #0f172a 100%)', display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '2rem 1rem' }}>
      <div style={{ maxWidth: '960px', width: '100%', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(380px, 1fr))', background: '#0f172a', border: '1px solid #334155', borderRadius: '16px', overflow: 'hidden', boxShadow: '0 25px 50px -12px rgba(0, 0, 0, 0.7)' }}>
        
        {/* LEFT COLUMN: BRANDING & DEMO PROFILES */}
        <div style={{ background: '#1e293b', padding: '2.5rem', borderRight: '1px solid #334155', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', marginBottom: '1.5rem' }}>
              <div style={{ background: '#0284c7', padding: '0.5rem', borderRadius: '8px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                <Activity size={24} color="#ffffff" />
              </div>
              <div>
                <h2 style={{ margin: 0, fontSize: '1.4rem', fontWeight: 800, color: '#f8fafc' }}>FedXAI Portal</h2>
                <span style={{ fontSize: '0.75rem', color: '#38bdf8', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  Privacy-Preserving Healthcare AI
                </span>
              </div>
            </div>

            <p style={{ color: '#94a3b8', fontSize: '0.88rem', lineHeight: 1.5, marginBottom: '2rem' }}>
              Access the distributed multimodal federated learning platform, interactive 3D Grad-CAM diagnostic studio, and hospital node coordinator.
            </p>

            <h4 style={{ color: '#cbd5e1', fontSize: '0.85rem', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '0.75rem' }}>
              Select Quick-Access Demo Profile:
            </h4>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
              {DEMO_USERS.map((u) => {
                const isSelected = selectedUser === u.id;
                return (
                  <button
                    key={u.id}
                    type="button"
                    onClick={() => handleSelectDemoUser(u)}
                    style={{
                      background: isSelected ? '#0284c715' : '#0f172a',
                      border: `1px solid ${isSelected ? '#38bdf8' : '#334155'}`,
                      borderRadius: '8px',
                      padding: '0.85rem 1rem',
                      textAlign: 'left',
                      cursor: 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      transition: 'all 0.2s ease',
                    }}
                  >
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.2rem' }}>
                        <strong style={{ color: isSelected ? '#38bdf8' : '#f8fafc', fontSize: '0.88rem' }}>{u.name}</strong>
                        <span style={{ fontSize: '0.68rem', padding: '0.1rem 0.4rem', borderRadius: '4px', background: isSelected ? '#0284c7' : '#334155', color: '#ffffff', fontWeight: 700 }}>
                          {u.role}
                        </span>
                      </div>
                      <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block' }}>{u.organization}</span>
                    </div>
                    {isSelected && <CheckCircle2 size={18} color="#38bdf8" />}
                  </button>
                );
              })}
            </div>
          </div>

          <div style={{ marginTop: '2rem', display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#64748b', fontSize: '0.75rem' }}>
            <ShieldCheck size={16} color="#22c55e" />
            <span>End-to-End Encrypted Session & mTLS Ready</span>
          </div>
        </div>

        {/* RIGHT COLUMN: LOGIN FORM */}
        <div style={{ padding: '2.5rem', display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
          <div style={{ marginBottom: '1.75rem' }}>
            <h3 style={{ fontSize: '1.3rem', fontWeight: 700, color: '#f8fafc', margin: '0 0 0.4rem 0' }}>
              Sign In to Medical Console
            </h3>
            <span style={{ fontSize: '0.82rem', color: '#94a3b8' }}>
              Authenticate with your clinical investigator credentials or API token.
            </span>
          </div>

          <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
            <div>
              <label style={{ display: 'block', fontSize: '0.82rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
                Clinical Email / ID
              </label>
              <div style={{ position: 'relative' }}>
                <input
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  required
                  style={{ width: '100%', background: '#1e293b', border: '1px solid #334155', color: '#f8fafc', padding: '0.65rem 0.75rem 0.65rem 2.25rem', borderRadius: '6px', fontSize: '0.85rem' }}
                />
                <User size={16} color="#64748b" style={{ position: 'absolute', left: '0.75rem', top: '50%', transform: 'translateY(-50%)' }} />
              </div>
            </div>

            <div>
              <label style={{ display: 'block', fontSize: '0.82rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
                Password / Passphrase
              </label>
              <div style={{ position: 'relative' }}>
                <input
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  required
                  style={{ width: '100%', background: '#1e293b', border: '1px solid #334155', color: '#f8fafc', padding: '0.65rem 0.75rem 0.65rem 2.25rem', borderRadius: '6px', fontSize: '0.85rem' }}
                />
                <Lock size={16} color="#64748b" style={{ position: 'absolute', left: '0.75rem', top: '50%', transform: 'translateY(-50%)' }} />
              </div>
            </div>

            <div>
              <label style={{ display: 'block', fontSize: '0.82rem', color: '#cbd5e1', marginBottom: '0.4rem', fontWeight: 600 }}>
                Active Authorization Role
              </label>
              <select
                value={customRole}
                onChange={(e) => setCustomRole(e.target.value)}
                style={{ width: '100%', background: '#1e293b', border: '1px solid #334155', color: '#f8fafc', padding: '0.65rem', borderRadius: '6px', fontSize: '0.85rem' }}
              >
                <option value="RESEARCHER">Clinician & Researcher (Full Diagnostics & XAI)</option>
                <option value="ADMIN">System Administrator (Global FL Orchestrator)</option>
                <option value="CLIENT">Hospital Node Operator (Local Client Node)</option>
              </select>
            </div>

            <button
              type="submit"
              style={{
                background: 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)',
                color: '#ffffff',
                border: 'none',
                padding: '0.85rem',
                borderRadius: '8px',
                fontSize: '0.95rem',
                fontWeight: 700,
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                gap: '0.5rem',
                marginTop: '0.5rem',
                boxShadow: '0 4px 12px rgba(2, 132, 199, 0.3)',
              }}
            >
              Sign In to Console
              <ArrowRight size={18} />
            </button>
          </form>
        </div>
      </div>
    </div>
  );
};
