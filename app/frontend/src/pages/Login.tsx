import React, { useState } from 'react';
import { Brain, Lightbulb, Lock, LogIn, Network, ShieldCheck, User as UserIcon } from 'lucide-react';
import { api, session } from '../services/api';
import { User } from '../types';
import { ErrorNotice, SyntheticDataNotice } from '../components/Common';

const POINTS: Array<[React.ReactNode, string, string]> = [
  [<Network size={18} />, 'Federated learning', 'Hospitals train one shared model; patient records never leave the hospital.'],
  [<Lightbulb size={18} />, 'Explainable results', 'Every 24-month risk estimate comes with the factors that drove it.'],
  [<ShieldCheck size={18} />, 'Privacy by design', 'Differential privacy, an egress allow-list, signed models and a tamper-evident audit log.'],
];

export const Login: React.FC<{ onSignedIn: (user: User) => void }> = ({ onSignedIn }) => {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const result = await api.login(username, password);
      session.save(result);
      onSignedIn(result.user);
    } catch (err) {
      setError(err instanceof TypeError ? 'The FedXAI node API is not reachable. Is the backend running?' : (err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="login-wrap">
      <div className="login-shell">
        <section className="login-intro">
          <div className="brand login-brand">
            <Brain size={34} className="brand-icon" />
            <span>FedXAI</span>
          </div>
          <h1>Alzheimer's progression risk, learned across hospitals</h1>
          <p className="secondary">
            A federated and explainable clinical decision-support prototype for patients with mild cognitive impairment.
          </p>
          <ul className="login-points">
            {POINTS.map(([icon, title, text]) => (
              <li key={title}>
                <span className="stat-icon">{icon}</span>
                <span><strong>{title}</strong><span className="small secondary">{text}</span></span>
              </li>
            ))}
          </ul>
        </section>

        <section className="card login-card stack">
          <div>
            <h2>Sign in to your clinical node</h2>
            <p className="small secondary" style={{ marginTop: '0.25rem' }}>Clinicians, hospital administrators and the federation's super administrator.</p>
          </div>
          <form className="stack" onSubmit={submit}>
            <label className="field">
              Email or username
              <span className="input-icon">
                <UserIcon size={15} />
                <input className="input" value={username} onChange={(e) => setUsername(e.target.value)} autoFocus required autoComplete="username" />
              </span>
            </label>
            <label className="field">
              Password
              <span className="input-icon">
                <Lock size={15} />
                <input className="input" type="password" value={password} onChange={(e) => setPassword(e.target.value)} required autoComplete="current-password" />
              </span>
            </label>
            <ErrorNotice error={error} />
            <button className="btn btn-primary login-submit" type="submit" disabled={busy}>
              <LogIn size={15} /> {busy ? 'Signing in...' : 'Sign in'}
            </button>
          </form>
          <div className="well small secondary">
            Development accounts: <code>dr.rao</code> (clinician), <code>admin.a</code> / <code>admin.b</code> (hospital
            administrators) and <code>admin</code> (super administrator). The password is
            set with <code>FEDXAI_DEMO_PASSWORD</code> when the node first starts.
          </div>
          <SyntheticDataNotice />
        </section>
      </div>
    </div>
  );
};
