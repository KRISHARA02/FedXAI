import React, { useState } from 'react';
import { api, session } from '../services/api';
import { User } from '../types';
import { ErrorNotice } from '../components/Common';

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
      <div className="card login-card stack">
        <div>
          <h1>FedXAI</h1>
          <p className="secondary">Alzheimer's progression risk - clinical node sign-in</p>
        </div>
        <form className="stack" onSubmit={submit}>
          <label className="field">
            Username
            <input className="input" value={username} onChange={(e) => setUsername(e.target.value)} autoFocus required />
          </label>
          <label className="field">
            Password
            <input className="input" type="password" value={password} onChange={(e) => setPassword(e.target.value)} required />
          </label>
          <ErrorNotice error={error} />
          <button className="btn btn-primary" type="submit" disabled={busy}>
            {busy ? 'Signing in...' : 'Sign in'}
          </button>
        </form>
        <p className="small muted">
          Development accounts: <code>dr.rao</code> (clinician) and <code>admin</code> (site administrator). The password is
          set with <code>FEDXAI_DEMO_PASSWORD</code> when the node first starts.
        </p>
      </div>
    </div>
  );
};
