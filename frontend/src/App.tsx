import React, { useEffect, useState } from 'react';
import { Activity, Boxes, FileText, Network, Server, Users } from 'lucide-react';
import { api, session } from './services/api';
import { User } from './types';
import { Login } from './pages/Login';
import { OverviewPage } from './pages/Overview';
import { PatientsPage } from './pages/Patients';
import { PatientWorkspace } from './pages/PatientWorkspace';
import { TrainingPage } from './pages/Training';
import { SitesPage } from './pages/Sites';
import { ModelVersionsPage } from './pages/ModelVersions';
import { ReportsPage } from './pages/Reports';

export type Page = 'overview' | 'patients' | 'training' | 'sites' | 'models' | 'reports';

const NAV: Array<{ id: Page; label: string; icon: React.ReactNode }> = [
  { id: 'overview', label: 'Overview', icon: <Activity size={15} /> },
  { id: 'patients', label: 'Patients', icon: <Users size={15} /> },
  { id: 'training', label: 'Federated training', icon: <Network size={15} /> },
  { id: 'sites', label: 'Sites', icon: <Server size={15} /> },
  { id: 'models', label: 'Model versions', icon: <Boxes size={15} /> },
  { id: 'reports', label: 'Reports', icon: <FileText size={15} /> },
];

export const App: React.FC = () => {
  const [user, setUser] = useState<User | null>(() => session.load()?.user ?? null);
  const [page, setPage] = useState<Page>('overview');
  const [patientId, setPatientId] = useState<number | null>(null);

  useEffect(() => session.onExpired(() => setUser(null)), []);

  const navigate = (target: Page) => {
    setPatientId(null);
    setPage(target);
  };

  const signOut = async () => {
    await api.logout().catch(() => undefined);
    session.clear();
    setUser(null);
  };

  if (!user) {
    return <Login onSignedIn={(u) => { setUser(u); navigate('overview'); }} />;
  }

  const isAdmin = user.role === 'ADMIN';
  let content: React.ReactNode;
  if (page === 'patients' && patientId !== null) {
    content = <PatientWorkspace patientId={patientId} onBack={() => setPatientId(null)} />;
  } else if (page === 'patients') {
    content = <PatientsPage onOpen={setPatientId} />;
  } else if (page === 'training') {
    content = <TrainingPage isAdmin={isAdmin} onNavigate={navigate} />;
  } else if (page === 'sites') {
    content = <SitesPage isAdmin={isAdmin} />;
  } else if (page === 'models') {
    content = <ModelVersionsPage isAdmin={isAdmin} />;
  } else if (page === 'reports') {
    content = <ReportsPage isAdmin={isAdmin} />;
  } else {
    content = <OverviewPage user={user} onNavigate={navigate} />;
  }

  return (
    <div>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            FedXAI <small>clinical node</small>
          </div>
          <nav className="nav">
            {NAV.map((item) => (
              <button key={item.id} className={page === item.id ? 'active' : ''} onClick={() => navigate(item.id)}>
                {item.icon} {item.label}
              </button>
            ))}
          </nav>
          <div className="user-box">
            <span>
              {user.full_name} <span className="muted">({user.role === 'ADMIN' ? 'site administrator' : 'clinician'})</span>
            </span>
            <button className="btn btn-small" onClick={signOut}>Sign out</button>
          </div>
        </div>
      </header>
      <main>{content}</main>
    </div>
  );
};

export default App;
