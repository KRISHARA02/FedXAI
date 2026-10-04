import React, { useEffect, useState } from 'react';
import { Activity, Boxes, Brain, ClipboardCheck, Cpu, FileText, Home, Network, Server, Users } from 'lucide-react';
import { api, session } from './services/api';
import { User } from './types';
import { Login } from './pages/Login';
import { OverviewPage } from './pages/Overview';
import { ClinicianOverview } from './pages/ClinicianOverview';
import { AssessmentsPage } from './pages/Assessments';
import { PatientsPage } from './pages/Patients';
import { PatientWorkspace } from './pages/PatientWorkspace';
import { TrainingPage } from './pages/Training';
import { GeneralModelPage } from './pages/GeneralModel';
import { SitesPage } from './pages/Sites';
import { ModelVersionsPage } from './pages/ModelVersions';
import { ReportsPage } from './pages/Reports';
import { Avatar } from './components/Clinical';

export type Page = 'overview' | 'patients' | 'assessments' | 'training' | 'general' | 'sites' | 'models' | 'reports';

const ADMIN_NAV: Array<{ id: Page; label: string; icon: React.ReactNode }> = [
  { id: 'overview', label: 'Overview', icon: <Activity size={15} /> },
  { id: 'training', label: 'Federated training', icon: <Network size={15} /> },
  { id: 'general', label: 'General model training', icon: <Cpu size={15} /> },
  { id: 'sites', label: 'Sites', icon: <Server size={15} /> },
  { id: 'models', label: 'Model versions', icon: <Boxes size={15} /> },
  { id: 'reports', label: 'Reports', icon: <FileText size={15} /> },
];

// Clinicians see the clinical workflow plus read-only views of the hospitals and the model in use;
// training, activation, rollback and the audit log stay with administrators.
const CLINICIAN_NAV: typeof ADMIN_NAV = [
  { id: 'overview', label: 'Overview', icon: <Home size={15} /> },
  { id: 'patients', label: 'Patients', icon: <Users size={15} /> },
  { id: 'assessments', label: 'Assessments', icon: <ClipboardCheck size={15} /> },
  { id: 'reports', label: 'Reports', icon: <FileText size={15} /> },
  { id: 'sites', label: 'Sites', icon: <Server size={15} /> },
  { id: 'models', label: 'Model versions', icon: <Boxes size={15} /> },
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
  const openPatient = (id: number) => { setPage('patients'); setPatientId(id); };
  let content: React.ReactNode;
  if (page === 'patients' && patientId !== null && !isAdmin) {
    content = <PatientWorkspace patientId={patientId} onBack={() => setPatientId(null)} />;
  } else if (page === 'patients' && !isAdmin) {
    content = <PatientsPage onOpen={setPatientId} />;
  } else if ((page === 'assessments' || page === 'reports') && !isAdmin) {
    content = <AssessmentsPage key={page} mode={page} onOpenPatient={openPatient} />;
  } else if (page === 'overview' && !isAdmin) {
    content = <ClinicianOverview user={user} onNavigate={navigate} onOpenPatient={openPatient} />;
  } else if (page === 'training' && isAdmin) {
    content = <TrainingPage isAdmin={isAdmin} onOpenVersions={() => navigate('models')} />;
  } else if (page === 'general' && isAdmin) {
    content = <GeneralModelPage onNavigate={navigate} />;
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
            <Brain size={22} className="brand-icon" />
            <span>FedXAI</span>
            <small>Federated learning for<br />Alzheimer's risk prediction</small>
          </div>
          <nav className="nav">
            {(isAdmin ? ADMIN_NAV : CLINICIAN_NAV).map((item) => (
              <button key={item.id} className={page === item.id ? 'active' : ''} onClick={() => navigate(item.id)}>
                {item.icon} {item.label}
              </button>
            ))}
          </nav>
          <div className="user-box">
            <span className="user-name">
              {user.full_name}<small>{isAdmin ? 'Site administrator' : 'Clinician'}</small>
            </span>
            <Avatar name={user.full_name} />
            <button className="btn btn-small" onClick={signOut}>Sign out</button>
          </div>
        </div>
      </header>
      <main>{content}</main>
    </div>
  );
};

export default App;
