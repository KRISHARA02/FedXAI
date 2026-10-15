import React, { useEffect, useState } from 'react';
import { Activity, Boxes, Brain, ClipboardCheck, Cpu, FileText, Home, Network, Server, UserCog, Users } from 'lucide-react';
import { api, session } from './services/api';
import { Role, User } from './types';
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
import { AccountsPage } from './pages/Accounts';
import { Avatar } from './components/Clinical';

export type Page = 'overview' | 'patients' | 'assessments' | 'training' | 'general' | 'sites' | 'models' | 'reports' | 'accounts';

const ADMIN_NAV: Array<{ id: Page; label: string; icon: React.ReactNode }> = [
  { id: 'overview', label: 'Overview', icon: <Activity size={15} /> },
  { id: 'training', label: 'Federated training', icon: <Network size={15} /> },
  { id: 'general', label: 'General model training', icon: <Cpu size={15} /> },
  { id: 'sites', label: 'Sites', icon: <Server size={15} /> },
  { id: 'accounts', label: 'Platform access', icon: <UserCog size={15} /> },
  { id: 'models', label: 'Model versions', icon: <Boxes size={15} /> },
  { id: 'reports', label: 'Reports', icon: <FileText size={15} /> },
];

// A hospital administrator operates one hospital: its Site Agent and participation, its model deployment
// and its reports. Training, activation and the other hospitals stay with the super administrator.
const HOSPITAL_ADMIN_NAV: typeof ADMIN_NAV = [
  { id: 'sites', label: 'Hospital operations', icon: <Server size={15} /> },
  { id: 'accounts', label: 'Doctors', icon: <UserCog size={15} /> },
  { id: 'models', label: 'Model versions', icon: <Boxes size={15} /> },
  { id: 'reports', label: 'Reports', icon: <FileText size={15} /> },
];

const hospitalLabel = (id: string) => `Hospital ${id.split('_').pop()?.toUpperCase()}`;

const ROLE_LABELS: Record<Role, string> = {
  SUPER_ADMIN: 'Super administrator',
  HOSPITAL_ADMIN: 'Hospital administrator',
  CLINICIAN: 'Clinician',
};

// Clinicians see the clinical workflow only; sites, training, model versions and the audit log stay with administrators.
const CLINICIAN_NAV: typeof ADMIN_NAV = [
  { id: 'overview', label: 'Overview', icon: <Home size={15} /> },
  { id: 'patients', label: 'Patients', icon: <Users size={15} /> },
  { id: 'assessments', label: 'Assessments', icon: <ClipboardCheck size={15} /> },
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
    return <Login onSignedIn={(u) => { setUser(u); navigate(u.role === 'HOSPITAL_ADMIN' ? 'sites' : 'overview'); }} />;
  }

  // The backend enforces every permission; the menus only offer what the role can use.
  const isAdmin = user.role === 'SUPER_ADMIN';
  const isHospitalAdmin = user.role === 'HOSPITAL_ADMIN';
  const openPatient = (id: number) => { setPage('patients'); setPatientId(id); };
  let content: React.ReactNode;
  if (isHospitalAdmin) {
    content = page === 'models' ? <ModelVersionsPage isAdmin={false} user={user} />
      : page === 'reports' ? <ReportsPage user={user} />
      : page === 'accounts' ? <AccountsPage user={user} />
      : <SitesPage isAdmin={false} user={user} />;
  } else if (page === 'patients' && patientId !== null && !isAdmin) {
    content = <PatientWorkspace patientId={patientId} onBack={() => setPatientId(null)} />;
  } else if (page === 'patients' && !isAdmin) {
    content = <PatientsPage onOpen={setPatientId} />;
  } else if (page === 'assessments' && !isAdmin) {
    content = <AssessmentsPage key={page} mode={page} onOpenPatient={openPatient} />;
  } else if (page === 'reports' && !isAdmin) {
    content = <ReportsPage user={user} onOpenPatient={openPatient} />;
  } else if (page === 'overview' && !isAdmin) {
    content = <ClinicianOverview user={user} onNavigate={navigate} onOpenPatient={openPatient} />;
  } else if (page === 'training' && isAdmin) {
    content = <TrainingPage isAdmin={isAdmin} onOpenVersions={() => navigate('models')} />;
  } else if (page === 'general' && isAdmin) {
    content = <GeneralModelPage onNavigate={navigate} />;
  } else if (page === 'sites' && isAdmin) {
    content = <SitesPage isAdmin={isAdmin} user={user} />;
  } else if (page === 'accounts' && isAdmin) {
    content = <AccountsPage user={user} />;
  } else if (page === 'models' && isAdmin) {
    content = <ModelVersionsPage isAdmin={isAdmin} user={user} />;
  } else if (page === 'reports' && isAdmin) {
    content = <ReportsPage user={user} />;
  } else if (isAdmin) {
    content = <OverviewPage user={user} onNavigate={navigate} />;
  } else {
    content = <ClinicianOverview user={user} onNavigate={navigate} onOpenPatient={openPatient} />;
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
            {(isAdmin ? ADMIN_NAV : isHospitalAdmin ? HOSPITAL_ADMIN_NAV : CLINICIAN_NAV).map((item) => (
              <button key={item.id} className={page === item.id ? 'active' : ''} onClick={() => navigate(item.id)}>
                {item.icon} {item.label}
              </button>
            ))}
          </nav>
          <div className="user-box">
            <span className="user-name">
              {user.full_name}<small>{ROLE_LABELS[user.role] ?? user.role}{user.hospital_id ? ` · ${hospitalLabel(user.hospital_id)}` : ''}</small>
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
