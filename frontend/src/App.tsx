import React, { useEffect, useState } from 'react';
import { Navbar, TabType } from './components/Navbar';
import { Dashboard } from './pages/Dashboard';
import { Diagnosis } from './pages/Diagnosis';
import { Datasets } from './pages/Datasets';
import { Models } from './pages/Models';
import { Training } from './pages/Training';
import { Federated } from './pages/Federated';
import { Explainability } from './pages/Explainability';
import { Experiments } from './pages/Experiments';
import { Login } from './pages/Login';
import { apiService } from './services/api';
import { authService } from './services/authService';
import { UserProfile } from './types';

export const App: React.FC = () => {
  const [currentUser, setCurrentUser] = useState<UserProfile | null>(() => {
    return authService.getCurrentUser();
  });
  const [activeTab, setActiveTab] = useState<TabType>('dashboard');
  const [backendHealth, setBackendHealth] = useState<boolean | null>(null);

  useEffect(() => {
    apiService
      .getHealth()
      .then(() => setBackendHealth(true))
      .catch(() => setBackendHealth(false));
  }, []);

  const handleLogout = () => {
    authService.logout();
    setCurrentUser(null);
  };

  const handleLoginSuccess = (user: UserProfile) => {
    setCurrentUser(user);
    setActiveTab('dashboard');
  };

  if (!currentUser) {
    return <Login onLoginSuccess={handleLoginSuccess} />;
  }

  const renderTabContent = () => {
    switch (activeTab) {
      case 'dashboard':
        return <Dashboard onNavigateTab={(tab) => setActiveTab(tab as TabType)} />;
      case 'diagnosis':
        return <Diagnosis />;
      case 'explainability':
        return <Explainability />;
      case 'federated':
        return <Federated />;
      case 'training':
        return <Training />;
      case 'datasets':
        return <Datasets />;
      case 'models':
        return <Models />;
      case 'experiments':
        return <Experiments />;
      default:
        return <Dashboard onNavigateTab={(tab) => setActiveTab(tab as TabType)} />;
    }
  };

  return (
    <div style={{ minHeight: '100vh', backgroundColor: '#0f172a', color: '#f8fafc', fontFamily: 'system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen, Ubuntu, Cantarell, sans-serif' }}>
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        backendHealth={backendHealth}
        currentUser={currentUser}
        onLogout={handleLogout}
      />
      <main>{renderTabContent()}</main>
    </div>
  );
};

export default App;
