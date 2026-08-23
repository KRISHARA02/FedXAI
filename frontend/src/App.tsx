import React, { useEffect, useState } from 'react';
import { Navbar, TabType } from './components/Navbar';
import { Dashboard } from './pages/Dashboard';
import { Datasets } from './pages/Datasets';
import { Models } from './pages/Models';
import { Training } from './pages/Training';
import { Federated } from './pages/Federated';
import { Explainability } from './pages/Explainability';
import { Experiments } from './pages/Experiments';
import { apiService } from './services/api';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabType>('dashboard');
  const [backendHealth, setBackendHealth] = useState<boolean | null>(null);

  useEffect(() => {
    apiService
      .getHealth()
      .then(() => setBackendHealth(true))
      .catch(() => setBackendHealth(false));
  }, []);

  const renderTabContent = () => {
    switch (activeTab) {
      case 'dashboard':
        return <Dashboard />;
      case 'datasets':
        return <Datasets />;
      case 'models':
        return <Models />;
      case 'training':
        return <Training />;
      case 'federated':
        return <Federated />;
      case 'explainability':
        return <Explainability />;
      case 'experiments':
        return <Experiments />;
      default:
        return <Dashboard />;
    }
  };

  return (
    <div style={{ minHeight: '100vh', backgroundColor: '#0f172a', color: '#f8fafc' }}>
      <Navbar activeTab={activeTab} setActiveTab={setActiveTab} backendHealth={backendHealth} />
      <main>{renderTabContent()}</main>
    </div>
  );
};

export default App;
