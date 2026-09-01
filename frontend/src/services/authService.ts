import { UserProfile } from '../types';

export const DEMO_USERS: UserProfile[] = [
  {
    id: 'user_dr_chen',
    name: 'Dr. Sarah Chen, MD, PhD',
    email: 'sarah.chen@mayoclinic.org',
    role: 'RESEARCHER',
    title: 'Chief Neurologist & Research Investigator',
    organization: 'Mayo Clinic - Federated Node #01',
    token: 'fedxai_demo_key_2026',
  },
  {
    id: 'user_admin',
    name: 'Alexandre Mercer',
    email: 'admin@fedxai.global',
    role: 'ADMIN',
    title: 'Lead System Architect & Privacy Auditor',
    organization: 'FedXAI Global Central Hub',
    token: 'fedxai_admin_token_sec99',
  },
  {
    id: 'user_node_jh',
    name: 'Dr. Marcus Vance',
    email: 'marcus.vance@hopkinsmedicine.org',
    role: 'CLIENT',
    title: 'Clinical Data Engineer',
    organization: 'Johns Hopkins Medical Node #02',
    token: 'token_hosp_b_32a4',
  },
];

const STORAGE_KEY = 'fedxai_active_user';

export const authService = {
  getCurrentUser: (): UserProfile => {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) {
      try {
        return JSON.parse(saved);
      } catch (e) {
        // Fallback to default
      }
    }
    return DEMO_USERS[0];
  },

  setCurrentUser: (user: UserProfile): void => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(user));
    localStorage.setItem('fedxai_auth_token', user.token);
  },

  loginAs: (userId: string): UserProfile => {
    const user = DEMO_USERS.find((u) => u.id === userId) || DEMO_USERS[0];
    authService.setCurrentUser(user);
    return user;
  },

  logout: (): void => {
    localStorage.removeItem(STORAGE_KEY);
    localStorage.removeItem('fedxai_auth_token');
  },
};
