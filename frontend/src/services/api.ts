import {
  DatasetStatusResponse,
  HealthResponse,
  ModelStatusResponse,
  ProjectStatusResponse,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';
const DEFAULT_TOKEN = import.meta.env.VITE_API_TOKEN || 'fedxai_demo_key_2026';

function getAuthHeaders(): Record<string, string> {
  const token = localStorage.getItem('fedxai_auth_token') || DEFAULT_TOKEN;
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function fetchJson<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${endpoint}`;
  const headers = {
    ...getAuthHeaders(),
    ...(options?.headers || {}),
  };

  try {
    const response = await fetch(url, { ...options, headers });
    if (!response.ok) {
      throw new Error(`HTTP error! Status: ${response.status} (${response.statusText})`);
    }
    return (await response.json()) as T;
  } catch (error) {
    console.error(`API Fetch Error [${endpoint}]:`, error);
    throw error;
  }
}


export const apiService = {
  getHealth: () => fetchJson<HealthResponse>('/health'),
  getModels: () => fetchJson<ModelStatusResponse>('/models'),
  getDatasets: () => fetchJson<DatasetStatusResponse>('/datasets'),
  getStatus: () => fetchJson<ProjectStatusResponse>('/status'),
};
