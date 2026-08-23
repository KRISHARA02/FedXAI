import {
  DatasetStatusResponse,
  HealthResponse,
  ModelStatusResponse,
  ProjectStatusResponse,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';

async function fetchJson<T>(endpoint: string): Promise<T> {
  const url = `${API_BASE_URL}${endpoint}`;
  try {
    const response = await fetch(url);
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
