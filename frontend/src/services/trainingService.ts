import {
  CheckpointMetadata,
  EpochMetrics,
  TrainingJobStatusResponse,
  TrainingStartRequest,
  TrainingStartResponse,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';
const DEFAULT_TOKEN = import.meta.env.VITE_API_TOKEN || 'fedxai_demo_key_2026';

function getAuthHeaders(): Record<string, string> {
  const token = localStorage.getItem('fedxai_auth_token') || DEFAULT_TOKEN;
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const headers = {
    ...getAuthHeaders(),
    ...(options?.headers || {}),
  };
  const response = await fetch(url, { ...options, headers });
  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`HTTP error! Status: ${response.status} (${errorText || response.statusText})`);
  }
  return (await response.json()) as T;
}


export const trainingService = {
  startTraining: (payload: TrainingStartRequest): Promise<TrainingStartResponse> => {
    return fetchJson<TrainingStartResponse>(`${API_BASE_URL}/training/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  listJobs: (): Promise<TrainingJobStatusResponse[]> => {
    return fetchJson<TrainingJobStatusResponse[]>(`${API_BASE_URL}/training`);
  },

  getJobStatus: (jobId: string): Promise<TrainingJobStatusResponse> => {
    return fetchJson<TrainingJobStatusResponse>(`${API_BASE_URL}/training/${jobId}`);
  },

  cancelJob: (jobId: string): Promise<{ job_id: string; message: string }> => {
    return fetchJson<{ job_id: string; message: string }>(`${API_BASE_URL}/training/${jobId}/cancel`, {
      method: 'POST',
    });
  },

  getJobMetrics: (jobId: string): Promise<EpochMetrics[]> => {
    return fetchJson<EpochMetrics[]>(`${API_BASE_URL}/training/${jobId}/metrics`);
  },

  getJobCheckpoint: (jobId: string): Promise<CheckpointMetadata> => {
    return fetchJson<CheckpointMetadata>(`${API_BASE_URL}/training/${jobId}/checkpoint`);
  },
};
