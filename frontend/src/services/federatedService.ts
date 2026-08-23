import {
  FederatedJobStatusResponse,
  FederatedRoundMetrics,
  FederatedStartRequest,
  FederatedStartResponse,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options);
  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`HTTP error! Status: ${response.status} (${errorText || response.statusText})`);
  }
  return (await response.json()) as T;
}

export const federatedService = {
  startSimulation: (payload: FederatedStartRequest): Promise<FederatedStartResponse> => {
    return fetchJson<FederatedStartResponse>(`${API_BASE_URL}/federated/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  listJobs: (): Promise<FederatedJobStatusResponse[]> => {
    return fetchJson<FederatedJobStatusResponse[]>(`${API_BASE_URL}/federated`);
  },

  getJobStatus: (jobId: string): Promise<FederatedJobStatusResponse> => {
    return fetchJson<FederatedJobStatusResponse>(`${API_BASE_URL}/federated/${jobId}`);
  },

  getJobRounds: (jobId: string): Promise<FederatedRoundMetrics[]> => {
    return fetchJson<FederatedRoundMetrics[]>(`${API_BASE_URL}/federated/${jobId}/rounds`);
  },

  stopJob: (jobId: string): Promise<{ job_id: string; message: string }> => {
    return fetchJson<{ job_id: string; message: string }>(`${API_BASE_URL}/federated/${jobId}/stop`, {
      method: 'POST',
    });
  },
};
