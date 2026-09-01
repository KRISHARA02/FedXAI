import { ExplainabilityRequest, ExplainabilityResponse } from '../types';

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


export const explainabilityService = {
  getAvailableCheckpoints: (): Promise<Array<{ id: string; label: string; path: string; filename: string }>> => {
    return fetchJson<Array<{ id: string; label: string; path: string; filename: string }>>(
      `${API_BASE_URL}/explainability/checkpoints`
    );
  },

  generateExplanation: (payload: ExplainabilityRequest): Promise<ExplainabilityResponse> => {
    return fetchJson<ExplainabilityResponse>(`${API_BASE_URL}/explainability/explain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  diagnosePatient: (payload: import('../types').PatientDiagnosisRequest): Promise<ExplainabilityResponse> => {
    return fetchJson<ExplainabilityResponse>(`${API_BASE_URL}/explainability/diagnose`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  diagnoseWithFileUpload: (formData: FormData): Promise<ExplainabilityResponse> => {
    const headers = getAuthHeaders();
    // Do not set Content-Type for FormData so browser sets boundary automatically
    return fetch(`${API_BASE_URL}/explainability/diagnose-file`, {
      method: 'POST',
      headers,
      body: formData,
    }).then(async (res) => {
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(`Upload diagnostic failed: ${errText || res.statusText}`);
      }
      return (await res.json()) as ExplainabilityResponse;
    });
  },
};


