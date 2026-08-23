import { ExplainabilityRequest, ExplainabilityResponse } from '../types';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options);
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
};
