import {
  Assessment,
  AssessmentResult,
  AuditEntry,
  FeatureSpec,
  Feedback,
  ModelVersion,
  Overview,
  Patient,
  PatientSummary,
  Run,
  RunConfig,
  Site,
  Stage,
  User,
  Values,
  Visit,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';
const SESSION_KEY = 'fedxai_session';

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
  }
}

interface Session {
  token: string;
  user: User;
}

let onSessionExpired: () => void = () => undefined;

export const session = {
  load(): Session | null {
    try {
      const raw = localStorage.getItem(SESSION_KEY);
      return raw ? (JSON.parse(raw) as Session) : null;
    } catch {
      return null;
    }
  },
  save(value: Session) {
    localStorage.setItem(SESSION_KEY, JSON.stringify(value));
  },
  clear() {
    localStorage.removeItem(SESSION_KEY);
  },
  onExpired(callback: () => void) {
    onSessionExpired = callback;
  },
};

function errorMessage(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown })?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail.map((d: { loc?: string[]; msg?: string }) => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join('; ');
  }
  return `Request failed (${status})`;
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = session.load()?.token;
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(options.headers || {}),
    },
  });
  if (response.status === 401 && token) {
    session.clear();
    onSessionExpired();
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new ApiError(errorMessage(body, response.status), response.status);
  }
  const type = response.headers.get('content-type') || '';
  return (type.includes('application/json') ? response.json() : response.text()) as Promise<T>;
}

const post = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: 'POST', body: body === undefined ? undefined : JSON.stringify(body) });

export const api = {
  login: (username: string, password: string) => post<Session>('/auth/login', { username, password }),
  logout: () => post<void>('/auth/logout'),

  overview: () => request<Overview>('/overview'),
  features: () => request<FeatureSpec[]>('/features'),

  patients: (search = '') => request<PatientSummary[]>(`/patients?search=${encodeURIComponent(search)}`),
  patient: (id: number) => request<Patient>(`/patients/${id}`),
  createPatient: (body: {
    patient_code: string;
    sex: number;
    birth_year: number;
    education_years: number;
    consent_ai: boolean;
    consent_training: boolean;
  }) => post<Patient>('/patients', body),
  addVisit: (patientId: number, visit_date: string, clinical_stage: Stage, values: Values) =>
    post<Visit>(`/patients/${patientId}/visits`, { visit_date, clinical_stage, values }),
  updateVisit: (visitId: number, clinical_stage: Stage, values: Values) =>
    request<Visit>(`/visits/${visitId}`, { method: 'PUT', body: JSON.stringify({ clinical_stage, values }) }),

  assess: (visitId: number) => post<Assessment>(`/visits/${visitId}/assessments`),
  whatIf: (visitId: number, values: Values) => post<AssessmentResult>(`/visits/${visitId}/what-if`, { values }),
  feedback: (assessmentId: number, feedback: Feedback, note: string) =>
    post<Assessment>(`/assessments/${assessmentId}/feedback`, { feedback, note }),
  report: (assessmentId: number) => request<string>(`/assessments/${assessmentId}/report`),

  sites: () => request<Site[]>('/consortium/sites'),
  runs: () => request<Run[]>('/consortium/runs'),
  run: (runId: string) => request<Run>(`/consortium/runs/${runId}`),
  startRun: (config: RunConfig) => post<Run>('/consortium/runs', config),
  stopRun: (runId: string) => post<Run>(`/consortium/runs/${runId}/stop`),

  modelVersions: () => request<ModelVersion[]>('/model-versions'),
  activate: (versionId: string) => post<ModelVersion>(`/model-versions/${versionId}/activate`),

  audit: (limit = 200) => request<AuditEntry[]>(`/audit?limit=${limit}`),
  verifyAudit: () => request<{ intact: boolean; entries: number; first_broken_id: number | null }>('/audit/verify'),
};

export function downloadFile(filename: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}
