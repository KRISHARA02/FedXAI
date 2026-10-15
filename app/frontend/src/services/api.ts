import {
  Account,
  ActivationCheck,
  ClinicalReport,
  FederationPolicy,
  GlobalReport,
  LocalChecks,
  SiteReport,
  Assessment,
  AssessmentResult,
  AssessmentSummary,
  AuditEntry,
  FeatureSpec,
  Feedback,
  HospitalPatient,
  ModelVersion,
  Overview,
  Patient,
  PatientSummary,
  Run,
  RemoteCycle,
  RemovedSite,
  ScanPlane,
  VisitScans,
  Site,
  Task,
  User,
  Values,
  Visit,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';
// Only the signed-in user's name and role are kept in the browser, to redraw after a reload. The session
// token lives in an HttpOnly cookie that page scripts cannot read (security register SEC-09).
const USER_KEY = 'fedxai_user';
try { localStorage.removeItem('fedxai_session'); } catch { /* earlier versions stored the token here */ }

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
  }
}

interface Session {
  user: User;
}

let onSessionExpired: () => void = () => undefined;

export const session = {
  load(): Session | null {
    try {
      const raw = localStorage.getItem(USER_KEY);
      return raw ? (JSON.parse(raw) as Session) : null;
    } catch {
      return null;
    }
  },
  save(value: Session) {
    localStorage.setItem(USER_KEY, JSON.stringify({ user: value.user }));
  },
  clear() {
    localStorage.removeItem(USER_KEY);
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

async function send(path: string, options: RequestInit = {}): Promise<Response> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    credentials: 'include', // the HttpOnly session cookie
    headers: {
      ...(options.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }), // the browser sets the multipart boundary
      ...(options.headers || {}),
    },
  });
  if (response.status === 401 && session.load()) {
    session.clear();
    onSessionExpired();
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new ApiError(errorMessage(body, response.status), response.status);
  }
  return response;
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const response = await send(path, options);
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
    full_name: string;
    patient_code: string;
    sex: number;
    birth_year: number;
    education_years: number;
  }) => post<Patient>('/patients', body),
  patientDetailsFromScan: (zip: File) => {
    const form = new FormData();
    form.append('file', zip);
    return request<{ full_name: string | null; patient_code: string | null; sex: number | null; birth_year: number | null }>(
      '/patients/details-from-scan', { method: 'POST', body: form });
  },
  hospitalPatients: (search: string) => request<HospitalPatient[]>(`/hospital/patients?search=${encodeURIComponent(search)}`),
  enrollHospitalPatient: (fhirId: string) => post<Patient>(`/hospital/patients/${encodeURIComponent(fhirId)}/enroll`, {}),
  importHospitalResults: (patientId: number) => post<Visit>(`/patients/${patientId}/hospital-import`, {}),
  addVisit: (patientId: number, visit_date: string, values: Values) =>
    post<Visit>(`/patients/${patientId}/visits`, { visit_date, values }),
  updateVisit: (visitId: number, values: Values) =>
    request<Visit>(`/visits/${visitId}`, { method: 'PUT', body: JSON.stringify({ values }) }),

  assessments: (pending = false) => request<AssessmentSummary[]>(`/assessments?pending=${pending}`),
  assess: (visitId: number) => post<Assessment>(`/visits/${visitId}/assessments`),
  whatIf: (visitId: number, values: Values) => post<AssessmentResult>(`/visits/${visitId}/what-if`, { values }),
  feedback: (assessmentId: number, feedback: Feedback, note: string) =>
    post<Assessment>(`/assessments/${assessmentId}/feedback`, { feedback, note }),
  report: (assessmentId: number) => request<string>(`/assessments/${assessmentId}/report`),

  sites: () => request<Site[]>('/consortium/sites'),
  runs: () => request<Run[]>('/consortium/runs'),
  run: (runId: string) => request<Run>(`/consortium/runs/${runId}`),
  scans: (visitId: number) => request<VisitScans>(`/visits/${visitId}/scans`),
  uploadScans: (visitId: number, zip: File) => {
    const form = new FormData();
    form.append('file', zip);
    return request<VisitScans>(`/visits/${visitId}/scans`, { method: 'POST', body: form });
  },
  measureScans: (visitId: number) => post<VisitScans>(`/visits/${visitId}/scans/measure`),
  /** A slice as an object URL (images need the auth header, so plain <img src> cannot fetch them). */
  scanSlice: async (visitId: number, file: string, plane: ScanPlane, index: number) =>
    URL.createObjectURL(await (await send(`/visits/${visitId}/scans/${file}/slice?plane=${plane}&index=${index}`)).blob()),
  remoteCycles: () => request<RemoteCycle[]>('/consortium/remote-cycles'),
  createRemoteCycle: () => post<RemoteCycle>('/consortium/remote-cycles'),
  remotePackage: (cycleId: string) => request<unknown>(`/consortium/remote-cycles/${cycleId}/package`),
  uploadRemoteUpdate: (cycleId: string, file: File) => {
    const form = new FormData();
    form.append('file', file);
    return request<RemoteCycle>(`/consortium/remote-cycles/${cycleId}/updates`, { method: 'POST', body: form });
  },
  runRemoteCycle: (cycleId: string) => post<RemoteCycle>(`/consortium/remote-cycles/${cycleId}/run`),
  removedSites: () => request<RemovedSite[]>('/consortium/sites/removed'),
  addSite: (body: { name: string; location: string; num_patients: number }) => post<RemovedSite>('/consortium/sites', body),
  removeSite: (siteId: string) => request<void>(`/consortium/sites/${siteId}`, { method: 'DELETE' }),
  restoreSite: (siteId: string) => post<void>(`/consortium/sites/${siteId}/restore`),
  site: (siteId: string) => request<Site>(`/consortium/sites/${siteId}`),
  setParticipation: (siteId: string, action: 'participate' | 'skip' | 'pause' | 'resume', reason = '') =>
    post<unknown>(`/consortium/sites/${siteId}/participation`, { action, reason }),
  setAutomation: (siteId: string, enabled: boolean, reason = '') =>
    post<unknown>(`/consortium/sites/${siteId}/automation`, { enabled, reason }),
  runAgentCheck: (siteId: string) => post<LocalChecks>(`/consortium/sites/${siteId}/agent/check`),
  confirmRecordCount: (siteId: string) => post<LocalChecks>(`/consortium/sites/${siteId}/readiness/confirm-records`),
  federationPolicy: () => request<FederationPolicy>('/federation/policy'),
  updatePolicy: (changes: Partial<FederationPolicy['policy']>) =>
    request<FederationPolicy['policy']>('/federation/policy', { method: 'PUT', body: JSON.stringify(changes) }),

  globalReport: () => request<GlobalReport>('/reports/global'),
  siteReport: () => request<SiteReport>('/reports/site'),
  clinicalReport: () => request<ClinicalReport>('/reports/clinical'),

  modelVersions: () => request<ModelVersion[]>('/model-versions'),
  activate: (versionId: string) => post<ModelVersion>(`/model-versions/${versionId}/activate`),
  activationChecks: (versionId: string) => request<ActivationCheck[]>(`/model-versions/${versionId}/activation-checks`),
  revoke: (versionId: string, reason: string) =>
    post<{ revoked: ModelVersion; restored: ModelVersion | null }>(`/model-versions/${versionId}/revoke`, { reason }),
  rollback: (task: Task, reason: string) =>
    post<{ withdrawn: ModelVersion; restored: ModelVersion | null }>(`/model-versions/rollback/${task}`, { reason }),

  accounts: () => request<{ hospitals: Record<string, string>; accounts: Account[] }>('/users'),
  createAccount: (body: { email: string; full_name: string; password: string; role: Account['role']; hospital_id?: string }) =>
    post<Account>('/users', body),
  changeAccount: (id: number, changes: { active?: boolean; password?: string }) =>
    request<Account>(`/users/${id}`, { method: 'PATCH', body: JSON.stringify(changes) }),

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
