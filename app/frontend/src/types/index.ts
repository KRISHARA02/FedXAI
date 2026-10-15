export type Role = 'SUPER_ADMIN' | 'HOSPITAL_ADMIN' | 'CLINICIAN';
export type Stage = 'CN' | 'MCI' | 'AD';
export type Feedback = 'agree' | 'uncertain' | 'disagree';
export type Task = 'unified' | 'progression' | 'staging';

export interface User {
  id: number;
  username: string;
  full_name: string;
  role: Role;
  /** null for the super administrator, who belongs to no hospital. */
  hospital_id: string | null;
  /** Permissions granted by the role (backend.core.permissions); the backend enforces them. */
  permissions: string[];
}

/** A person with access to the platform (backend/api/routes/users.py). Passwords are never returned. */
export interface Account {
  id: number;
  email: string;
  full_name: string;
  role: Exclude<Role, 'SUPER_ADMIN'>;
  hospital_id: string;
  hospital_name: string;
  active: boolean;
  created_at: string;
  created_by: string | null;
  last_sign_in: string | null;
}

export interface FeatureSpec {
  name: string;
  label: string;
  unit: string;
  group: string;
  low: number;
  high: number;
  required: boolean;
  per_visit: boolean;
}

export type Values = Record<string, number | null>;

export interface PatientSummary {
  id: number;
  patient_code: string;
  full_name: string | null;
  sex: number;
  birth_year: number;
  education_years: number;
  visit_count: number;
  last_visit: string | null;
  stage: Stage | null;
  last_assessed: string | null;
}

export interface Visit {
  id: number;
  patient_id: number;
  visit_date: string;
  values: Values;
  created_by: string;
  updated_at: string | null;
  /** vitals imported from the hospital (not model inputs) */
  vitals: Record<string, number>;
  /** where and when each imported measurement was taken */
  provenance: Record<string, { source: string; date: string }>;
}

/** A patient in the hospital's register (FHIR), before or after being added to this node's log. */
export interface HospitalPatient {
  fhir_id: string;
  mrn: string;
  name: string;
  sex: number;
  birth_year: number | null;
  education_years: number | null;
  patient_id: number | null;
}

export interface ProgressAlert {
  visit_id: number;
  visit_date: string;
  message: string;
}

export interface Contribution {
  feature: string;
  label: string;
  value: number | null;
  display_value: string;
  unit: string;
  contribution: number;
}

export interface TaskResult {
  task: Task;
  task_title: string;
  model_version: string;
  model_sha256: string;
  headline: string;
  category: string;
  risk: number | null;
  /** unified network only: risk of dementia within 12 months */
  risk_12m?: number | null;
  decision_threshold: number | null;
  confidence: number;
  probabilities: Record<string, number>;
  baseline: number;
  contributions: Contribution[];
  summary: string;
  missing: string[];
}

export interface AssessmentResult {
  results: Partial<Record<Task, TaskResult>>;
  notes: string[];
  latency_ms: number;
  advisory: string;
  what_if?: boolean;
}

export interface Assessment {
  id: number;
  visit_id: number;
  created_at: string;
  created_by: string;
  result: AssessmentResult;
  feedback: Feedback | null;
  feedback_note: string | null;
  feedback_by: string | null;
  feedback_at: string | null;
}

/** One row of an assessment list: the patient and the headline result only. */
export interface AssessmentSummary {
  id: number;
  patient_id: number;
  visit_id: number;
  created_at: string;
  created_by: string;
  patient_code: string;
  full_name: string | null;
  sex: number;
  birth_year: number;
  education_years: number;
  task: Task | null;
  risk: number | null;
  category: string | null;
  headline: string | null;
  model_version: string | null;
  feedback: Feedback | null;
  feedback_by: string | null;
}

export interface Patient extends Omit<PatientSummary, 'visit_count' | 'last_visit' | 'stage' | 'last_assessed'> {
  visits: Visit[];
  assessments: Assessment[];
  hospital_ref: string | null;
  alerts: ProgressAlert[];
}

export interface Site {
  site_id: string;
  name: string;
  location: string;
  scanner: string;
  is_this_node: boolean;
  connection: string;
  records: number;
  mci_with_follow_up: number;
  missing_value_rate: number;
  dataset: string;
  last_participation: { run_id: string; at: string } | null;
  /** Operational fields: present for administrators. */
  code?: string;
  status?: 'active' | 'disabled';
  participation?: 'ACTIVE' | 'PAUSED';
  skip_next_round?: { reason: string; at: string; by: string } | null;
  automation_enabled?: boolean;
  last_training?: string | null;
  last_successful_training?: string | null;
  agent?: AgentStatus;
  /** The Site Agent's detailed local checks: only for the hospital's own administrator. */
  local_checks?: LocalChecks | null;
}

export interface Heartbeat {
  site_id: string;
  agent_id: string;
  agent_version: string;
  online: boolean;
  current_model_version: Partial<Record<Task, string | null>>;
  last_training_time: string | null;
  last_successful_training: string | null;
  data_readiness_status: 'ready' | 'warning' | 'blocked' | 'unknown';
  readiness_issues: string[];
  drift_status: 'ok' | 'alert' | 'no_baseline' | 'unknown';
  drift_signals: string[];
  drift_features: string[];
  automation_enabled: boolean;
  timestamp: string;
}

export interface AgentStatus {
  state: 'online' | 'stale' | 'never_reported';
  last_heartbeat: string | null;
  via?: 'in-process' | 'api';
  heartbeat: Heartbeat | null;
}

export interface ReadinessCheck { check: string; passed: boolean; blocking: boolean; detail: string }

export interface LocalChecks {
  site_id: string;
  readiness: {
    status: 'ready' | 'warning' | 'blocked';
    issues: string[];
    checks: ReadinessCheck[];
    record_count: number | null;
    labelled: number | null;
    checked_at: string;
  };
  drift: {
    status: 'ok' | 'alert' | 'no_baseline' | 'unknown';
    signals: Array<{ signal: string; feature: string | null; value: number }>;
    checked_at: string;
  };
}

export interface FederationPolicy {
  policy: { max_epsilon: number; gate_tolerance: number; auto_activate_scheduled: boolean };
  platform_limits: { max_epsilon: number; gate_tolerance: number };
  site_agent: Record<string, number>;
}

export type ScanPlane = 'axial' | 'coronal' | 'sagittal';

export interface Scan {
  kind: 't1' | 'flair' | 't2star' | 'pd_t2';
  label: string;
  file: string;
  series_description: string;
  echo: number | null;
  shape: number[];
  voxel_mm: number[];
  manufacturer: string | null;
  field_strength_t: number | null;
  warnings: string[];
  slices: Record<ScanPlane, number>;
}

export type VolumeName = 'hippocampus' | 'entorhinal' | 'ventricles' | 'whole_brain' | 'icv';

export interface Measurement {
  status: 'running' | 'done' | 'failed';
  started_at: string;
  finished_at?: string;
  by: string;
  volumes?: Record<VolumeName, number>;
  raw_volumes?: Record<VolumeName, number>;
  calibrated?: boolean;
  calibration_fitted_at?: string | null;
  error?: string;
}

export interface VisitScans {
  visit_id: number;
  uploaded_at?: string;
  uploaded_by?: string;
  scans: Scan[];
  measurement?: Measurement;
  /** Cognitively normal people of this node's cohort, same sex and similar age (mm³). */
  normal_ranges?: {
    age: number;
    sex: number;
    age_window: number | null;
    volumes: Partial<Record<VolumeName, { low: number; median: number; high: number; n: number }>>;
  };
}

/** A training cycle run with real sites that exchange files with this node. */
export interface RemoteCycle {
  cycle_id: string;
  created_at: string;
  created_by: string;
  base_version: string;
  status: 'collecting' | 'completed';
  training: { local_epochs: number; batch_size: number; learning_rate: number; dp_enabled: boolean; noise_multiplier: number; clip_norm: number };
  updates: Record<string, {
    received_at: string; received_by: string; trained_at: string | null; num_samples: number; epsilon: number | null;
    train_loss: number | null; before: number | null; after: number | null; test_patients: number | null;
  }>;
  result: null | {
    model_version: string;
    model_status: 'released' | 'rejected';
    gate: Gate;
    hub: { before: Record<string, number>; after: Record<string, number> };
  };
  completed_at?: string;
}

export interface RemovedSite {
  site_id: string;
  name: string;
  location: string;
}

export interface RunConfig {
  task: Task;
  algorithm: 'scaffold' | 'fedavg' | 'fedprox' | 'fedprox_scaffold' | 'adaptive';
  site_ids: string[];
  rounds: number;
  local_epochs: number;
  batch_size: number;
  learning_rate: number;
  dp_enabled: boolean;
  noise_multiplier: number;
  clip_norm: number;
  seed?: number;
}

export interface SiteRoundMetrics {
  site_id: string;
  num_samples: number;
  train_loss: number;
  [metric: string]: number | string;
}

export interface RoundInfo {
  round: number;
  sites: SiteRoundMetrics[];
  consortium: Record<string, number | null>;
}

export interface GateCheck {
  check: string;
  passed: boolean;
  detail: string;
}

export interface Gate {
  passed: boolean;
  checks: GateCheck[];
  compared_with: string | null;
}

export interface Run {
  run_id: string;
  status: 'running' | 'completed' | 'failed' | 'cancelled';
  config: RunConfig & { delta: number; gate_tolerance: number; max_epsilon: number };
  started_by: string;
  trigger?: 'manual' | 'scheduled';
  auto_activated?: boolean;
  started_at: string;
  finished_at: string | null;
  current_round: number;
  rounds: RoundInfo[];
  error: string | null;
  sites?: Record<string, Record<string, number | null>>;
  consortium?: Record<string, number | null>;
  decision_threshold?: number;
  calibration?: { method: 'platt' | 'temperature'; params: number[] } | null;
  fairness?: {
    recall_by_group: Record<string, number | null>;
    positives_by_group: Record<string, number>;
    education_recall_gap: number | null;
  } | null;
  gate?: Gate;
  egress?: Record<string, { payloads_sent: number; blocked: number }>;
  model_version?: string;
  model_status?: 'released' | 'rejected';
}

export interface ModelVersion {
  version_id: string;
  task: Task;
  version: number;
  sha256: string;
  created_at: string;
  status: 'released' | 'rejected';
  gate: Gate;
  metrics: {
    consortium: Record<string, number | null>;
    sites: Record<string, Record<string, number | null>>;
  };
  training: RunConfig;
  active: boolean;
  activated_at: string | null;
  activated_by: string | null;
  /** The version that was active before this one was activated. */
  replaced?: string;
  /** Set when a rollback withdrew this version; it is never restored automatically. */
  withdrawn?: boolean;
  withdrawn_at?: string;
  withdrawn_by?: string;
  withdrawn_reason?: string;
  /** Set when this version was reactivated by rolling back the named version. */
  restored_from?: string;
  /** Lifecycle as reported by the federation. */
  lifecycle?: 'ACTIVE' | 'RELEASED' | 'REJECTED' | 'WITHDRAWN' | 'REVOKED';
  revoked?: boolean;
  revoked_at?: string;
  revoked_by?: string;
  revoked_reason?: string;
  signature_status?: 'verified' | 'verified_shared_key' | 'invalid' | 'missing_file' | 'key_unavailable';
  key_id?: string;
  /** Per hospital: did its held-out result stay within the release-gate tolerance? (own hospital only for hospital administrators) */
  hospital_validation?: Record<string, { status: 'passed' | 'failed' | 'baseline'; detail: string }>;
  /** Hospital administrator view: whether their hospital took part in training this version. */
  participated?: boolean;
}

export interface ActivationCheck { check: string; passed: boolean; detail: string }

export interface AuditEntry {
  id: number;
  ts: string;
  actor: string;
  action: string;
  target: string | null;
  detail: Record<string, unknown>;
}

export interface SessionActivity {
  username: string;
  full_name: string;
  role: Role;
  signed_in_at: string;
  last_active_at: string;
  signed_out_at: string | null;
  state: 'online' | 'idle' | 'signed out' | 'expired';
  duration_s: number;
  actions: Array<{ ts: string; action: string; target: string | null }>;
}

export interface HospitalActivity {
  site_id: string;
  name: string;
  location: string;
  is_this_node: boolean;
  cycles: number;
  last_trained_at: string | null;
  last_run: string | null;
  task: Task | null;
  metric: string;
  score: number | null;
  signed_in_now: number | null;
  time_signed_in_s: number | null;
}

export interface Overview {
  sessions?: SessionActivity[];
  automatic_activity?: AuditEntry[];
  hospitals?: HospitalActivity[];
  node: { site_id: string; name: string };
  sites: number;
  active_models: Record<Task, ModelVersion | null>;
  pending_versions: string[];
  latest_run: {
    run_id: string;
    status: Run['status'];
    current_round: number;
    rounds_total: number;
    algorithm: string;
    task: Task;
    sites: string[];
    started_at: string;
    finished_at: string | null;
    consortium?: Record<string, number | null>;
    model_version?: string;
    model_status?: string;
  } | null;
  schedule: Array<{ task: Task; last_run: string | null; last_trained_at: string | null; next_due_at: string | null; interval_days: number }>;
  recent_runs: RunSummary[];
  patients: number;
  assessments: number;
  assessment_counts: { today: number; pending_review: number };
  recent_assessments: AssessmentSummary[];
  feedback: { counts: Record<string, number>; agreement_rate: number | null };
  recent_activity: AuditEntry[];
}

export interface RunSummary {
  run_id: string;
  status: Run['status'];
  task: Task;
  algorithm: string;
  trigger: 'manual' | 'scheduled';
  current_round: number;
  rounds_total: number;
  started_at: string;
  finished_at: string | null;
  sites: Array<{ site_id: string; name: string; location: string }>;
  metric: string;
  score: number | null;
  model_version: string | null;
  model_status: 'released' | 'rejected' | null;
  auto_activated: boolean;
}

export interface RunLine {
  run_id: string;
  task: Task;
  status: string;
  trigger: string;
  started_at: string;
  finished_at: string | null;
  metric: string;
  consortium_score: number | null;
  model_version: string | null;
  model_status: string | null;
  gate_passed: boolean | null;
  dp_enabled: boolean;
  participation: Record<string, string>;
  max_epsilon?: number | null;
  site_scores?: Record<string, number | null>;
  site_score?: number | null;
  site_epsilon?: number | null;
  site_local_only?: number | null;
  site_validation?: boolean | null;
}

export interface HospitalLine {
  site_id: string;
  name: string;
  location: string;
  participation: 'ACTIVE' | 'PAUSED';
  skip_next_round: boolean;
  automation_enabled: boolean;
  last_successful_training: string | null;
  agent_state: AgentStatus['state'];
  last_heartbeat: string | null;
  data_readiness: string;
  readiness_issues: string[];
  drift: string;
  drift_features: string[];
}

export interface GlobalReport {
  generated_at: string;
  policy: FederationPolicy['policy'];
  hospitals: HospitalLine[];
  disabled_hospitals: RemovedSite[];
  training: { total: number; last_30_days: number; by_status: Record<string, number>; by_trigger: Record<string, number>; recent: RunLine[] };
  performance: Record<Task, RunLine | null>;
  release_gate: { passed: number; failed: number };
  lifecycle: { by_stage: Record<string, number>; active: Record<Task, string | null>; revocations: number };
  drift_alerts: AuditEntry[];
  security_events: { counts_30_days: Record<string, number>; recent: AuditEntry[]; payloads_blocked_in_training: number };
  audit_summary: { counts_30_days: Record<string, number>; chain: { intact: boolean; entries: number; first_broken_id: number | null } };
}

export interface SiteReport {
  generated_at: string;
  hospital: HospitalLine | { site_id: string; disabled: true };
  local_checks: LocalChecks | null;
  training: RunLine[];
  deployment: {
    active: Record<Task, string | null>;
    versions: Array<{ version_id: string; task: Task; active: boolean; status: string; withdrawn: boolean; revoked: boolean;
      site_score: number | null; site_epsilon: number | null; metric: string; created_at: string }>;
  };
  agent_activity: AuditEntry[];
  audit: AuditEntry[];
}

export interface ClinicalReport {
  generated_at: string;
  node: string;
  models: Array<{ task: Task; title: string; active: null | {
    version_id: string; created_at: string; activated_at: string | null; hospitals: number;
    metrics: Record<string, number | null>; restored_from: string | null; differential_privacy: boolean } }>;
  limitations: string[];
  explanations: string;
}
