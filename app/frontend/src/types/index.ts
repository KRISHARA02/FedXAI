export type Role = 'CLINICIAN' | 'ADMIN';
export type Stage = 'CN' | 'MCI' | 'AD';
export type Feedback = 'agree' | 'uncertain' | 'disagree';
export type Task = 'progression' | 'staging';

export interface User {
  id: number;
  username: string;
  full_name: string;
  role: Role;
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
  clinical_stage: Stage;
  values: Values;
  created_by: string;
  updated_at: string | null;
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
  algorithm: 'scaffold' | 'fedavg' | 'fedprox';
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
}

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
  role: 'CLINICIAN' | 'ADMIN';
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
