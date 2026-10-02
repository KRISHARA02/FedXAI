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

export interface Patient extends Omit<PatientSummary, 'visit_count' | 'last_visit' | 'stage' | 'last_assessed'> {
  consent_ai: number;
  consent_training: number;
  visits: Visit[];
  assessments: Assessment[];
}

export interface Site {
  site_id: string;
  name: string;
  scanner: string;
  is_this_node: boolean;
  connection: string;
  records: number;
  mci_with_follow_up: number;
  missing_value_rate: number;
  dataset: string;
  last_participation: { run_id: string; at: string } | null;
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
}

export interface AuditEntry {
  id: number;
  ts: string;
  actor: string;
  action: string;
  target: string | null;
  detail: Record<string, unknown>;
}

export interface Overview {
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
  patients: number;
  assessments: number;
  feedback: { counts: Record<string, number>; agreement_rate: number | null };
  recent_activity: AuditEntry[];
}
