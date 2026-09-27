export const fmt = (value: number | null | undefined, digits = 3) =>
  value === null || value === undefined || Number.isNaN(value) ? '-' : value.toFixed(digits);

export const pct = (value: number | null | undefined, digits = 0) =>
  value === null || value === undefined ? '-' : `${(value * 100).toFixed(digits)}%`;

export const date = (iso: string | null | undefined) =>
  iso ? new Date(iso).toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' }) : '-';

export const dateTime = (iso: string | null | undefined) =>
  iso ? new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }) : '-';

export const ageAt = (birthYear: number, isoDate: string) => new Date(isoDate).getFullYear() - birthYear;

export const sexLabel = (sex: number) => (sex === 1 ? 'Male' : 'Female');

export const METRIC_LABELS: Record<string, string> = {
  pr_auc: 'PR-AUC',
  recall_at_spec70: 'Recall @ spec. 0.70',
  balanced_accuracy: 'Balanced accuracy',
  macro_f1: 'Macro F1',
  roc_auc: 'ROC-AUC',
};

export const headlineMetric = (task: string) => (task === 'progression' ? 'pr_auc' : 'balanced_accuracy');

export const ALGORITHM_LABELS: Record<string, string> = {
  scaffold: 'SCAFFOLD',
  fedavg: 'FedAvg',
  fedprox: 'FedProx',
};

export const ACTION_LABELS: Record<string, string> = {
  login: 'Signed in',
  login_failed: 'Failed sign-in',
  logout: 'Signed out',
  patient_created: 'Patient registered',
  patient_viewed: 'Patient record opened',
  visit_created: 'Visit recorded',
  visit_updated: 'Visit values corrected',
  assessment_created: 'Assessment run',
  assessment_feedback: 'Clinician feedback recorded',
  report_exported: 'Report exported',
  training_started: 'Federated training started',
  training_completed: 'Federated training finished',
  training_cancelled: 'Federated training stopped',
  training_failed: 'Federated training failed',
  training_stop_requested: 'Stop requested',
  egress_blocked: 'Outbound payload blocked',
  model_activated: 'Model version activated',
  demo_accounts_created: 'Demo accounts created',
  demo_patients_created: 'Synthetic demo patients created',
};
