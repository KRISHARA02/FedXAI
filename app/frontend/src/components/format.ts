import { downloadFile } from '../services/api';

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

/** What each model predicts, in plain words (no sMCI/pMCI shorthand on screen). */
export const TASK_TITLES: Record<string, string> = {
  progression: 'Progression: risk of moving from mild cognitive impairment to dementia within 24 months',
  staging: "Staging: normal cognition, mild cognitive impairment or Alzheimer's dementia (pipeline check)",
};

/** Plain names for the stage codes stored with each visit. */
export const STAGE_LABELS: Record<string, string> = {
  CN: 'Normal cognition',
  MCI: 'Mild cognitive impairment',
  AD: "Alzheimer's dementia",
};
export const TASK_SHORT: Record<string, string> = {
  progression: 'Mild impairment to dementia within 24 months',
  staging: 'Current stage of cognition',
};

export const headlineMetric = (task: string) => (task === 'progression' ? 'pr_auc' : 'balanced_accuracy');

export const ALGORITHM_LABELS: Record<string, string> = {
  scaffold: 'SCAFFOLD',
  fedavg: 'FedAvg',
  fedprox: 'FedProx',
};

export const ACTION_LABELS: Record<string, string> = {
  login: 'Signed in',
  scans_uploaded: 'MRI scans uploaded',
  scans_measured: 'Brain volumes measured',
  login_failed: 'Failed sign-in',
  logout: 'Signed out',
  patient_created: 'Patient registered',
  scan_details_read: 'Patient details read from a scan',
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
  model_rolled_back: 'Model version rolled back',
  remote_cycle_created: 'Team training cycle created',
  remote_package_downloaded: 'Model package downloaded',
  remote_update_received: 'Site update received',
  remote_cycle_completed: 'Team training cycle run',
  demo_accounts_created: 'Demo accounts created',
  demo_patients_created: 'Synthetic demo patients created',
};

const csvCell = (v: unknown) => {
  const s = v === null || v === undefined ? '' : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

/** Save rows (first row = header) as a CSV file in the browser. */
export const downloadCsv = (filename: string, rows: unknown[][]) =>
  downloadFile(filename, rows.map((row) => row.map(csvCell).join(',')).join('\n'), 'text/csv');

/** "3 h 05 min", "12 min", "< 1 min" */
export const duration = (seconds: number | null | undefined) => {
  if (seconds === null || seconds === undefined) return '-';
  const minutes = Math.floor(seconds / 60);
  if (minutes < 1) return '< 1 min';
  const hours = Math.floor(minutes / 60);
  return hours ? `${hours} h ${String(minutes % 60).padStart(2, '0')} min` : `${minutes} min`;
};
