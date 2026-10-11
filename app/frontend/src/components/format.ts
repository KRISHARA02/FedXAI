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
  fedprox_scaffold: 'FedProx + SCAFFOLD',
  adaptive: 'FedXAI-Adaptive',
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
  model_revoked: 'Model version revoked',
  model_activation_rejected: 'Model activation refused',
  release_gate_passed: 'Release gate passed',
  release_gate_failed: 'Release gate failed',
  hospital_added: 'Hospital added',
  hospital_disabled: 'Hospital disabled',
  hospital_restored: 'Hospital enabled',
  training_skipped: 'Hospital left out of a training round',
  training_blocked: 'Training blocked by data readiness',
  training_participation_skip: 'Hospital will skip the next round',
  training_participation_pause: 'Training participation paused',
  training_participation_resume: 'Training participation resumed',
  training_participation_participate: 'Hospital rejoined training',
  automation_paused: 'Site Agent automation paused',
  automation_resumed: 'Site Agent automation resumed',
  automatic_rollback_paused: 'Automatic rollback held (automation paused)',
  data_readiness_changed: 'Data readiness changed',
  readiness_record_count_confirmed: 'Record count confirmed',
  drift_detected: 'Drift detected',
  drift_cleared: 'Drift cleared',
  agent_identity_rejected: 'Site Agent identity rejected',
  agent_cycle_failed: 'Site Agent cycle failed',
  federation_policy_changed: 'Federation policy changed',
  login_locked: 'Sign-in locked',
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
