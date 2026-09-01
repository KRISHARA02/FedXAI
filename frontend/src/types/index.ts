export interface HealthResponse {
  status: string;
  environment: string;
  version: string;
}

export interface ModelDetail {
  id: string;
  name: string;
  type: 'mri' | 'clinical' | 'multimodal' | 'federated';
  status: 'ready' | 'not_implemented' | 'training';
  architecture: string;
  feature_dim: number;
  description: string;
}

export interface ModelStatusResponse {
  models: ModelDetail[];
}

export interface DatasetDetail {
  id: string;
  name: string;
  is_mock: boolean;
  num_subjects: number;
  num_samples: number;
  visits: string[];
  mri_shape: number[];
  clinical_features: string[];
  num_classes: number;
  class_names: string[];
}

export interface DatasetStatusResponse {
  datasets: DatasetDetail[];
}

export interface PhaseStatus {
  phase: number;
  name: string;
  status: 'completed' | 'in_progress' | 'planned';
}

export interface ProjectStatusResponse {
  project_name: string;
  current_phase: string;
  phases: PhaseStatus[];
  active_components: Record<string, string>;
}

export interface TrainingStartRequest {
  model: string;
  epochs: number;
  batch_size: number;
  learning_rate: number;
  optimizer?: string;
  scheduler?: string;
  seed?: number;
}

export interface TrainingStartResponse {
  job_id: string;
  status: string;
  message: string;
}

export interface EpochMetrics {
  epoch: number;
  train_loss: number;
  train_acc: number;
  val_loss: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
}

export interface TrainingJobStatusResponse {
  job_id: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  created_at: string;
  started_at?: string;
  completed_at?: string;
  model: string;
  configuration: Record<string, any>;
  current_epoch: number;
  total_epochs: number;
  latest_metrics?: EpochMetrics;
  best_metrics?: EpochMetrics;
  checkpoint_path?: string;
  experiment_dir?: string;
  error_message?: string;
}

export interface CheckpointMetadata {
  job_id: string;
  model: string;
  best_epoch: number;
  best_f1: number;
  best_roc_auc: number;
  checkpoint_path: string;
  file_size_bytes: number;
}

export interface FederatedStartRequest {
  num_clients: number;
  clients_per_round: number;
  num_rounds: number;
  local_epochs: number;
  learning_rate: number;
  algorithm: string;
  partition_strategy: string;
  model: string;
  dp_enabled?: boolean;
  dp_clip_norm?: number;
  dp_noise_multiplier?: number;
  dp_delta?: number;
  fl_mode?: string;
  grpc_port?: number;
  seed?: number;
}

export interface FederatedStartResponse {
  job_id: string;
  status: string;
  message: string;
}

export interface ClientRoundMetrics {
  client_id: string;
  client_name: string;
  num_samples: number;
  status: string;
  metrics: Record<string, number>;
  privacy_meta?: Record<string, any>;
}

export interface FederatedRoundMetrics {
  round: number;
  selected_clients: string[];
  client_updates: ClientRoundMetrics[];
  global_metrics: Record<string, number>;
  privacy_accounting?: Record<string, any>;
  checkpoint_path: string;
}

export interface FederatedJobStatusResponse {
  job_id: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  created_at: string;
  started_at?: string;
  completed_at?: string;
  current_round: number;
  total_rounds: number;
  configuration: Record<string, any>;
  latest_round_metrics?: FederatedRoundMetrics;
  best_global_f1: number;
  privacy_accounting?: Record<string, any>;
  experiment_dir?: string;
  error_message?: string;
}

export interface ExplainabilityRequest {
  checkpoint_path?: string;
  sample_index: number;
}

export interface FeatureContribution {
  feature: string;
  value: number;
  importance: number;
  direction: 'positive' | 'negative';
}

export interface ImagingExplanation {
  method: string;
  target_layer: string;
  slice_images: {
    axial: string;
    sagittal: string;
    coronal: string;
  };
}

export interface ClinicalExplanation {
  method: string;
  features: FeatureContribution[];
}

export interface MultimodalExplanation {
  method: string;
  contributions: {
    mri_percentage: number;
    clinical_percentage: number;
  };
  explanation_note: string;
}

export interface PredictionDetail {
  class_index: number;
  class_name: string;
  confidence: number;
  probabilities: Record<string, number>;
}

export interface ModelDetailInfo {
  checkpoint_path: string;
  model_type: string;
  federated_round: any;
  xai_methods: Record<string, string>;
}

export interface ExplainabilityResponse {
  prediction: PredictionDetail;
  model_info: ModelDetailInfo;
  imaging_explanation: ImagingExplanation;
  clinical_explanation: ClinicalExplanation;
  multimodal_explanation: MultimodalExplanation;
}

export interface PatientDiagnosisRequest {
  checkpoint_path?: string;
  age: number;
  gender: string;
  mmse: number;
  cdr_sb: number;
  adas_cog13: number;
  faq: number;
  apoe4: number;
  mri_source?: string;
  sample_index?: number;
}

export interface UserProfile {
  id: string;
  name: string;
  email: string;
  role: 'ADMIN' | 'RESEARCHER' | 'CLIENT' | 'ANONYMOUS';
  title: string;
  organization: string;
  avatarUrl?: string;
  token: string;
}

