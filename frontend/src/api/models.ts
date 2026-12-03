const API_BASE_URL = 'http://localhost:8000';

export type DriftStatus =
  | 'insufficient_samples'
  | 'no_drift_detected'
  | 'drift_detected';

export interface FeatureDriftStat {
  feature: string;
  statistic: number;
  p_value: number;
  baseline_mean: number;
  current_mean: number;
  drift_detected: boolean;
}

export interface ModelHealth {
  model_version: number;
  accuracy: number;
  f1_score: number;
  latest_drift_score: number;
  latest_drift_p_value: number;
  latest_feature_drift: Record<string, FeatureDriftStat>;
  drift_status: DriftStatus;
  drift_alpha: number;
  drift_insufficient_data: boolean;
  latest_drift_computed_at: string | null;
  drift_window_size: number;
  drift_min_samples: number;
  trained_at: string;
  training_samples: number;
  feature_count: number;
  retrain_enabled: boolean;
}

export interface PredictionInput {
  tenure_months: number;
  monthly_charges: number;
  total_charges: number;
  support_calls: number;
  payment_delay_days: number;
  contract_type: 0 | 1 | 2;
  usage_growth: number;
  num_services: number;
}

export interface PredictionResult {
  risk_score: number;
  churn_probability: number;
  risk_label: 'high' | 'low';
  threshold: number;
  model_version: number;
  drift_score: number;
  drift_p_value: number;
  feature_drift: Record<string, FeatureDriftStat>;
  drift_status: DriftStatus;
  drift_alpha: number;
  drift_insufficient_data: boolean;
  drift_window_size: number;
}

export interface RetrainResult extends ModelHealth {
  retrained: boolean;
}

async function readErrorDetail(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body?.detail === 'string') {
      return body.detail;
    }
    if (body?.detail && typeof body.detail === 'object' && !Array.isArray(body.detail)) {
      const detail = body.detail;
      if (typeof detail.message === 'string') {
        return detail.message;
      }
      return JSON.stringify(detail);
    }
    if (Array.isArray(body?.detail)) {
      const messages = body.detail
        .map((item: any) => item?.msg || JSON.stringify(item))
        .filter(Boolean);
      if (messages.length > 0) {
        return messages.join('; ');
      }
    }
  } catch {
    // Fall through to the generic status message.
  }
  return `Request failed with status ${response.status}`;
}

export async function fetchModelHealth(): Promise<ModelHealth> {
  const response = await fetch(`${API_BASE_URL}/models/health`);
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return response.json();
}

export async function predictRisk(input: PredictionInput): Promise<PredictionResult> {
  const response = await fetch(`${API_BASE_URL}/models/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(input),
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return response.json();
}

export async function retrainModel(adminToken: string): Promise<RetrainResult> {
  const response = await fetch(`${API_BASE_URL}/models/retrain`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${adminToken}`,
    },
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return response.json();
}

// ---------------------------------------------------------------------------
// Real-data model portfolio types and API client
// ---------------------------------------------------------------------------

export interface ClassificationMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  pr_auc: number;
  confusion_matrix?: number[][];
  true_negatives?: number;
  false_positives?: number;
  false_negatives?: number;
  true_positives?: number;
  support?: { total: number; positive: number; negative: number };
  predicted_positive_rate?: number;
  threshold?: number;
}

export interface CrossValidationMetrics {
  folds: number;
  pr_auc?: { mean: number; std: number; values?: number[] };
  roc_auc?: { mean: number; std: number; values?: number[] };
  f1?: { mean: number; std: number; values?: number[] };
  accuracy?: { mean: number; std: number; values?: number[] };
}

export interface CalibrationReport {
  brier_score: number;
  mean_predicted_probability: number;
  observed_churn_rate: number;
  bins?: any[];
}

export interface ModelSummary {
  model_id: string;
  model_name: string;
  version?: number;
  algorithm?: string;
  dataset_name?: string;
  dataset_checksum_sha256?: string;
  real_data: boolean;
  is_demo: boolean;
  active: boolean;
  threshold: number;
  trained_at?: string | null;
  feature_count: number;
  selection_metric: string;
  metrics_summary?: Partial<ClassificationMetrics>;
  dataset_split?: any;
  selected_as_champion?: boolean;
}

export interface AvailableModelsResponse {
  default_model_id: string;
  active_model_id: string | null;
  selection_metric: string;
  models: ModelSummary[];
}

export interface DatasetInfo {
  dataset_id: string;
  dataset_name: string;
  source: string;
  doi: string;
  license: string;
  citation: string;
  rows: number;
  raw_rows: number;
  columns: number;
  feature_count: number;
  target: string;
  class_distribution: any;
  duplicate_rows: number;
  duplicates_removed: number;
  missing_values: Record<string, number>;
  checksum_sha256: string;
  checksum_verified: boolean;
  feature_schema: any[];
  limitations: string[];
  leakage_warnings: string[];
}

export interface ComparisonModel {
  model_id: string;
  model_name: string;
  algorithm?: string;
  algorithm_key?: string;
  version?: number;
  validation_metrics: Partial<ClassificationMetrics>;
  test_metrics: Partial<ClassificationMetrics> | null;
  cv_metrics?: CrossValidationMetrics;
  training_duration_seconds?: number;
  prediction_latency_ms?: number;
  threshold: number;
  trained_at?: string;
  feature_count?: number;
  active: boolean;
  selected_as_champion: boolean;
}

export interface ComparisonResponse {
  generated_at: string | null;
  selection_metric: string;
  champion_model_id: string | null;
  active_model_id: string | null;
  models: ComparisonModel[];
  synthetic_demo?: any;
  note?: string;
}

export interface ModelMetrics {
  model_id: string;
  model_name: string;
  real_data: boolean;
  is_demo: boolean;
  algorithm?: string;
  algorithm_key?: string;
  dataset_name?: string;
  dataset_id?: string;
  dataset_checksum_sha256?: string;
  version?: number;
  active: boolean;
  threshold: number;
  trained_at?: string | null;
  feature_schema: any[];
  validation_metrics: Partial<ClassificationMetrics>;
  test_metrics: Partial<ClassificationMetrics>;
  cv_metrics: Partial<CrossValidationMetrics>;
  validation_calibration?: Partial<CalibrationReport>;
  test_calibration?: Partial<CalibrationReport>;
  training_duration_seconds?: number;
  prediction_latency_ms?: number;
  dataset_split?: any;
  hyperparameters?: any;
  selection_metric: string;
  selected_as_champion: boolean;
  known_limitations: string[];
}

export interface ModelPredictionResult {
  model_id: string;
  model_name: string;
  model_version: number;
  algorithm?: string;
  dataset_name?: string;
  real_data: boolean;
  is_demo: boolean;
  churn_probability: number;
  risk_score: number;
  risk_label: 'high' | 'low';
  threshold: number;
  latency_ms?: number;
  drift: any;
}

export interface TrainRealModelsOptions {
  activate?: boolean;
  quick?: boolean;
  max_rows?: number | null;
  cv_folds?: number;
  tune?: boolean;
}

export interface TrainRealModelsResult {
  dataset: DatasetInfo;
  training_config: any;
  split: any;
  models: ModelSummary[];
  comparison: ComparisonModel[];
  champion_model_id: string;
  champion: ModelSummary;
  champion_reason: string;
  trained_at: string;
}

export async function fetchAvailableModels(): Promise<AvailableModelsResponse> {
  const response = await fetch(`${API_BASE_URL}/models/available`);
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return response.json();
}

export async function fetchModelComparison(): Promise<ComparisonResponse> {
  const response = await fetch(`${API_BASE_URL}/models/comparison`);
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return response.json();
}

export async function fetchDatasetInfo(): Promise<DatasetInfo> {
  const response = await fetch(`${API_BASE_URL}/models/dataset`);
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return response.json();
}

export async function fetchModelMetrics(modelId: string): Promise<ModelMetrics> {
  const response = await fetch(`${API_BASE_URL}/models/${encodeURIComponent(modelId)}/metrics`);
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return response.json();
}

export async function predictWithModel(
  modelId: string,
  features: Record<string, number>,
): Promise<ModelPredictionResult> {
  const response = await fetch(`${API_BASE_URL}/models/${encodeURIComponent(modelId)}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ features }),
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return response.json();
}

export async function trainRealModels(
  adminToken: string,
  options: TrainRealModelsOptions = {},
): Promise<TrainRealModelsResult> {
  const response = await fetch(`${API_BASE_URL}/models/train`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${adminToken}`,
    },
    body: JSON.stringify(options),
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return response.json();
}

export async function activateModel(
  modelId: string,
  adminToken: string,
): Promise<ModelSummary> {
  const response = await fetch(`${API_BASE_URL}/models/${encodeURIComponent(modelId)}/activate`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${adminToken}` },
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return response.json();
}
