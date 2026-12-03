import React, { useEffect, useState } from 'react';
import {
  activateModel,
  fetchAvailableModels,
  fetchDatasetInfo,
  fetchModelComparison,
  fetchModelMetrics,
  predictWithModel,
  trainRealModels,
} from '../api/models';
import type {
  AvailableModelsResponse,
  ComparisonResponse,
  DatasetInfo,
  ModelMetrics,
  ModelPredictionResult,
  ModelSummary,
} from '../api/models';

const cardStyle = {
  backgroundColor: '#181825',
  border: '1px solid #313244',
  borderRadius: '8px',
  padding: '20px',
  marginBottom: '24px',
};

const inputStyle = {
  width: '100%',
  boxSizing: 'border-box' as const,
  backgroundColor: '#11111b',
  border: '1px solid #45475a',
  borderRadius: '6px',
  color: '#cdd6f4',
  padding: '9px 10px',
  fontSize: '13px',
  outline: 'none',
};

const labelStyle = {
  display: 'block',
  fontSize: '12px',
  color: '#a6adc8',
  marginBottom: '6px',
  fontWeight: 'bold' as const,
};

const primaryButtonStyle = {
  backgroundColor: '#89b4fa',
  color: '#11111b',
  border: 'none',
  borderRadius: '6px',
  padding: '9px 16px',
  fontSize: '13px',
  fontWeight: 'bold' as const,
};

const secondaryButtonStyle = {
  backgroundColor: 'transparent',
  color: '#cdd6f4',
  border: '1px solid #45475a',
  borderRadius: '6px',
  padding: '9px 16px',
  fontSize: '13px',
  fontWeight: 'bold' as const,
};

const errorBannerStyle = {
  backgroundColor: 'rgba(243, 139, 168, 0.12)',
  border: '1px solid #f38ba8',
  borderRadius: '6px',
  color: '#f38ba8',
  padding: '12px',
  fontSize: '13px',
};

const successBannerStyle = {
  backgroundColor: 'rgba(166, 227, 161, 0.12)',
  border: '1px solid #a6e3a1',
  borderRadius: '6px',
  color: '#a6e3a1',
  padding: '12px',
  fontSize: '13px',
};

const warningBannerStyle = {
  backgroundColor: 'rgba(249, 226, 175, 0.12)',
  border: '1px solid #f9e2af',
  borderRadius: '6px',
  color: '#f9e2af',
  padding: '12px',
  fontSize: '13px',
};

function formatPercent(value: number | undefined | null, digits = 1): string {
  if (value === undefined || value === null || Number.isNaN(value)) {
    return '—';
  }
  return `${(value * 100).toFixed(digits)}%`;
}

function formatNumber(value: number | undefined | null, digits = 4): string {
  if (value === undefined || value === null || Number.isNaN(value)) {
    return '—';
  }
  return value.toFixed(digits);
}

function formatDateTime(value: string | null | undefined): string {
  if (!value) {
    return '—';
  }
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function datasetLabel(dataset: any): string {
  if (!dataset) {
    return '—';
  }
  if (typeof dataset.churn_rate === 'number') {
    return formatPercent(dataset.churn_rate);
  }
  return '—';
}

function hasMetrics(metrics: any): boolean {
  return !!metrics && typeof metrics === 'object' && Object.keys(metrics).length > 0;
}

const Badge: React.FC<{ label: string; color: string }> = ({ label, color }) => (
  <span
    style={{
      display: 'inline-block',
      border: `1px solid ${color}`,
      color,
      borderRadius: '999px',
      padding: '2px 8px',
      fontSize: '11px',
      fontWeight: 'bold',
      marginRight: '6px',
      whiteSpace: 'nowrap',
    }}
  >
    {label}
  </span>
);

const MetricBar: React.FC<{ label: string; value?: number; color: string }> = ({ label, value, color }) => {
  const safeValue = typeof value === 'number' && Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
  return (
    <div style={{ marginBottom: '12px' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', gap: '8px', fontSize: '12px', marginBottom: '5px' }}>
        <span style={{ color: '#a6adc8' }}>{label}</span>
        <span style={{ color: '#cdd6f4', fontWeight: 'bold' }}>{formatPercent(value)}</span>
      </div>
      <div
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(safeValue * 100)}
        aria-label={`${label}: ${formatPercent(value)}`}
        style={{ height: '8px', backgroundColor: '#11111b', borderRadius: '999px', overflow: 'hidden', border: '1px solid #313244' }}
      >
        <div style={{ width: `${safeValue * 100}%`, height: '100%', backgroundColor: color }} />
      </div>
    </div>
  );
};

const InfoRow: React.FC<{ label: string; value: React.ReactNode }> = ({ label, value }) => (
  <div style={{ display: 'flex', justifyContent: 'space-between', gap: '12px', padding: '6px 0', borderBottom: '1px solid rgba(49, 50, 68, 0.55)', fontSize: '12px' }}>
    <span style={{ color: '#a6adc8' }}>{label}</span>
    <span style={{ color: '#cdd6f4', textAlign: 'right', overflowWrap: 'anywhere' }}>{value}</span>
  </div>
);

const ConfusionMatrix: React.FC<{ matrix?: number[][]; title: string }> = ({ matrix, title }) => {
  if (!matrix || matrix.length < 2) {
    return (
      <div style={{ color: '#a6adc8', fontSize: '12px', padding: '12px', backgroundColor: '#11111b', borderRadius: '6px' }}>
        {title} is not available for this model.
      </div>
    );
  }
  const tn = matrix[0]?.[0] ?? 0;
  const fp = matrix[0]?.[1] ?? 0;
  const fn = matrix[1]?.[0] ?? 0;
  const tp = matrix[1]?.[1] ?? 0;
  const cellStyle = { padding: '12px', textAlign: 'center' as const, borderRadius: '4px', fontSize: '13px' };
  return (
    <div>
      <div style={{ color: '#a6adc8', fontSize: '12px', marginBottom: '8px' }}>{title}</div>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px' }}>
        <div style={{ ...cellStyle, backgroundColor: 'rgba(166, 227, 161, 0.16)', color: '#a6e3a1' }}>TN {tn}</div>
        <div style={{ ...cellStyle, backgroundColor: 'rgba(243, 139, 168, 0.16)', color: '#f38ba8' }}>FP {fp}</div>
        <div style={{ ...cellStyle, backgroundColor: 'rgba(243, 139, 168, 0.16)', color: '#f38ba8' }}>FN {fn}</div>
        <div style={{ ...cellStyle, backgroundColor: 'rgba(166, 227, 161, 0.16)', color: '#a6e3a1' }}>TP {tp}</div>
      </div>
    </div>
  );
};

export const ModelPortfolio: React.FC = () => {
  const [available, setAvailable] = useState<AvailableModelsResponse | null>(null);
  const [comparison, setComparison] = useState<ComparisonResponse | null>(null);
  const [dataset, setDataset] = useState<DatasetInfo | null>(null);
  const [selectedId, setSelectedId] = useState('');
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [datasetError, setDatasetError] = useState<string | null>(null);
  const [featureValues, setFeatureValues] = useState<Record<string, string>>({});
  const [formError, setFormError] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<ModelPredictionResult | null>(null);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [predictionError, setPredictionError] = useState<string | null>(null);
  const [adminToken, setAdminToken] = useState('');
  const [trainConfirming, setTrainConfirming] = useState(false);
  const [trainQuick, setTrainQuick] = useState(false);
  const [trainLoading, setTrainLoading] = useState(false);
  const [trainError, setTrainError] = useState<string | null>(null);
  const [trainSuccess, setTrainSuccess] = useState<string | null>(null);
  const [activateLoading, setActivateLoading] = useState(false);
  const [activateError, setActivateError] = useState<string | null>(null);
  const [activateSuccess, setActivateSuccess] = useState<string | null>(null);

  const selectedModel: ModelSummary | undefined = available?.models.find((model) => model.model_id === selectedId);

  const loadPortfolio = async (showSpinner = true) => {
    if (showSpinner) {
      setLoading(true);
    }
    setError(null);
    setDatasetError(null);
    try {
      const [availableData, comparisonData] = await Promise.all([
        fetchAvailableModels(),
        fetchModelComparison(),
      ]);
      setAvailable(availableData);
      setComparison(comparisonData);
      const preferred = availableData.active_model_id || availableData.default_model_id;
      setSelectedId((current) => current || preferred);
    } catch (err: any) {
      setError(err?.message || 'Could not load the model portfolio.');
    } finally {
      if (showSpinner) {
        setLoading(false);
      }
    }

    try {
      setDataset(await fetchDatasetInfo());
    } catch (err: any) {
      setDatasetError(err?.message || 'Could not load dataset information.');
    }
  };

  const loadModelDetail = async (modelId: string) => {
    if (!modelId) {
      setMetrics(null);
      return;
    }
    setDetailLoading(true);
    setPrediction(null);
    setPredictionError(null);
    setFormError(null);
    setMetrics(null);
    try {
      const detail = await fetchModelMetrics(modelId);
      setMetrics(detail);
      const initial: Record<string, string> = {};
      (detail.feature_schema || []).forEach((feature: any) => {
        initial[feature.name] = '';
      });
      setFeatureValues(initial);
    } catch (err: any) {
      setError(err?.message || 'Could not load model metrics.');
    } finally {
      setDetailLoading(false);
    }
  };

  useEffect(() => {
    loadPortfolio();
  }, []);

  useEffect(() => {
    if (selectedId) {
      loadModelDetail(selectedId);
    }
  }, [selectedId]);

  const handleFeatureChange = (name: string, value: string) => {
    setFeatureValues((current) => ({ ...current, [name]: value }));
    setFormError(null);
    setPredictionError(null);
  };

  const parseFeatures = (): Record<string, number> => {
    const schema = metrics?.feature_schema || [];
    const parsed: Record<string, number> = {};
    const problems: string[] = [];

    schema.forEach((feature: any) => {
      const raw = (featureValues[feature.name] || '').trim();
      if (!raw) {
        problems.push(`${feature.label || feature.name} is required.`);
        return;
      }
      const value = Number(raw);
      if (!Number.isFinite(value)) {
        problems.push(`${feature.label || feature.name} must be a finite number.`);
        return;
      }
      if (feature.dtype === 'int' && !Number.isInteger(value)) {
        problems.push(`${feature.label || feature.name} must be a whole number.`);
      }
      if (typeof feature.minimum === 'number' && value < feature.minimum) {
        problems.push(`${feature.label || feature.name} must be at least ${feature.minimum}.`);
      }
      if (typeof feature.maximum === 'number' && value > feature.maximum) {
        problems.push(`${feature.label || feature.name} must be at most ${feature.maximum}.`);
      }
      if (Array.isArray(feature.categories) && !feature.categories.includes(value)) {
        problems.push(`${feature.label || feature.name} must be one of: ${feature.categories.join(', ')}.`);
      }
      parsed[feature.name] = value;
    });

    if (problems.length > 0) {
      throw new Error(problems.join(' '));
    }
    return parsed;
  };

  const handlePredict = async (event: React.FormEvent) => {
    event.preventDefault();
    setPredictionError(null);
    setFormError(null);
    setPrediction(null);
    if (!selectedId) {
      setFormError('Select a model before predicting.');
      return;
    }
    let features: Record<string, number>;
    try {
      features = parseFeatures();
    } catch (err: any) {
      setFormError(err?.message || 'Check the feature values.');
      return;
    }
    setPredictionLoading(true);
    try {
      setPrediction(await predictWithModel(selectedId, features));
    } catch (err: any) {
      setPredictionError(err?.message || 'Prediction failed.');
    } finally {
      setPredictionLoading(false);
    }
  };

  const handleTrain = async () => {
    const token = adminToken.trim();
    if (!token) {
      setTrainError('Enter the server admin bearer token.');
      return;
    }
    setTrainLoading(true);
    setTrainError(null);
    setTrainSuccess(null);
    try {
      const result = await trainRealModels(token, { activate: true, quick: trainQuick });
      setTrainSuccess(`Training completed. Champion: ${result.champion?.model_name || result.champion_model_id}.`);
      setTrainConfirming(false);
      await loadPortfolio(false);
      if (result.champion_model_id) {
        setSelectedId(result.champion_model_id);
      }
    } catch (err: any) {
      setTrainError(err?.message || 'Training failed.');
    } finally {
      setTrainLoading(false);
    }
  };

  const handleActivate = async () => {
    const token = adminToken.trim();
    if (!token) {
      setActivateError('Enter the server admin bearer token.');
      return;
    }
    setActivateLoading(true);
    setActivateError(null);
    setActivateSuccess(null);
    try {
      const activated = await activateModel(selectedId, token);
      setActivateSuccess(`${activated.model_name} is now active.`);
      await loadPortfolio(false);
    } catch (err: any) {
      setActivateError(err?.message || 'Activation failed.');
    } finally {
      setActivateLoading(false);
    }
  };

  if (loading) {
    return (
      <div style={{ ...cardStyle, textAlign: 'center', padding: '48px', color: '#a6adc8' }}>
        Loading registered models and dataset metadata...
      </div>
    );
  }

  if (error && !available) {
    return (
      <div style={cardStyle}>
        <div role="alert" style={{ ...errorBannerStyle, marginBottom: '12px' }}>{error}</div>
        <button type="button" onClick={() => loadPortfolio()} style={primaryButtonStyle}>Retry</button>
      </div>
    );
  }

  const validation = (metrics?.validation_metrics || {}) as any;
  const test = (metrics?.test_metrics || {}) as any;
  const cv = (metrics?.cv_metrics || {}) as any;
  const testMatrix = test.confusion_matrix || validation.confusion_matrix;
  const testLabel = test.confusion_matrix ? 'Test confusion matrix' : 'Validation confusion matrix';

  return (
    <div>
      <section style={cardStyle} aria-labelledby="portfolio-heading">
        <div style={{ display: 'flex', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap', alignItems: 'flex-start', marginBottom: '16px' }}>
          <div>
            <h2 id="portfolio-heading" style={{ fontSize: '20px', fontWeight: 'bold', color: '#89dceb', marginBottom: '6px' }}>
              Real-Data Model Portfolio
            </h2>
            <p style={{ color: '#a6adc8', fontSize: '13px', margin: 0 }}>
              UCI Iranian Churn models trained with stratified validation and untouched test evaluation.
            </p>
          </div>
          <button
            type="button"
            onClick={() => loadPortfolio()}
            disabled={loading}
            style={{ ...secondaryButtonStyle, cursor: loading ? 'not-allowed' : 'pointer' }}
          >
            Refresh portfolio
          </button>
        </div>

        {error && <div role="alert" style={{ ...errorBannerStyle, marginBottom: '14px' }}>{error}</div>}

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '14px' }}>
          <div>
            <label htmlFor="portfolio-model" style={labelStyle}>Model</label>
            <select
              id="portfolio-model"
              value={selectedId}
              onChange={(event) => setSelectedId(event.target.value)}
              style={inputStyle}
            >
              {(available?.models || []).map((model) => (
                <option key={model.model_id} value={model.model_id}>
                  {model.model_name} {model.active ? '(active)' : ''} {model.is_demo ? '(synthetic)' : '(real)'}
                </option>
              ))}
            </select>
          </div>
          <div>
            <div style={labelStyle}>Model type</div>
            <div style={{ paddingTop: '5px' }}>
              {selectedModel?.is_demo ? <Badge label="Synthetic demo" color="#f9e2af" /> : <Badge label="Real UCI data" color="#a6e3a1" />}
              {selectedModel?.active && <Badge label="Active" color="#89b4fa" />}
              {selectedModel?.selected_as_champion && <Badge label="Champion" color="#cba6f7" />}
            </div>
          </div>
        </div>
      </section>

      <section style={cardStyle} aria-labelledby="dataset-heading">
        <h2 id="dataset-heading" style={{ fontSize: '18px', fontWeight: 'bold', color: '#a6e3a1', marginBottom: '6px' }}>
          Dataset
        </h2>
        {datasetError ? (
          <div role="alert" style={errorBannerStyle}>{datasetError}</div>
        ) : dataset ? (
          <>
            <div style={{ color: '#cdd6f4', fontSize: '13px', marginBottom: '12px' }}>
              {dataset.dataset_name} · {dataset.license} · DOI {dataset.doi}
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: '10px', marginBottom: '14px' }}>
              <div style={{ backgroundColor: '#11111b', borderRadius: '6px', padding: '12px', border: '1px solid #313244' }}>
                <div style={{ fontSize: '11px', color: '#a6adc8' }}>Rows (raw → deduped)</div>
                <div style={{ fontSize: '17px', color: '#cdd6f4', fontWeight: 'bold' }}>{dataset.raw_rows} → {dataset.rows}</div>
              </div>
              <div style={{ backgroundColor: '#11111b', borderRadius: '6px', padding: '12px', border: '1px solid #313244' }}>
                <div style={{ fontSize: '11px', color: '#a6adc8' }}>Features</div>
                <div style={{ fontSize: '17px', color: '#cdd6f4', fontWeight: 'bold' }}>{dataset.feature_count}</div>
              </div>
              <div style={{ backgroundColor: '#11111b', borderRadius: '6px', padding: '12px', border: '1px solid #313244' }}>
                <div style={{ fontSize: '11px', color: '#a6adc8' }}>Churn rate</div>
                <div style={{ fontSize: '17px', color: '#f9e2af', fontWeight: 'bold' }}>{datasetLabel(dataset.class_distribution)}</div>
              </div>
              <div style={{ backgroundColor: '#11111b', borderRadius: '6px', padding: '12px', border: '1px solid #313244' }}>
                <div style={{ fontSize: '11px', color: '#a6adc8' }}>Duplicates removed</div>
                <div style={{ fontSize: '17px', color: '#cdd6f4', fontWeight: 'bold' }}>{dataset.duplicates_removed}</div>
              </div>
            </div>
            <details style={{ color: '#a6adc8', fontSize: '12px' }}>
              <summary style={{ cursor: 'pointer', color: '#89b4fa' }}>Source, checksum, and limitations</summary>
              <div style={{ marginTop: '10px', display: 'grid', gap: '6px' }}>
                <div>Source: <a href={dataset.source} target="_blank" rel="noreferrer" style={{ color: '#89dceb' }}>{dataset.source}</a></div>
                <div>Checksum verified: {dataset.checksum_verified ? 'yes' : 'no'} ({dataset.checksum_sha256.slice(0, 16)}…)</div>
                <div>Citation: {dataset.citation}</div>
                <div>
                  <strong style={{ color: '#f9e2af' }}>Limitations</strong>
                  <ul style={{ margin: '6px 0 0 18px', padding: 0 }}>
                    {dataset.limitations.map((item) => <li key={item}>{item}</li>)}
                  </ul>
                </div>
                <div>
                  <strong style={{ color: '#fab387' }}>Leakage review</strong>
                  <ul style={{ margin: '6px 0 0 18px', padding: 0 }}>
                    {dataset.leakage_warnings.map((item) => <li key={item}>{item}</li>)}
                  </ul>
                </div>
              </div>
            </details>
          </>
        ) : (
          <div style={{ color: '#a6adc8', fontSize: '13px' }}>Dataset metadata is unavailable.</div>
        )}
      </section>

      <section style={cardStyle} aria-labelledby="comparison-heading">
        <h2 id="comparison-heading" style={{ fontSize: '18px', fontWeight: 'bold', color: '#cba6f7', marginBottom: '6px' }}>
          Model Comparison
        </h2>
        <p style={{ color: '#a6adc8', fontSize: '12px', marginBottom: '12px' }}>
          Champion selection uses {comparison?.selection_metric || 'validation PR-AUC'}. Test metrics are reported only after selection.
        </p>
        {comparison?.models?.length ? (
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px', minWidth: '900px' }}>
              <thead>
                <tr style={{ color: '#a6adc8', textAlign: 'left' }}>
                  <th style={{ padding: '8px', borderBottom: '1px solid #313244' }}>Model</th>
                  <th style={{ padding: '8px', borderBottom: '1px solid #313244' }}>Val PR-AUC</th>
                  <th style={{ padding: '8px', borderBottom: '1px solid #313244' }}>Val ROC-AUC</th>
                  <th style={{ padding: '8px', borderBottom: '1px solid #313244' }}>Val F1</th>
                  <th style={{ padding: '8px', borderBottom: '1px solid #313244' }}>Test PR-AUC</th>
                  <th style={{ padding: '8px', borderBottom: '1px solid #313244' }}>Test ROC-AUC</th>
                  <th style={{ padding: '8px', borderBottom: '1px solid #313244' }}>Test F1</th>
                  <th style={{ padding: '8px', borderBottom: '1px solid #313244' }}>Status</th>
                </tr>
              </thead>
              <tbody>
                {comparison.models.map((model) => (
                  <tr key={model.model_id} style={{ color: '#cdd6f4' }}>
                    <td style={{ padding: '8px', borderBottom: '1px solid rgba(49, 50, 68, 0.55)' }}>{model.model_name}</td>
                    <td style={{ padding: '8px', borderBottom: '1px solid rgba(49, 50, 68, 0.55)' }}>{formatNumber(model.validation_metrics?.pr_auc)}</td>
                    <td style={{ padding: '8px', borderBottom: '1px solid rgba(49, 50, 68, 0.55)' }}>{formatNumber(model.validation_metrics?.roc_auc)}</td>
                    <td style={{ padding: '8px', borderBottom: '1px solid rgba(49, 50, 68, 0.55)' }}>{formatNumber(model.validation_metrics?.f1)}</td>
                    <td style={{ padding: '8px', borderBottom: '1px solid rgba(49, 50, 68, 0.55)' }}>{hasMetrics(model.test_metrics) ? formatNumber(model.test_metrics.pr_auc) : 'Not evaluated'}</td>
                    <td style={{ padding: '8px', borderBottom: '1px solid rgba(49, 50, 68, 0.55)' }}>{hasMetrics(model.test_metrics) ? formatNumber(model.test_metrics.roc_auc) : 'Not evaluated'}</td>
                    <td style={{ padding: '8px', borderBottom: '1px solid rgba(49, 50, 68, 0.55)' }}>{hasMetrics(model.test_metrics) ? formatNumber(model.test_metrics.f1) : 'Not evaluated'}</td>
                    <td style={{ padding: '8px', borderBottom: '1px solid rgba(49, 50, 68, 0.55)' }}>
                      {model.selected_as_champion ? <Badge label="Champion" color="#cba6f7" /> : null}
                      {model.active ? <Badge label="Active" color="#89b4fa" /> : null}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div style={{ ...warningBannerStyle }}>No real-data models are registered yet. Use the admin training control below.</div>
        )}
        {comparison?.synthetic_demo && (
          <div style={{ marginTop: '12px', color: '#a6adc8', fontSize: '12px' }}>
            Synthetic demo model metrics are tracked separately and are not directly comparable to the UCI models.
          </div>
        )}
      </section>

      <section style={cardStyle} aria-labelledby="performance-heading">
        <h2 id="performance-heading" style={{ fontSize: '18px', fontWeight: 'bold', color: '#89b4fa', marginBottom: '6px' }}>
          Selected Model Performance
        </h2>
        {detailLoading ? (
          <div style={{ color: '#a6adc8', fontSize: '13px' }}>Loading model metrics...</div>
        ) : metrics ? (
          <>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '20px' }}>
              <div>
                <MetricBar label="Validation accuracy" value={validation.accuracy} color="#89b4fa" />
                <MetricBar label="Validation F1" value={validation.f1} color="#a6e3a1" />
                <MetricBar label="Validation ROC-AUC" value={validation.roc_auc} color="#cba6f7" />
                <MetricBar label="Validation PR-AUC" value={validation.pr_auc} color="#89dceb" />
              </div>
              <div>
                <MetricBar label="Test accuracy" value={test.accuracy} color="#89b4fa" />
                <MetricBar label="Test F1" value={test.f1} color="#a6e3a1" />
                <MetricBar label="Test ROC-AUC" value={test.roc_auc} color="#cba6f7" />
                <MetricBar label="Test PR-AUC" value={test.pr_auc} color="#89dceb" />
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '20px', marginTop: '18px' }}>
              <div>
                <h3 style={{ fontSize: '14px', color: '#f9e2af', marginBottom: '8px' }}>Training Metadata</h3>
                <InfoRow label="Algorithm" value={metrics.algorithm || '—'} />
                <InfoRow label="Version" value={metrics.version ? `v${metrics.version}` : '—'} />
                <InfoRow label="Trained" value={formatDateTime(metrics.trained_at)} />
                <InfoRow label="Training duration" value={metrics.training_duration_seconds ? `${metrics.training_duration_seconds.toFixed(2)}s` : '—'} />
                <InfoRow label="Prediction latency" value={metrics.prediction_latency_ms ? `${metrics.prediction_latency_ms.toFixed(2)} ms` : '—'} />
                <InfoRow label="CV folds" value={cv.folds ?? '—'} />
                <InfoRow label="CV PR-AUC" value={cv.pr_auc ? `${formatNumber(cv.pr_auc.mean)} ± ${formatNumber(cv.pr_auc.std)}` : '—'} />
                <InfoRow label="Decision threshold" value={formatPercent(metrics.threshold, 0)} />
              </div>
              <div>
                <h3 style={{ fontSize: '14px', color: '#f9e2af', marginBottom: '8px' }}>Calibration & Confusion</h3>
                <InfoRow label="Test Brier score" value={formatNumber(metrics.test_calibration?.brier_score)} />
                <InfoRow label="Validation Brier score" value={formatNumber(metrics.validation_calibration?.brier_score)} />
                <div style={{ marginTop: '12px' }}>
                  <ConfusionMatrix matrix={testMatrix} title={testLabel} />
                </div>
              </div>
            </div>

            {metrics.known_limitations?.length > 0 && (
              <div style={{ ...warningBannerStyle, marginTop: '16px' }}>
                <strong>Known limitations:</strong> {metrics.known_limitations.join(' ')}
              </div>
            )}
          </>
        ) : (
          <div style={{ color: '#a6adc8', fontSize: '13px' }}>Select a model to load its metrics.</div>
        )}
      </section>

      <section style={cardStyle} aria-labelledby="portfolio-predict-heading">
        <h2 id="portfolio-predict-heading" style={{ fontSize: '18px', fontWeight: 'bold', color: '#fab387', marginBottom: '6px' }}>
          Predict with Selected Model
        </h2>
        <p style={{ color: '#a6adc8', fontSize: '12px', marginBottom: '14px' }}>
          The form is generated from the selected model's schema. Missing or invalid values are rejected by the API; they are never imputed or invented.
        </p>
        {metrics?.feature_schema?.length ? (
          <form onSubmit={handlePredict}>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '12px' }}>
              {metrics.feature_schema.map((feature: any) => (
                <div key={feature.name}>
                  <label htmlFor={`feature-${feature.name}`} style={labelStyle}>
                    {feature.label || feature.name}
                  </label>
                  {Array.isArray(feature.categories) ? (
                    <select
                      id={`feature-${feature.name}`}
                      value={featureValues[feature.name] || ''}
                      onChange={(event) => handleFeatureChange(feature.name, event.target.value)}
                      style={inputStyle}
                    >
                      <option value="">Select...</option>
                      {feature.categories.map((category: number) => (
                        <option key={String(category)} value={String(category)}>{String(category)}</option>
                      ))}
                    </select>
                  ) : (
                    <input
                      id={`feature-${feature.name}`}
                      type="number"
                      value={featureValues[feature.name] || ''}
                      onChange={(event) => handleFeatureChange(feature.name, event.target.value)}
                      min={feature.minimum}
                      max={feature.maximum}
                      step={feature.dtype === 'int' ? 1 : 'any'}
                      placeholder={feature.minimum !== undefined ? `${feature.minimum}–${feature.maximum}` : ''}
                      style={inputStyle}
                    />
                  )}
                  <div style={{ fontSize: '11px', color: '#6c7086', marginTop: '4px' }}>{feature.description}</div>
                </div>
              ))}
            </div>

            {formError && <div role="alert" style={{ ...errorBannerStyle, marginTop: '14px' }}>{formError}</div>}
            {predictionError && <div role="alert" style={{ ...errorBannerStyle, marginTop: '14px' }}>{predictionError}</div>}

            <div style={{ marginTop: '16px' }}>
              <button
                type="submit"
                disabled={predictionLoading || !selectedId}
                style={{ ...primaryButtonStyle, backgroundColor: predictionLoading ? '#45475a' : '#fab387', cursor: predictionLoading ? 'not-allowed' : 'pointer' }}
              >
                {predictionLoading ? 'Predicting...' : 'Run prediction'}
              </button>
            </div>
          </form>
        ) : (
          <div style={{ color: '#a6adc8', fontSize: '13px' }}>No feature schema is available for this model.</div>
        )}

        {prediction && (
          <div style={{ marginTop: '18px', padding: '16px', backgroundColor: '#11111b', border: '1px solid #313244', borderRadius: '8px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap', marginBottom: '10px' }}>
              <div>
                <div style={{ fontSize: '12px', color: '#a6adc8' }}>Churn probability</div>
                <div style={{ fontSize: '30px', fontWeight: 'bold', color: prediction.risk_label === 'high' ? '#f38ba8' : '#a6e3a1' }}>
                  {formatPercent(prediction.churn_probability, 1)}
                </div>
              </div>
              <Badge label={`${prediction.risk_label.toUpperCase()} RISK`} color={prediction.risk_label === 'high' ? '#f38ba8' : '#a6e3a1'} />
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: '8px', fontSize: '12px' }}>
              <Stat label="Model" value={prediction.model_name} />
              <Stat label="Version" value={`v${prediction.model_version}`} />
              <Stat label="Threshold" value={formatPercent(prediction.threshold, 0)} />
              <Stat label="Latency" value={prediction.latency_ms ? `${prediction.latency_ms.toFixed(2)} ms` : '—'} />
              <Stat label="Drift status" value={prediction.drift?.status || '—'} />
            </div>
          </div>
        )}
      </section>

      <section style={cardStyle} aria-labelledby="portfolio-admin-heading">
        <h2 id="portfolio-admin-heading" style={{ fontSize: '18px', fontWeight: 'bold', color: '#f9e2af', marginBottom: '6px' }}>
          Real-Data Model Administration
        </h2>
        <p style={{ color: '#a6adc8', fontSize: '12px', marginBottom: '14px' }}>
          Training and activation require the server-side <code>MODEL_ADMIN_TOKEN</code>. Tokens are sent only to the API and are not stored.
        </p>

        <div style={{ maxWidth: '420px', marginBottom: '14px' }}>
          <label htmlFor="portfolio-admin-token" style={labelStyle}>Admin bearer token</label>
          <input
            id="portfolio-admin-token"
            type="password"
            value={adminToken}
            onChange={(event) => setAdminToken(event.target.value)}
            placeholder="Enter MODEL_ADMIN_TOKEN"
            autoComplete="off"
            style={inputStyle}
          />
        </div>

        {trainError && <div role="alert" style={{ ...errorBannerStyle, marginBottom: '12px' }}>{trainError}</div>}
        {trainSuccess && <div role="status" style={{ ...successBannerStyle, marginBottom: '12px' }}>{trainSuccess}</div>}
        {activateError && <div role="alert" style={{ ...errorBannerStyle, marginBottom: '12px' }}>{activateError}</div>}
        {activateSuccess && <div role="status" style={{ ...successBannerStyle, marginBottom: '12px' }}>{activateSuccess}</div>}

        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', alignItems: 'center' }}>
          {!trainConfirming ? (
            <button
              type="button"
              onClick={() => {
                if (!adminToken.trim()) {
                  setTrainError('Enter the server admin bearer token.');
                  return;
                }
                setTrainError(null);
                setTrainConfirming(true);
              }}
              disabled={trainLoading}
              style={{ ...secondaryButtonStyle, cursor: trainLoading ? 'not-allowed' : 'pointer' }}
            >
              Train real-data models
            </button>
          ) : (
            <div style={{ border: '1px solid #f9e2af', borderRadius: '6px', padding: '12px', backgroundColor: 'rgba(249, 226, 175, 0.1)' }}>
              <div style={{ color: '#f9e2af', fontSize: '13px', fontWeight: 'bold', marginBottom: '8px' }}>
                Confirm training run
              </div>
              <label style={{ ...labelStyle, display: 'flex', alignItems: 'center', gap: '8px', color: '#cdd6f4' }}>
                <input type="checkbox" checked={trainQuick} onChange={(event) => setTrainQuick(event.target.checked)} />
                Quick development run (reduced rows and CV folds)
              </label>
              <div style={{ display: 'flex', gap: '8px', marginTop: '10px', flexWrap: 'wrap' }}>
                <button
                  type="button"
                  onClick={handleTrain}
                  disabled={trainLoading}
                  style={{ ...primaryButtonStyle, backgroundColor: trainLoading ? '#45475a' : '#f9e2af', cursor: trainLoading ? 'not-allowed' : 'pointer' }}
                >
                  {trainLoading ? 'Training...' : 'Confirm training'}
                </button>
                <button type="button" onClick={() => setTrainConfirming(false)} disabled={trainLoading} style={secondaryButtonStyle}>Cancel</button>
              </div>
            </div>
          )}

          {selectedModel?.real_data && !selectedModel.active && (
            <button
              type="button"
              onClick={handleActivate}
              disabled={activateLoading}
              style={{ ...primaryButtonStyle, backgroundColor: activateLoading ? '#45475a' : '#89b4fa', cursor: activateLoading ? 'not-allowed' : 'pointer' }}
            >
              {activateLoading ? 'Activating...' : `Activate ${selectedModel.algorithm || selectedModel.model_name}`}
            </button>
          )}
        </div>
      </section>
    </div>
  );
};

const Stat: React.FC<{ label: string; value: string }> = ({ label, value }) => (
  <div style={{ backgroundColor: '#181825', border: '1px solid #313244', borderRadius: '6px', padding: '9px' }}>
    <div style={{ fontSize: '10px', color: '#a6adc8', textTransform: 'uppercase', letterSpacing: '0.4px', marginBottom: '3px' }}>{label}</div>
    <div style={{ fontSize: '13px', color: '#cdd6f4', fontWeight: 'bold', overflowWrap: 'anywhere' }}>{value}</div>
  </div>
);
