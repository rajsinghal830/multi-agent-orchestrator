import React, { useEffect, useState } from 'react';
import { ModelPortfolio } from '../components/ModelPortfolio';
import {
  fetchModelHealth,
  predictRisk,
  retrainModel,
} from '../api/models';
import type {
  DriftStatus,
  FeatureDriftStat,
  ModelHealth,
  PredictionInput,
  PredictionResult,
} from '../api/models';

const cardStyle = {
  backgroundColor: '#181825',
  border: '1px solid #313244',
  borderRadius: '8px',
  padding: 'clamp(16px, 2.5vw, 24px)',
} as const;

const inputStyle = {
  width: '100%',
  backgroundColor: '#11111b',
  border: '1px solid #45475a',
  borderRadius: '6px',
  color: '#cdd6f4',
  padding: '10px 12px',
  fontSize: '14px',
  outline: 'none',
  boxSizing: 'border-box',
} as const;

const labelStyle = {
  display: 'block',
  fontSize: '12px',
  color: '#a6adc8',
  marginBottom: '6px',
  fontWeight: 'bold',
} as const;

const primaryButtonStyle = {
  backgroundColor: '#89b4fa',
  color: '#11111b',
  fontWeight: 'bold',
  border: 'none',
  borderRadius: '6px',
  padding: '10px 18px',
  cursor: 'pointer',
  fontSize: '14px',
} as const;

const secondaryButtonStyle = {
  backgroundColor: '#313244',
  color: '#cdd6f4',
  border: '1px solid #45475a',
  borderRadius: '6px',
  padding: '10px 18px',
  cursor: 'pointer',
  fontSize: '14px',
  fontWeight: 'bold',
} as const;

const errorBannerStyle = {
  backgroundColor: 'rgba(243, 139, 168, 0.15)',
  border: '1px solid #f38ba8',
  color: '#f38ba8',
  padding: '12px 16px',
  borderRadius: '6px',
  fontSize: '14px',
} as const;

const successBannerStyle = {
  backgroundColor: 'rgba(166, 227, 161, 0.15)',
  border: '1px solid #a6e3a1',
  color: '#a6e3a1',
  padding: '12px 16px',
  borderRadius: '6px',
  fontSize: '14px',
} as const;

const warningBannerStyle = {
  backgroundColor: 'rgba(249, 226, 175, 0.12)',
  border: '1px solid #f9e2af',
  color: '#f9e2af',
  padding: '12px 16px',
  borderRadius: '6px',
  fontSize: '14px',
} as const;

interface PredictionFormState {
  tenure_months: string;
  monthly_charges: string;
  total_charges: string;
  support_calls: string;
  payment_delay_days: string;
  contract_type: string;
  usage_growth: string;
  num_services: string;
}

const initialForm: PredictionFormState = {
  tenure_months: '12',
  monthly_charges: '79.99',
  total_charges: '959.88',
  support_calls: '2',
  payment_delay_days: '3',
  contract_type: '0',
  usage_growth: '0.05',
  num_services: '3',
};

interface ValidationResult {
  values?: PredictionInput;
  error?: string;
}

function parsePredictionForm(form: PredictionFormState): ValidationResult {
  const errors: string[] = [];

  const readNumber = (
    field: keyof PredictionFormState,
    label: string,
    options?: { min?: number; max?: number; integer?: boolean },
  ): number => {
    const raw = form[field].trim();
    if (!raw) {
      errors.push(`${label} is required.`);
      return 0;
    }

    const value = Number(raw);
    if (!Number.isFinite(value)) {
      errors.push(`${label} must be a finite number.`);
      return 0;
    }
    if (options?.min !== undefined && value < options.min) {
      errors.push(`${label} must be at least ${options.min}.`);
    }
    if (options?.max !== undefined && value > options.max) {
      errors.push(`${label} must be at most ${options.max}.`);
    }
    if (options?.integer && !Number.isInteger(value)) {
      errors.push(`${label} must be a whole number.`);
    }
    return value;
  };

  const values: PredictionInput = {
    tenure_months: readNumber('tenure_months', 'Tenure', { min: 0 }),
    monthly_charges: readNumber('monthly_charges', 'Monthly charges', { min: 0 }),
    total_charges: readNumber('total_charges', 'Total charges', { min: 0 }),
    support_calls: readNumber('support_calls', 'Support calls', {
      min: 0,
      max: 1_000_000,
      integer: true,
    }),
    payment_delay_days: readNumber('payment_delay_days', 'Payment delay', { min: 0 }),
    contract_type: 0,
    usage_growth: readNumber('usage_growth', 'Usage growth'),
    num_services: readNumber('num_services', 'Services', {
      min: 0,
      max: 1_000_000,
      integer: true,
    }),
  };

  const contractType = Number(form.contract_type);
  if (![0, 1, 2].includes(contractType)) {
    errors.push('Contract type must be month-to-month, one year, or two year.');
  } else {
    values.contract_type = contractType as 0 | 1 | 2;
  }

  if (errors.length > 0) {
    return { error: errors.join(' ') };
  }
  return { values };
}

function formatPercent(value: number, digits = 1): string {
  return `${(value * 100).toFixed(digits)}%`;
}

function formatPValue(value: number): string {
  if (!Number.isFinite(value)) return 'n/a';
  if (value === 0) return '< 1e-300';
  if (value < 0.001) return value.toExponential(2);
  return value.toFixed(4);
}

function formatDateTime(value: string | null): string {
  if (!value) return 'Not available';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
}

function humanizeFeature(feature: string): string {
  return feature
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function driftStatusMeta(status: DriftStatus) {
  switch (status) {
    case 'drift_detected':
      return {
        label: 'Drift detected',
        color: '#f38ba8',
        background: 'rgba(243, 139, 168, 0.12)',
      };
    case 'no_drift_detected':
      return {
        label: 'No drift detected',
        color: '#a6e3a1',
        background: 'rgba(166, 227, 161, 0.12)',
      };
    default:
      return {
        label: 'Insufficient samples',
        color: '#f9e2af',
        background: 'rgba(249, 226, 175, 0.12)',
      };
  }
}

const MetricCard: React.FC<{ label: string; value: string; color?: string }> = ({
  label,
  value,
  color = '#cdd6f4',
}) => (
  <div style={{ backgroundColor: '#181825', border: '1px solid #313244', borderRadius: '8px', padding: '16px' }}>
    <div style={{ fontSize: '11px', color: '#a6adc8', textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '8px' }}>
      {label}
    </div>
    <div style={{ fontSize: '22px', fontWeight: 'bold', color, overflowWrap: 'anywhere' }}>{value}</div>
  </div>
);

const Stat: React.FC<{ label: string; value: string; color?: string }> = ({
  label,
  value,
  color = '#cdd6f4',
}) => (
  <div style={{ backgroundColor: '#11111b', border: '1px solid #313244', borderRadius: '6px', padding: '12px' }}>
    <div style={{ fontSize: '11px', color: '#a6adc8', textTransform: 'uppercase', letterSpacing: '0.4px', marginBottom: '4px' }}>
      {label}
    </div>
    <div style={{ fontSize: '15px', fontWeight: 'bold', color, overflowWrap: 'anywhere' }}>{value}</div>
  </div>
);

const NumberField: React.FC<{
  id: keyof PredictionFormState;
  label: string;
  value: string;
  hint?: string;
  min?: number;
  max?: number;
  step?: string;
  onChange: (field: keyof PredictionFormState, value: string) => void;
}> = ({ id, label, value, hint, min, max, step = 'any', onChange }) => (
  <div>
    <label htmlFor={id} style={labelStyle}>{label}</label>
    <input
      id={id}
      name={id}
      type="number"
      inputMode="decimal"
      value={value}
      min={min}
      max={max}
      step={step}
      required
      onChange={(event) => onChange(id, event.target.value)}
      style={inputStyle}
      aria-describedby={hint ? `${id}-hint` : undefined}
    />
    {hint && (
      <div id={`${id}-hint`} style={{ fontSize: '11px', color: '#6c7086', marginTop: '6px' }}>
        {hint}
      </div>
    )}
  </div>
);

export const ModelIntelligence: React.FC = () => {
  const [health, setHealth] = useState<ModelHealth | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [lastRefreshed, setLastRefreshed] = useState<Date | null>(null);

  const [form, setForm] = useState<PredictionFormState>(initialForm);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [predictionError, setPredictionError] = useState<string | null>(null);
  const [predictionValidationError, setPredictionValidationError] = useState<string | null>(null);

  const [adminToken, setAdminToken] = useState('');
  const [retrainConfirming, setRetrainConfirming] = useState(false);
  const [retrainLoading, setRetrainLoading] = useState(false);
  const [retrainError, setRetrainError] = useState<string | null>(null);
  const [retrainSuccess, setRetrainSuccess] = useState<string | null>(null);

  const loadHealth = async (showSpinner = true) => {
    if (showSpinner) setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await fetchModelHealth();
      setHealth(data);
      setLastRefreshed(new Date());
    } catch (err: any) {
      if (showSpinner) {
        setHealthError(err.message || 'Failed to load model health.');
      }
    } finally {
      if (showSpinner) setHealthLoading(false);
    }
  };

  useEffect(() => {
    loadHealth();
  }, []);

  const updateField = (field: keyof PredictionFormState, value: string) => {
    setForm((previous) => ({ ...previous, [field]: value }));
    setPredictionValidationError(null);
  };

  const handlePrediction = async (event: React.FormEvent) => {
    event.preventDefault();
    setPredictionError(null);
    setPredictionValidationError(null);

    const parsed = parsePredictionForm(form);
    if (!parsed.values) {
      setPredictionValidationError(parsed.error || 'Please correct the prediction inputs.');
      setPrediction(null);
      return;
    }

    setPredictionLoading(true);
    setPrediction(null);
    try {
      const result = await predictRisk(parsed.values);
      setPrediction(result);
      void loadHealth(false);
    } catch (err: any) {
      setPredictionError(err.message || 'Prediction failed.');
    } finally {
      setPredictionLoading(false);
    }
  };

  const handleReviewRetrain = () => {
    setRetrainError(null);
    setRetrainSuccess(null);
    if (!adminToken.trim()) {
      setRetrainError('Enter the server-side admin token before continuing.');
      return;
    }
    setRetrainConfirming(true);
  };

  const handleRetrain = async () => {
    const token = adminToken.trim();
    if (!token) {
      setRetrainError('Enter the server-side admin token before continuing.');
      setRetrainConfirming(false);
      return;
    }

    setRetrainLoading(true);
    setRetrainError(null);
    setRetrainSuccess(null);
    try {
      const updated = await retrainModel(token);
      setHealth(updated);
      setLastRefreshed(new Date());
      setPrediction(null);
      setAdminToken('');
      setRetrainConfirming(false);
      setRetrainSuccess(`Retrained successfully to model v${updated.model_version}. The drift window was reset.`);
    } catch (err: any) {
      setRetrainError(err.message || 'Retraining failed.');
    } finally {
      setRetrainLoading(false);
    }
  };

  const statusMeta = driftStatusMeta(health?.drift_status || 'insufficient_samples');
  const featureDrifts: FeatureDriftStat[] = health
    ? Object.values(health.latest_feature_drift || {}).sort(
        (left, right) => right.statistic - left.statistic,
      )
    : [];
  const driftWindowProgress = health
    ? Math.min(100, (health.drift_window_size / Math.max(1, health.drift_min_samples)) * 100)
    : 0;
  const remainingSamples = health
    ? Math.max(0, health.drift_min_samples - health.drift_window_size)
    : 0;

  return (
    <main style={{ padding: 'clamp(16px, 4vw, 32px)', maxWidth: '1200px', margin: '0 auto', color: '#cdd6f4' }}>
      <header
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'flex-start',
          gap: '16px',
          flexWrap: 'wrap',
          marginBottom: '24px',
        }}
      >
        <div>
          <h1 style={{ fontSize: '28px', fontWeight: 'bold', color: '#89dceb', marginBottom: '8px' }}>
            Model Intelligence
          </h1>
          <p style={{ color: '#a6adc8', fontSize: '14px' }}>
            Monitor the active churn-risk model, score real customer features, and track
            KS-based feature drift against the training baseline.
          </p>
        </div>

        <div style={{ display: 'flex', gap: '12px', alignItems: 'center', flexWrap: 'wrap' }}>
          {lastRefreshed && (
            <span style={{ fontSize: '12px', color: '#6c7086' }}>
              Updated {lastRefreshed.toLocaleTimeString()}
            </span>
          )}
          <button
            type="button"
            onClick={() => loadHealth()}
            disabled={healthLoading}
            style={{ ...secondaryButtonStyle, cursor: healthLoading ? 'not-allowed' : 'pointer' }}
          >
            {healthLoading ? 'Refreshing...' : '🔄 Refresh'}
          </button>
        </div>
      </header>

      {healthError && (
        <div role="alert" style={{ ...errorBannerStyle, marginBottom: '24px' }}>
          {healthError}
          <button
            type="button"
            onClick={() => loadHealth()}
            style={{ marginLeft: '12px', background: 'transparent', border: 'none', color: '#f38ba8', fontWeight: 'bold', cursor: 'pointer' }}
          >
            Retry
          </button>
        </div>
      )}

      {healthLoading && !health ? (
        <div style={{ ...cardStyle, textAlign: 'center', padding: '60px', color: '#a6adc8' }}>
          Loading model health...
        </div>
      ) : health ? (
        <>
          <section
            aria-label="Model metrics"
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))',
              gap: '16px',
              marginBottom: '24px',
            }}
          >
            <MetricCard label="Model version" value={`v${health.model_version}`} color="#89b4fa" />
            <MetricCard label="Accuracy" value={formatPercent(health.accuracy)} color="#a6e3a1" />
            <MetricCard label="F1 score" value={formatPercent(health.f1_score)} color="#cba6f7" />
            <MetricCard label="Training samples" value={health.training_samples.toLocaleString()} color="#f9e2af" />
            <MetricCard label="Features" value={String(health.feature_count)} color="#89dceb" />
            <MetricCard label="Trained at" value={formatDateTime(health.trained_at)} color="#fab387" />
          </section>

          <section style={{ ...cardStyle, marginBottom: '24px' }} aria-labelledby="drift-heading">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '12px', flexWrap: 'wrap', marginBottom: '16px' }}>
              <div>
                <h2 id="drift-heading" style={{ fontSize: '18px', fontWeight: 'bold', color: '#89dceb', marginBottom: '6px' }}>
                  Feature Drift Monitor
                </h2>
                <p style={{ color: '#a6adc8', fontSize: '13px' }}>
                  Two-sample Kolmogorov-Smirnov comparison of prediction traffic against the training baseline.
                </p>
              </div>
              <span
                style={{
                  display: 'inline-block',
                  padding: '5px 12px',
                  borderRadius: '999px',
                  border: `1px solid ${statusMeta.color}`,
                  backgroundColor: statusMeta.background,
                  color: statusMeta.color,
                  fontSize: '12px',
                  fontWeight: 'bold',
                }}
              >
                {statusMeta.label}
              </span>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: '12px', marginBottom: '16px' }}>
              <Stat label="KS statistic" value={health.latest_drift_score.toFixed(3)} color={statusMeta.color} />
              <Stat label="p-value" value={formatPValue(health.latest_drift_p_value)} color={statusMeta.color} />
              <Stat label="Threshold alpha" value={health.drift_alpha.toFixed(2)} />
              <Stat label="Sample window" value={`${health.drift_window_size} / ${health.drift_min_samples} min`} />
            </div>

            <div
              role="status"
              style={{
                ...warningBannerStyle,
                borderColor: statusMeta.color,
                color: statusMeta.color,
                backgroundColor: statusMeta.background,
                marginBottom: '16px',
              }}
            >
              {health.drift_status === 'insufficient_samples'
                ? `Drift scoring is warming up: ${health.drift_window_size} of ${health.drift_min_samples} minimum predictions collected${remainingSamples > 0 ? ` (${remainingSamples} remaining)` : ''}.`
                : health.drift_status === 'drift_detected'
                  ? `Drift detected: at least one feature has p < ${health.drift_alpha}. Review the feature-level results before relying on new predictions.`
                  : `No statistically significant drift detected at alpha = ${health.drift_alpha}. The latest window is consistent with the training baseline.`}
            </div>

            <div style={{ marginBottom: '20px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', gap: '8px', fontSize: '12px', color: '#a6adc8', marginBottom: '6px' }}>
                <span>Sample-window progress</span>
                <span>{health.drift_window_size} / {health.drift_min_samples} minimum</span>
              </div>
              <div
                role="progressbar"
                aria-label="Drift sample window progress"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(driftWindowProgress)}
                style={{ height: '8px', backgroundColor: '#11111b', borderRadius: '999px', overflow: 'hidden', border: '1px solid #313244' }}
              >
                <div
                  style={{
                    width: `${driftWindowProgress}%`,
                    height: '100%',
                    backgroundColor: statusMeta.color,
                    borderRadius: '999px',
                  }}
                />
              </div>
            </div>

            <h3 style={{ fontSize: '15px', fontWeight: 'bold', color: '#cdd6f4', marginBottom: '12px' }}>
              Per-feature KS statistics
            </h3>

            {featureDrifts.length === 0 ? (
              <div style={{ color: '#a6adc8', fontSize: '13px', padding: '20px', backgroundColor: '#11111b', borderRadius: '6px', border: '1px solid #313244' }}>
                {health.drift_status === 'insufficient_samples'
                  ? `Per-feature statistics will appear after ${health.drift_min_samples} predictions.`
                  : 'No per-feature drift statistics are available yet.'}
              </div>
            ) : (
              <div style={{ display: 'grid', gap: '14px' }}>
                {featureDrifts.map((stat) => {
                  const featureDrift = stat.drift_detected || stat.p_value < health.drift_alpha;
                  return (
                    <div key={stat.feature}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap', fontSize: '13px', marginBottom: '5px' }}>
                        <span style={{ color: '#cdd6f4', fontWeight: 'bold' }}>{humanizeFeature(stat.feature)}</span>
                        <span style={{ color: featureDrift ? '#f38ba8' : '#a6adc8', fontFamily: 'monospace' }}>
                          KS {stat.statistic.toFixed(3)} · p {formatPValue(stat.p_value)}
                        </span>
                      </div>
                      <div
                        role="progressbar"
                        aria-label={`${humanizeFeature(stat.feature)} drift statistic`}
                        aria-valuemin={0}
                        aria-valuemax={1}
                        aria-valuenow={stat.statistic}
                        aria-valuetext={`KS ${stat.statistic.toFixed(3)}, p-value ${formatPValue(stat.p_value)}`}
                        style={{ height: '8px', backgroundColor: '#11111b', borderRadius: '999px', overflow: 'hidden', border: '1px solid #313244' }}
                      >
                        <div
                          style={{
                            width: `${Math.min(100, Math.max(0, stat.statistic * 100))}%`,
                            height: '100%',
                            backgroundColor: featureDrift ? '#f38ba8' : '#a6e3a1',
                            borderRadius: '999px',
                          }}
                        />
                      </div>
                      <div style={{ fontSize: '11px', color: '#6c7086', marginTop: '4px' }}>
                        Baseline mean {stat.baseline_mean.toFixed(2)} → current mean {stat.current_mean.toFixed(2)}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            <div style={{ fontSize: '12px', color: '#6c7086', marginTop: '14px' }}>
              Last computed: {formatDateTime(health.latest_drift_computed_at)}
            </div>
          </section>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '24px' }}>
            <section style={cardStyle} aria-labelledby="prediction-heading">
              <h2 id="prediction-heading" style={{ fontSize: '18px', fontWeight: 'bold', color: '#89b4fa', marginBottom: '6px' }}>
                Score a Customer
              </h2>
              <p style={{ color: '#a6adc8', fontSize: '13px', marginBottom: '16px' }}>
                Submit one real feature record to the active model. The prediction is added to the drift window.
              </p>

              <form onSubmit={handlePrediction} noValidate>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '14px', marginBottom: '16px' }}>
                  <NumberField id="tenure_months" label="Tenure (months)" value={form.tenure_months} min={0} onChange={updateField} />
                  <NumberField id="monthly_charges" label="Monthly charges (USD)" value={form.monthly_charges} min={0} onChange={updateField} />
                  <NumberField id="total_charges" label="Total charges (USD)" value={form.total_charges} min={0} onChange={updateField} />
                  <NumberField id="support_calls" label="Support calls (90 days)" value={form.support_calls} min={0} max={1_000_000} step="1" onChange={updateField} />
                  <NumberField id="payment_delay_days" label="Payment delay (days)" value={form.payment_delay_days} min={0} onChange={updateField} />
                  <div>
                    <label htmlFor="contract_type" style={labelStyle}>Contract type</label>
                    <select
                      id="contract_type"
                      name="contract_type"
                      value={form.contract_type}
                      onChange={(event) => updateField('contract_type', event.target.value)}
                      style={{ ...inputStyle, cursor: 'pointer' }}
                    >
                      <option value="0">Month-to-month</option>
                      <option value="1">One year</option>
                      <option value="2">Two year</option>
                    </select>
                  </div>
                  <NumberField id="usage_growth" label="Usage growth (fraction)" value={form.usage_growth} step="0.01" onChange={updateField} />
                  <NumberField id="num_services" label="Number of services" value={form.num_services} min={0} max={1_000_000} step="1" onChange={updateField} />
                </div>

                {predictionValidationError && (
                  <div role="alert" style={{ ...errorBannerStyle, marginBottom: '14px' }}>
                    {predictionValidationError}
                  </div>
                )}
                {predictionError && (
                  <div role="alert" style={{ ...errorBannerStyle, marginBottom: '14px' }}>
                    {predictionError}
                  </div>
                )}

                <button
                  type="submit"
                  disabled={predictionLoading}
                  style={{
                    ...primaryButtonStyle,
                    backgroundColor: predictionLoading ? '#45475a' : '#89b4fa',
                    cursor: predictionLoading ? 'not-allowed' : 'pointer',
                  }}
                >
                  {predictionLoading ? 'Scoring...' : 'Score churn risk'}
                </button>
              </form>

              {prediction && (
                <div
                  aria-live="polite"
                  style={{
                    marginTop: '20px',
                    backgroundColor: '#11111b',
                    border: '1px solid #313244',
                    borderRadius: '8px',
                    padding: '20px',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
                    <div>
                      <div style={{ fontSize: '11px', color: '#a6adc8', textTransform: 'uppercase', letterSpacing: '0.5px' }}>
                        Churn probability
                      </div>
                      <div style={{ fontSize: '38px', fontWeight: 'bold', color: prediction.risk_label === 'high' ? '#f38ba8' : '#a6e3a1' }}>
                        {formatPercent(prediction.churn_probability)}
                      </div>
                    </div>
                    <span
                      style={{
                        padding: '6px 14px',
                        borderRadius: '999px',
                        border: `1px solid ${prediction.risk_label === 'high' ? '#f38ba8' : '#a6e3a1'}`,
                        backgroundColor: prediction.risk_label === 'high' ? 'rgba(243, 139, 168, 0.12)' : 'rgba(166, 227, 161, 0.12)',
                        color: prediction.risk_label === 'high' ? '#f38ba8' : '#a6e3a1',
                        fontWeight: 'bold',
                        fontSize: '13px',
                      }}
                    >
                      {prediction.risk_label.toUpperCase()} RISK
                    </span>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: '10px', marginTop: '16px' }}>
                    <Stat label="Decision threshold" value={formatPercent(prediction.threshold, 0)} />
                    <Stat label="Model version" value={`v${prediction.model_version}`} />
                    <Stat label="Drift status" value={driftStatusMeta(prediction.drift_status).label} color={driftStatusMeta(prediction.drift_status).color} />
                    <Stat label="Drift window" value={`${prediction.drift_window_size} samples`} />
                  </div>

                  <div style={{ fontSize: '12px', color: '#6c7086', marginTop: '12px' }}>
                    This is the active model's response for the submitted features; no prediction values are simulated.
                  </div>
                </div>
              )}
            </section>

            <section style={cardStyle} aria-labelledby="retrain-heading">
              <h2 id="retrain-heading" style={{ fontSize: '18px', fontWeight: 'bold', color: '#fab387', marginBottom: '6px' }}>
                Retrain Model
              </h2>
              <p style={{ color: '#a6adc8', fontSize: '13px', marginBottom: '16px' }}>
                Retraining fits a fresh model artifact, increments the version, and resets the process-local drift window.
              </p>

              {!health.retrain_enabled ? (
                <div role="status" style={warningBannerStyle}>
                  Retraining is disabled because <code>MODEL_ADMIN_TOKEN</code> is not configured on the API server.
                  Set it in <code>.env</code> and restart the API to enable this control.
                </div>
              ) : (
                <>
                  <div style={{ marginBottom: '16px' }}>
                    <label htmlFor="admin-token" style={labelStyle}>Admin bearer token</label>
                    <input
                      id="admin-token"
                      name="admin-token"
                      type="password"
                      value={adminToken}
                      onChange={(event) => setAdminToken(event.target.value)}
                      placeholder="Enter MODEL_ADMIN_TOKEN"
                      autoComplete="off"
                      style={inputStyle}
                    />
                    <div style={{ fontSize: '11px', color: '#6c7086', marginTop: '6px' }}>
                      Sent only to the retrain endpoint and not stored by the dashboard.
                    </div>
                  </div>

                  {retrainError && (
                    <div role="alert" style={{ ...errorBannerStyle, marginBottom: '14px' }}>
                      {retrainError}
                    </div>
                  )}
                  {retrainSuccess && (
                    <div role="status" style={{ ...successBannerStyle, marginBottom: '14px' }}>
                      {retrainSuccess}
                    </div>
                  )}

                  {!retrainConfirming ? (
                    <button
                      type="button"
                      onClick={handleReviewRetrain}
                      disabled={retrainLoading}
                      style={{ ...secondaryButtonStyle, cursor: retrainLoading ? 'not-allowed' : 'pointer' }}
                    >
                      Review retrain
                    </button>
                  ) : (
                    <div
                      style={{
                        border: '1px solid #f9e2af',
                        backgroundColor: 'rgba(249, 226, 175, 0.12)',
                        borderRadius: '6px',
                        padding: '16px',
                      }}
                    >
                      <div style={{ color: '#f9e2af', fontWeight: 'bold', marginBottom: '6px' }}>
                        Confirm retraining
                      </div>
                      <div style={{ color: '#cdd6f4', fontSize: '13px', marginBottom: '12px' }}>
                        This will replace model v{health.model_version} and reset the drift window. Continue?
                      </div>
                      <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          onClick={handleRetrain}
                          disabled={retrainLoading}
                          style={{
                            ...primaryButtonStyle,
                            backgroundColor: retrainLoading ? '#45475a' : '#f9e2af',
                            cursor: retrainLoading ? 'not-allowed' : 'pointer',
                          }}
                        >
                          {retrainLoading ? 'Retraining...' : 'Confirm retrain'}
                        </button>
                        <button
                          type="button"
                          onClick={() => setRetrainConfirming(false)}
                          disabled={retrainLoading}
                          style={{ ...secondaryButtonStyle, cursor: retrainLoading ? 'not-allowed' : 'pointer' }}
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}
                </>
              )}
            </section>
          </div>
          <ModelPortfolio />
        </>
      ) : (
        <div style={{ ...cardStyle, textAlign: 'center', padding: '60px', color: '#a6adc8' }}>
          Model health is unavailable. Check that the API is running and try refreshing.
        </div>
      )}
    </main>
  );
};
