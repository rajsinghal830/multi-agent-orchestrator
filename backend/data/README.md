# Real-World Churn Dataset

This directory contains the reproducible real-data pipeline input for the Model
Intelligence dashboard. It is separate from the synthetic churn demo model in
`backend/app/tools/predictive_ml.py`; synthetic data is never used as a fallback
when the real dataset is missing.

## Source and license

- **Dataset:** Iranian Churn
- **Publisher:** UCI Machine Learning Repository
- **Dataset page:** <https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset>
- **Download:** <https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip>
- **DOI:** [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z)
- **License:** CC BY 4.0
- **Citation:** Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository.
  <https://doi.org/10.24432/C5JW3Z>.

The dataset is redistributed here under CC BY 4.0 with attribution. See the
repository `LICENSE` for the project's software license.

## Files

- `raw/iranian_churn.csv` - extracted UCI CSV, SHA-256
  `90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1`.
- `raw/dataset_metadata.json` - generated download/checksum metadata.
- `model_registry/` - generated real-model registry, artifacts, drift baselines,
  comparison report, and training report. This directory is gitignored.

Download or verify the dataset:

```bash
cd backend
python scripts/download_dataset.py
```

Force a fresh download and checksum verification:

```bash
python scripts/download_dataset.py --force
```

## Dataset statistics

- Raw shape: **3,150 rows x 14 columns**
- Exact duplicate rows: **300**
- Shape after de-duplication: **2,850 rows x 14 columns**
- Missing values: **0**
- Target: `churn` (`0` = retained, `1` = churned)
- Raw class distribution: **2,655 retained / 495 churned** (15.7% churn)
- De-duplicated distribution: **2,404 retained / 446 churned**
- Features: **13** (9 numeric, 4 categorical/ordinal)
- File size: **131,728 bytes**

The loader validates dtypes, ranges, categories, and the binary target, then
drops exact duplicate rows. Missing values are handled inside the
training-only preprocessing pipeline, not in the dataset loader.

## Features

| Feature | Type | Description |
| --- | --- | --- |
| `call_failure` | numeric | Number of call failures |
| `complains` | categorical 0/1 | Whether the customer complained |
| `subscription_length` | numeric | Subscription length in months |
| `charge_amount` | ordinal numeric | Charge amount band, lowest to highest |
| `seconds_of_use` | numeric | Total seconds of use |
| `frequency_of_use` | numeric | Number of times the service was used |
| `frequency_of_sms` | numeric | Number of SMS messages |
| `distinct_called_numbers` | numeric | Number of distinct called numbers |
| `age_group` | ordinal categorical 1-5 | Age group, younger to older |
| `tariff_plan` | categorical 1/2 | 1 = pay-as-you-go, 2 = contractual |
| `status` | categorical 1/2 | 1 = active, 2 = non-active |
| `age` | numeric | Customer age in years |
| `customer_value` | numeric | Calculated customer value |
| `churn` | target 0/1 | End-of-window churn label |

## Target and evaluation

The positive class is churn (`1`). Because churn is the minority class, the
pipeline uses class weights, stratified splits, and PR-AUC as the primary model
selection metric. Accuracy is reported but is not used alone.

## Data leakage review

- `churn` is excluded from every feature matrix.
- No customer identifier column is present in the released dataset.
- `status` may describe account state near or after the churn window. It is a
  documented dataset field, but its temporal definition is ambiguous; treat it
  as a leakage risk and ablate it before production use.
- `complains` is documented as a first-nine-month aggregate but is strongly
  associated with churn.
- `customer_value` is a calculated field; verify its production definition
  before relying on it.
- All non-churn fields are documented as first-nine-month aggregates, while the
  churn label describes an end-of-twelve-month state with a three-month
  planning gap.

## Known limitations

- Single telecom provider and a small, dated sample.
- Only a twelve-month observation window; no timestamps.
- Class imbalance and 300 exact duplicate rows in the release.
- Ordinal and integer encodings are coarse.
- `status` temporal ambiguity and calculated `customer_value`.
- Not suitable as a production credit, retention, or eligibility decision
  system without external validation, monitoring, and governance.

## Synthetic demo model

The existing synthetic model is intentionally retained as a separate demo:

- Model id: `synthetic-demo`
- Artifact: `backend/app/tools/artifacts/churn_risk_model.pkl`
- Features: tenure, monthly charges, total charges, support calls, payment
  delay, contract type, usage growth, and number of services.

Synthetic features are **not** mapped to Iranian Churn columns. The two model
families are reported separately and must not be compared as if they shared a
dataset.
