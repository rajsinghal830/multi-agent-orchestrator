"""Train and compare real-data churn models on the UCI Iranian Churn dataset.

Example:
    cd backend
    python scripts/train_models.py --activate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ml import model_registry  # noqa: E402
from app.ml.training import TrainingConfig, train_models  # noqa: E402


def _summary(result: dict) -> dict:
    models = []
    for item in result.get("comparison", []):
        validation = item.get("validation_metrics") or {}
        test = item.get("test_metrics") or {}
        models.append(
            {
                "model_id": item.get("model_id"),
                "algorithm": item.get("algorithm"),
                "validation_pr_auc": validation.get("pr_auc"),
                "validation_roc_auc": validation.get("roc_auc"),
                "validation_f1": validation.get("f1"),
                "test_pr_auc": test.get("pr_auc"),
                "test_roc_auc": test.get("roc_auc"),
                "test_f1": test.get("f1"),
                "selected_as_champion": item.get("selected_as_champion"),
                "active": item.get("active"),
            }
        )
    return {
        "dataset": result.get("dataset"),
        "split": result.get("split"),
        "training_config": result.get("training_config"),
        "champion_model_id": result.get("champion_model_id"),
        "champion_reason": result.get("champion_reason"),
        "models": models,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activate", action="store_true", help="Activate the champion model.")
    parser.add_argument("--quick", action="store_true", help="Small smoke-run configuration.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional stratified row cap.")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--no-tune", action="store_true", help="Skip hyperparameter grids.")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--registry-dir", type=Path, default=None)
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional path for the full structured training report.",
    )
    args = parser.parse_args()

    if args.registry_dir:
        model_registry.configure_registry_dir(args.registry_dir)

    config = TrainingConfig(
        cv_folds=args.cv_folds,
        tune=not args.no_tune,
        quick=args.quick,
        max_rows=args.max_rows,
        n_jobs=args.n_jobs,
        activate=args.activate,
    )
    result = train_models(config)

    output_path = args.json_output
    if output_path is None:
        output_path = model_registry.REGISTRY_DIR / "training_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    print(json.dumps(_summary(result), indent=2))
    print(f"\nFull structured report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
