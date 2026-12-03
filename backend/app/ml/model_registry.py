"""Local model registry with atomic artifacts and safe, allow-listed loading."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import joblib

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_DIR = BACKEND_ROOT / "data" / "model_registry"

REGISTRY_DIR = Path(os.getenv("REAL_MODEL_REGISTRY_DIR", str(DEFAULT_REGISTRY_DIR)))
REGISTRY_FILE = REGISTRY_DIR / "registry.json"
COMPARISON_FILE = REGISTRY_DIR / "comparison.json"
ARTIFACTS_DIR = REGISTRY_DIR / "artifacts"
DRIFT_DIR = REGISTRY_DIR / "drift"
REGISTRY_LOCK_FILE = REGISTRY_DIR / ".registry.lock"
TRAINING_LOCK_FILE = REGISTRY_DIR / ".training.lock"

_PROCESS_LOCK = threading.RLock()
_ARTIFACT_CACHE: Dict[str, tuple[str, Any]] = {}
_ARTIFACT_CACHE_LOCK = threading.RLock()

SELECTION_METRIC = "validation_pr_auc"

_MODEL_RUNTIME_LIBRARIES = (
    "scikit-learn",
    "numpy",
    "pandas",
    "scipy",
    "joblib",
    "xgboost",
    "lightgbm",
)


def _distribution_version(*names: str) -> str:
    for name in names:
        try:
            return importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            continue
    return "unknown"


def current_library_versions() -> Dict[str, str]:
    """Return the runtime versions that must match a persisted pipeline."""
    return {
        "python": platform.python_version(),
        "scikit-learn": _distribution_version("scikit-learn"),
        "numpy": _distribution_version("numpy"),
        "pandas": _distribution_version("pandas"),
        "scipy": _distribution_version("scipy"),
        "joblib": _distribution_version("joblib"),
        # xgboost-cpu provides the xgboost module but a different distribution name.
        "xgboost": _distribution_version("xgboost", "xgboost-cpu"),
        "lightgbm": _distribution_version("lightgbm"),
    }


def _validate_artifact_versions(
    model_id: str,
    artifact_versions: Any,
    runtime_versions: Dict[str, str],
) -> None:
    if not isinstance(artifact_versions, dict):
        raise ModelArtifactError(
            f"Model '{model_id}' is missing dependency version metadata. "
            "Retrain the model with the current environment."
        )
    mismatches = []
    for name in _MODEL_RUNTIME_LIBRARIES:
        expected = artifact_versions.get(name)
        actual = runtime_versions.get(name)
        if not expected or not actual:
            mismatches.append(f"{name}: artifact={expected or 'missing'}, runtime={actual or 'missing'}")
        elif expected != actual:
            mismatches.append(f"{name}: artifact={expected}, runtime={actual}")
    if mismatches:
        raise ModelArtifactError(
            f"Model '{model_id}' was trained with incompatible library versions "
            f"({'; '.join(mismatches)}). Retrain the model in this environment."
        )


class ModelRegistryError(RuntimeError):
    """Base error for model registry operations."""


class ModelNotFoundError(ModelRegistryError):
    """Raised when a model id is not registered."""


class ModelArtifactError(ModelRegistryError):
    """Raised when an artifact is missing, unregistered, or fails checksum."""


class RegistryLockTimeout(ModelRegistryError):
    """Raised when the registry lock cannot be acquired."""


class TrainingInProgressError(ModelRegistryError):
    """Raised when another training run currently owns the training lock."""


def configure_registry_dir(path: str | Path) -> None:
    """Point the registry at a new directory (used by tests and tooling)."""
    global REGISTRY_DIR, REGISTRY_FILE, COMPARISON_FILE, ARTIFACTS_DIR, DRIFT_DIR
    global REGISTRY_LOCK_FILE, TRAINING_LOCK_FILE
    REGISTRY_DIR = Path(path).expanduser().resolve()
    REGISTRY_FILE = REGISTRY_DIR / "registry.json"
    COMPARISON_FILE = REGISTRY_DIR / "comparison.json"
    ARTIFACTS_DIR = REGISTRY_DIR / "artifacts"
    DRIFT_DIR = REGISTRY_DIR / "drift"
    REGISTRY_LOCK_FILE = REGISTRY_DIR / ".registry.lock"
    TRAINING_LOCK_FILE = REGISTRY_DIR / ".training.lock"
    clear_artifact_cache()


def ensure_registry_dirs() -> None:
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DRIFT_DIR.mkdir(parents=True, exist_ok=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f"{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except Exception:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


def _read_json(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelRegistryError(f"Could not read {path.name}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ModelRegistryError(f"{path.name} must contain a JSON object.")
    return payload


def _acquire_file_lock(
    path: Path,
    *,
    timeout: float,
    stale_after_seconds: float,
) -> None:
    ensure_registry_dirs()
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(f"pid={os.getpid()}\ncreated={_utc_now()}\n")
            return
        except FileExistsError:
            try:
                age = time.time() - path.stat().st_mtime
                if age > stale_after_seconds:
                    path.unlink(missing_ok=True)
                    continue
            except OSError:
                continue
            if time.monotonic() >= deadline:
                raise RegistryLockTimeout(
                    f"Timed out waiting for lock {path.name}."
                )
            time.sleep(0.1)


def _release_file_lock(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


@contextmanager
def registry_lock(
    *,
    timeout: float = 30.0,
    stale_after_seconds: float = 3600.0,
) -> Iterator[None]:
    """Serialize registry reads/writes across threads and processes."""
    with _PROCESS_LOCK:
        _acquire_file_lock(
            REGISTRY_LOCK_FILE,
            timeout=timeout,
            stale_after_seconds=stale_after_seconds,
        )
        try:
            yield
        finally:
            _release_file_lock(REGISTRY_LOCK_FILE)


@contextmanager
def training_lock(
    *,
    timeout: float = 0.0,
    stale_after_seconds: float = 6 * 3600.0,
) -> Iterator[None]:
    """Prevent concurrent full-training runs.

    The API uses a zero timeout so a competing request fails fast with 409
    instead of waiting for a long training job.
    """
    try:
        _acquire_file_lock(
            TRAINING_LOCK_FILE,
            timeout=timeout,
            stale_after_seconds=stale_after_seconds,
        )
    except RegistryLockTimeout as exc:
        raise TrainingInProgressError(
            "Another model training run is already in progress."
        ) from exc
    try:
        yield
    finally:
        _release_file_lock(TRAINING_LOCK_FILE)


def load_registry() -> Dict[str, Any]:
    default = {
        "schema_version": 1,
        "models": {},
        "active_model_id": None,
        "updated_at": None,
    }
    registry = _read_json(REGISTRY_FILE, default)
    registry.setdefault("schema_version", 1)
    registry.setdefault("models", {})
    registry.setdefault("active_model_id", None)
    if not isinstance(registry["models"], dict):
        raise ModelRegistryError("Registry 'models' must be an object.")
    return registry


def save_registry(registry: Dict[str, Any]) -> None:
    registry["updated_at"] = _utc_now()
    _atomic_write_json(REGISTRY_FILE, registry)


def _public_metrics(metadata: Dict[str, Any]) -> Dict[str, Any]:
    metrics = metadata.get("test_metrics") or metadata.get("validation_metrics") or {}
    return {
        key: metrics.get(key)
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
    }


def public_model_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Strip filesystem paths and internal artifact details from metadata."""
    schema = metadata.get("feature_schema") or []
    return {
        "model_id": metadata["model_id"],
        "model_name": metadata.get("model_name", metadata["model_id"]),
        "version": int(metadata.get("version", 1)),
        "algorithm": metadata.get("algorithm", "unknown"),
        "dataset_name": metadata.get("dataset_name", "unknown"),
        "dataset_checksum_sha256": metadata.get("dataset_checksum_sha256"),
        "real_data": bool(metadata.get("real_data", True)),
        "active": bool(metadata.get("active", False)),
        "threshold": float(metadata.get("threshold", 0.5)),
        "trained_at": metadata.get("trained_at"),
        "feature_count": len(schema),
        "selection_metric": metadata.get("selection_metric", SELECTION_METRIC),
        "selected_as_champion": bool(metadata.get("selected_as_champion", False)),
        "metrics_summary": _public_metrics(metadata),
        "dataset_split": metadata.get("dataset_split", {}),
    }


def get_model_metadata(model_id: str) -> Dict[str, Any]:
    registry = load_registry()
    metadata = registry["models"].get(model_id)
    if not isinstance(metadata, dict):
        raise ModelNotFoundError(f"Model '{model_id}' is not registered.")
    return metadata


def get_public_model_metadata(model_id: str) -> Dict[str, Any]:
    return public_model_metadata(get_model_metadata(model_id))


def get_active_model_id() -> Optional[str]:
    registry = load_registry()
    active = registry.get("active_model_id")
    if isinstance(active, str) and active in registry["models"]:
        return active
    return None


def list_models(*, public: bool = True) -> List[Dict[str, Any]]:
    registry = load_registry()
    models = []
    for metadata in registry["models"].values():
        if not isinstance(metadata, dict):
            continue
        models.append(public_model_metadata(metadata) if public else metadata)
    models.sort(key=lambda item: (item.get("trained_at") or "", item["model_id"]), reverse=True)
    return models


def get_comparison() -> Dict[str, Any]:
    if COMPARISON_FILE.exists():
        payload = _read_json(COMPARISON_FILE, {})
    else:
        payload = {}
    registry = load_registry()
    active_id = registry.get("active_model_id")
    models = payload.get("models")
    if not isinstance(models, list):
        models = []
        for metadata in registry["models"].values():
            if not isinstance(metadata, dict):
                continue
            models.append(
                {
                    "model_id": metadata["model_id"],
                    "model_name": metadata.get("model_name", metadata["model_id"]),
                    "algorithm": metadata.get("algorithm", "unknown"),
                    "validation_metrics": metadata.get("validation_metrics", {}),
                    "test_metrics": metadata.get("test_metrics", {}),
                    "cv_metrics": metadata.get("cv_metrics", {}),
                    "training_duration_seconds": metadata.get("training_duration_seconds"),
                    "prediction_latency_ms": metadata.get("prediction_latency_ms"),
                    "threshold": metadata.get("threshold", 0.5),
                    "trained_at": metadata.get("trained_at"),
                    "active": metadata.get("active", False),
                }
            )
    for item in models:
        item["active"] = item.get("model_id") == active_id
    models.sort(
        key=lambda item: (item.get("validation_metrics") or {}).get("pr_auc") or 0.0,
        reverse=True,
    )
    return {
        "generated_at": payload.get("generated_at") or registry.get("updated_at"),
        "selection_metric": SELECTION_METRIC,
        "champion_model_id": payload.get("champion_model_id"),
        "active_model_id": active_id,
        "models": models,
    }


def _update_comparison(
    *,
    model_id: str,
    comparison_entry: Dict[str, Any],
    champion_model_id: Optional[str],
) -> None:
    existing = get_comparison()
    entries = [
        item
        for item in existing.get("models", [])
        if item.get("model_id") != model_id
    ]
    entries.append(comparison_entry)
    payload = {
        "generated_at": _utc_now(),
        "selection_metric": SELECTION_METRIC,
        "champion_model_id": champion_model_id or existing.get("champion_model_id"),
        "models": entries,
    }
    _atomic_write_json(COMPARISON_FILE, payload)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_joblib_dump(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f"{path.stem}.",
        suffix=".tmp",
    )
    os.close(fd)
    try:
        joblib.dump(payload, temporary_name, compress=3)
        os.replace(temporary_name, path)
    except Exception:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


def save_model(
    *,
    metadata: Dict[str, Any],
    pipeline: Any,
    drift_baseline: Dict[str, Any],
    comparison_entry: Dict[str, Any],
    activate: bool = True,
    champion_model_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically persist a model bundle and update the registry."""
    ensure_registry_dirs()
    model_id = metadata["model_id"]
    if not model_id or "/" in model_id or "\\" in model_id:
        raise ModelRegistryError("Invalid model id.")

    with registry_lock():
        registry = load_registry()
        if model_id in registry["models"]:
            raise ModelRegistryError(f"Model '{model_id}' already exists.")

        artifact_file = f"{model_id}.joblib"
        artifact_path = ARTIFACTS_DIR / artifact_file
        bundle = {
            "model_id": model_id,
            "version": metadata.get("version", 1),
            "algorithm": metadata.get("algorithm"),
            "feature_schema": metadata.get("feature_schema"),
            "library_versions": current_library_versions(),
            "pipeline": pipeline,
        }
        _atomic_joblib_dump(bundle, artifact_path)
        artifact_sha = _sha256_file(artifact_path)

        record = dict(metadata)
        record["artifact_file"] = artifact_file
        record["artifact_sha256"] = artifact_sha
        record["library_versions"] = bundle["library_versions"]
        record["real_data"] = True
        record["active"] = bool(activate)

        if activate:
            for existing in registry["models"].values():
                if isinstance(existing, dict):
                    existing["active"] = False
            registry["active_model_id"] = model_id
        registry["models"][model_id] = record
        save_registry(registry)

        drift_payload = dict(drift_baseline)
        drift_payload["model_id"] = model_id
        drift_payload["model_version"] = record.get("version", 1)
        _atomic_write_json(DRIFT_DIR / f"{model_id}.json", drift_payload)

        entry = dict(comparison_entry)
        entry["model_id"] = model_id
        entry["active"] = bool(activate)
        _update_comparison(
            model_id=model_id,
            comparison_entry=entry,
            champion_model_id=champion_model_id or model_id,
        )

    return public_model_metadata(record)


def activate_model(model_id: str) -> Dict[str, Any]:
    """Mark a registered model active without modifying its artifact."""
    with registry_lock():
        registry = load_registry()
        if model_id not in registry["models"]:
            raise ModelNotFoundError(f"Model '{model_id}' is not registered.")
        for metadata in registry["models"].values():
            if isinstance(metadata, dict):
                metadata["active"] = False
        registry["models"][model_id]["active"] = True
        registry["active_model_id"] = model_id
        save_registry(registry)
        metadata = registry["models"][model_id]

    return public_model_metadata(metadata)


def load_pipeline(model_id: str) -> Any:
    """Load a registered artifact after path and checksum allow-list checks.

    This deliberately refuses artifacts that are not registered, whose path is
    outside the registry artifact directory, or whose checksum differs from the
    registry record. It does not make arbitrary third-party pickle files safe.
    """
    metadata = get_model_metadata(model_id)
    artifact_file = str(metadata.get("artifact_file") or "")
    if not artifact_file or Path(artifact_file).name != artifact_file:
        raise ModelArtifactError("Artifact path is not an allow-listed filename.")

    artifact_path = (ARTIFACTS_DIR / artifact_file).resolve()
    allowed_root = ARTIFACTS_DIR.resolve()
    if artifact_path.parent != allowed_root:
        raise ModelArtifactError("Artifact resolves outside the registry directory.")
    if not artifact_path.exists():
        raise ModelArtifactError("Registered model artifact is missing.")

    expected_sha = metadata.get("artifact_sha256")
    if not expected_sha:
        raise ModelArtifactError("Registry record is missing an artifact checksum.")
    actual_sha = _sha256_file(artifact_path)
    if actual_sha != expected_sha:
        raise ModelArtifactError("Model artifact checksum does not match the registry.")

    with _ARTIFACT_CACHE_LOCK:
        cached = _ARTIFACT_CACHE.get(model_id)
        if cached and cached[0] == expected_sha:
            return cached[1]

    try:
        payload = joblib.load(artifact_path)
    except Exception as exc:
        raise ModelArtifactError(
            f"Model '{model_id}' artifact could not be loaded. It may have been "
            "trained with incompatible library versions; retrain it in this environment."
        ) from exc
    if not isinstance(payload, dict) or "pipeline" not in payload:
        raise ModelArtifactError("Artifact does not contain a model pipeline.")
    if payload.get("model_id") != model_id:
        raise ModelArtifactError("Artifact model id does not match the registry.")
    _validate_artifact_versions(
        model_id,
        payload.get("library_versions"),
        current_library_versions(),
    )
    pipeline = payload["pipeline"]
    if not hasattr(pipeline, "predict_proba"):
        raise ModelArtifactError("Artifact pipeline cannot produce probabilities.")

    with _ARTIFACT_CACHE_LOCK:
        _ARTIFACT_CACHE[model_id] = (expected_sha, pipeline)
    return pipeline


def clear_artifact_cache() -> None:
    with _ARTIFACT_CACHE_LOCK:
        _ARTIFACT_CACHE.clear()


def registry_summary() -> Dict[str, Any]:
    registry = load_registry()
    return {
        "model_count": len(registry["models"]),
        "active_model_id": registry.get("active_model_id"),
        "updated_at": registry.get("updated_at"),
    }


def _unused_sentinel() -> None:
    # Kept deliberately empty; importing this module must not create files.
    return None
