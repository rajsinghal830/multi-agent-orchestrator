"""Reproducibly download and validate the UCI Iranian Churn dataset.

The script downloads the official UCI archive, verifies its SHA-256 checksum,
extracts the CSV, verifies the CSV checksum, and writes dataset metadata. It
never falls back to synthetic data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.dataset import (  # noqa: E402
    DATASET_CITATION,
    DATASET_DOI,
    DATASET_DOWNLOAD_URL,
    DATASET_EXPECTED_SHA256,
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_NAME,
    DATASET_URL,
    DEFAULT_DATASET_PATH,
    compute_sha256,
)

ARCHIVE_SHA256 = "696c3a1812267980751f30d19193a1b430ac4ad76172bb089e664c96813ead66"
ARCHIVE_MEMBER = "Customer Churn.csv"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "multi-agent-orchestrator-dataset/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def download_dataset(
    *,
    output: Path = DEFAULT_DATASET_PATH,
    force: bool = False,
    verify_archive: bool = True,
) -> dict:
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists() and not force:
        checksum = compute_sha256(output)
        if checksum == DATASET_EXPECTED_SHA256:
            print(f"Dataset already present and verified: {output}")
            _write_metadata(output, checksum, archive_verified=True, downloaded=False)
            return _metadata(output, checksum, archive_verified=True, downloaded=False)
        raise RuntimeError(
            f"Existing dataset checksum does not match the UCI release: {output}. "
            "Use --force to re-download."
        )

    with tempfile.TemporaryDirectory(prefix="iranian-churn-") as temporary:
        archive_path = Path(temporary) / "iranian_churn.zip"
        print(f"Downloading {DATASET_DOWNLOAD_URL}")
        _download(DATASET_DOWNLOAD_URL, archive_path)
        archive_checksum = _sha256(archive_path)
        if verify_archive and archive_checksum != ARCHIVE_SHA256:
            raise RuntimeError(
                "Downloaded archive checksum does not match the expected UCI release. "
                f"Expected {ARCHIVE_SHA256}, got {archive_checksum}."
            )

        with zipfile.ZipFile(archive_path) as archive:
            names = {Path(name).name: name for name in archive.namelist()}
            if ARCHIVE_MEMBER not in names:
                raise RuntimeError(
                    f"Archive does not contain {ARCHIVE_MEMBER!r}. "
                    f"Members: {sorted(names)}"
                )
            extracted = Path(temporary) / ARCHIVE_MEMBER
            with archive.open(names[ARCHIVE_MEMBER]) as source, extracted.open("wb") as target:
                shutil.copyfileobj(source, target)

        checksum = compute_sha256(extracted)
        if checksum != DATASET_EXPECTED_SHA256:
            raise RuntimeError(
                "Extracted CSV checksum does not match the expected UCI release. "
                f"Expected {DATASET_EXPECTED_SHA256}, got {checksum}."
            )
        shutil.copyfile(extracted, output)

    print(f"Verified dataset written to {output}")
    _write_metadata(output, checksum, archive_verified=True, downloaded=True)
    return _metadata(output, checksum, archive_verified=True, downloaded=True)


def _metadata(
    output: Path,
    checksum: str,
    *,
    archive_verified: bool,
    downloaded: bool,
) -> dict:
    return {
        "dataset_id": DATASET_ID,
        "dataset_name": DATASET_NAME,
        "source": DATASET_URL,
        "download_url": DATASET_DOWNLOAD_URL,
        "doi": DATASET_DOI,
        "license": DATASET_LICENSE,
        "citation": DATASET_CITATION,
        "file_name": output.name,
        "size_bytes": output.stat().st_size,
        "checksum_sha256": checksum,
        "expected_checksum_sha256": DATASET_EXPECTED_SHA256,
        "checksum_verified": checksum == DATASET_EXPECTED_SHA256,
        "archive_checksum_verified": archive_verified,
        "downloaded": downloaded,
    }


def _write_metadata(
    output: Path,
    checksum: str,
    *,
    archive_verified: bool,
    downloaded: bool,
) -> None:
    metadata_path = output.parent / "dataset_metadata.json"
    metadata_path.write_text(
        json.dumps(
            _metadata(output, checksum, archive_verified=archive_verified, downloaded=downloaded),
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    parser.add_argument(
        "--skip-archive-checksum",
        action="store_true",
        help="Skip the archive checksum check (the CSV is still verified).",
    )
    args = parser.parse_args()
    try:
        download_dataset(
            output=args.output,
            force=args.force,
            verify_archive=not args.skip_archive_checksum,
        )
    except Exception as exc:
        print(f"Dataset download failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
