"""
src/ingest/download_pdfs.py
----------------------------
Download PDFs for all papers in metadata.jsonl to data/raw_pdfs/.

Features
--------
- Skips already-downloaded PDFs (idempotent).
- Retries with exponential backoff via tenacity.
- Logs failures to data/raw/download_failures.jsonl.
- Rate-limited between downloads.
- CLI: ``python -m src.ingest.download_pdfs``
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import requests
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ helpers


def _load_metadata(metadata_file: Path) -> list[dict[str, Any]]:
    """Load all records from metadata.jsonl."""
    records: list[dict[str, Any]] = []
    if not metadata_file.exists():
        logger.warning("Metadata file not found: %s", metadata_file)
        return records
    with metadata_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    logger.warning("Skipping malformed line: %s", exc)
    return records


def _make_downloader(retries: int, retry_delay: float, backoff: float):
    """Return a tenacity-decorated download function with configured retry params."""

    @retry(
        retry=retry_if_exception_type((requests.RequestException, IOError)),
        stop=stop_after_attempt(retries),
        wait=wait_exponential(multiplier=retry_delay, min=retry_delay, max=60),
        reraise=True,
    )
    def _download(url: str, dest: Path) -> None:
        """Download *url* to *dest* using streaming."""
        headers = {"User-Agent": "arxiv-rag-research-tool/1.0"}
        response = requests.get(url, headers=headers, stream=True, timeout=60)
        response.raise_for_status()

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        try:
            with tmp.open("wb") as fh:
                for chunk in response.iter_content(chunk_size=65536):
                    fh.write(chunk)
            tmp.rename(dest)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    return _download


# ------------------------------------------------------------------ main fn


def download_pdfs(
    cfg: dict[str, Any] | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Download PDFs for all papers in metadata.jsonl.

    Args:
        cfg: Parsed config dict. Loaded from file if None.
        dry_run: If True, skip actual HTTP requests (for testing).

    Returns:
        Summary dict with download counts.
    """
    if cfg is None:
        cfg = load_config()

    paths_cfg = cfg["paths"]
    pdf_cfg = cfg["pdf"]

    metadata_file = Path(paths_cfg["metadata_file"])
    raw_pdfs_dir = Path(paths_cfg["raw_pdfs_dir"])
    failures_file = Path(paths_cfg["failures_file"])

    raw_pdfs_dir.mkdir(parents=True, exist_ok=True)
    failures_file.parent.mkdir(parents=True, exist_ok=True)

    retries: int = pdf_cfg["retries"]
    retry_delay: float = float(pdf_cfg["retry_delay_seconds"])
    backoff: float = float(pdf_cfg["retry_backoff"])
    delay: float = float(pdf_cfg["delay_seconds"])

    records = _load_metadata(metadata_file)
    logger.info("Loaded %d paper records", len(records))

    _download = _make_downloader(retries, retry_delay, backoff)

    downloaded = 0
    skipped = 0
    failed = 0
    failures: list[dict[str, Any]] = []

    for record in records:
        arxiv_id: str = record["arxiv_id"]
        pdf_url: str = record.get("pdf_url") or f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        dest = raw_pdfs_dir / f"{arxiv_id}.pdf"

        if dest.exists() and dest.stat().st_size > 1024:
            logger.debug("Skipping existing PDF: %s", arxiv_id)
            skipped += 1
            continue

        if not pdf_url:
            logger.warning("No pdf_url for %s, skipping", arxiv_id)
            failures.append({"arxiv_id": arxiv_id, "reason": "no_pdf_url"})
            failed += 1
            continue

        if dry_run:
            logger.info("[dry_run] Would download %s -> %s", pdf_url, dest)
            downloaded += 1
            continue

        logger.info("Downloading %s ...", arxiv_id)
        try:
            _download(pdf_url, dest)
            logger.info("  OK  %s  (%.1f KB)", arxiv_id, dest.stat().st_size / 1024)
            downloaded += 1
        except (RetryError, Exception) as exc:  # noqa: BLE001
            logger.error("  FAIL  %s: %s", arxiv_id, exc)
            failures.append({"arxiv_id": arxiv_id, "pdf_url": pdf_url, "error": str(exc)})
            failed += 1

        time.sleep(delay)

    # Append failures
    if failures and not dry_run:
        with failures_file.open("a", encoding="utf-8") as fh:
            for f in failures:
                fh.write(json.dumps(f) + "\n")
        logger.info("Logged %d failures to %s", len(failures), failures_file)

    summary = {
        "total_records": len(records),
        "downloaded": downloaded,
        "skipped_existing": skipped,
        "failed": failed,
    }
    logger.info("Download summary: %s", summary)
    return summary


def main() -> None:
    """CLI entry point."""
    setup_logging()
    cfg = load_config()
    download_pdfs(cfg)


if __name__ == "__main__":
    main()
