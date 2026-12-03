"""
src/ingest/run_all.py
----------------------
Orchestrator for Stage 1: runs fetch -> download -> parse in sequence
and writes a summary report to results/ingestion_report.json.

CLI: ``python -m src.ingest.run_all``
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from src.ingest.download_pdfs import download_pdfs
from src.ingest.fetch_arxiv import fetch_papers
from src.ingest.parse_pdf import parse_all_pdfs
from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)


def run_all(
    cfg: dict[str, Any] | None = None,
    *,
    overwrite_parse: bool = False,
) -> dict[str, Any]:
    """Run the full ingestion pipeline and return an aggregate summary.

    Args:
        cfg: Config dict. Loaded from file if None.
        overwrite_parse: Re-parse existing parsed JSON files if True.

    Returns:
        Summary dict written to results/ingestion_report.json.
    """
    if cfg is None:
        cfg = load_config()

    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(cfg["paths"]["ingestion_report"])

    t0 = time.time()

    # ---- Stage 1a: Fetch metadata ----
    logger.info("=" * 60)
    logger.info("STEP 1 / 3  — Fetching arXiv metadata")
    logger.info("=" * 60)
    fetch_summary = fetch_papers(cfg)

    # ---- Stage 1b: Download PDFs ----
    logger.info("=" * 60)
    logger.info("STEP 2 / 3  — Downloading PDFs")
    logger.info("=" * 60)
    download_summary = download_pdfs(cfg)

    # ---- Stage 1c: Parse PDFs ----
    logger.info("=" * 60)
    logger.info("STEP 3 / 3  — Parsing PDFs")
    logger.info("=" * 60)
    parse_summary = parse_all_pdfs(cfg, overwrite=overwrite_parse)

    elapsed = round(time.time() - t0, 1)

    report: dict[str, Any] = {
        "elapsed_seconds": elapsed,
        "fetch": fetch_summary,
        "download": download_summary,
        "parse": parse_summary,
        # Flattened key metrics for quick scanning
        "total_metadata": fetch_summary["total_in_file"],
        "pdfs_downloaded": download_summary["downloaded"],
        "pdfs_skipped": download_summary["skipped_existing"],
        "pdfs_failed": download_summary["failed"],
        "papers_parsed": parse_summary["newly_parsed"] + parse_summary["skipped_existing"],
        "parse_failures": parse_summary["failed"],
        "avg_sections_per_paper": parse_summary["avg_sections_per_paper"],
        "pct_papers_with_4plus_sections": parse_summary["pct_papers_with_good_sections"],
    }

    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    logger.info("=" * 60)
    logger.info("Ingestion complete in %.1fs. Report -> %s", elapsed, report_path)
    logger.info("  Metadata records : %d", report["total_metadata"])
    logger.info("  PDFs downloaded  : %d", report["pdfs_downloaded"])
    logger.info("  PDFs failed      : %d", report["pdfs_failed"])
    logger.info("  Papers parsed    : %d", report["papers_parsed"])
    logger.info("  Avg sections     : %.2f", report["avg_sections_per_paper"])
    logger.info("  Good parse %%     : %.1f%%", report["pct_papers_with_4plus_sections"])
    logger.info("=" * 60)

    return report


def main() -> None:
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Run full Stage 1 arXiv ingestion")
    parser.add_argument(
        "--overwrite-parse",
        action="store_true",
        help="Re-parse PDFs even if parsed JSON already exists",
    )
    args = parser.parse_args()
    setup_logging()
    run_all(overwrite_parse=args.overwrite_parse)


if __name__ == "__main__":
    main()
