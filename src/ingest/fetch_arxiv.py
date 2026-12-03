"""
src/ingest/fetch_arxiv.py
--------------------------
Fetch arXiv paper metadata for PEFT-related queries and save to
data/raw/metadata.jsonl.

Features
--------
- Resumable / idempotent: skips arxiv_ids already in the output file.
- Rate-limited: configurable delay between API calls.
- Deduplication across queries.
- CLI: ``python -m src.ingest.fetch_arxiv``
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import arxiv

from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)


@dataclass
class PaperMetadata:
    """Schema for a single arXiv paper record."""

    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    published: str          # ISO-8601 date string
    updated: str            # ISO-8601 date string
    categories: list[str]
    pdf_url: str
    primary_category: str
    query: str = ""         # which query surfaced this paper


def _load_existing_ids(metadata_file: Path) -> set[str]:
    """Return the set of arxiv_ids already saved to the metadata file."""
    existing: set[str] = set()
    if not metadata_file.exists():
        return existing
    with metadata_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                existing.add(record["arxiv_id"])
            except (json.JSONDecodeError, KeyError):
                pass
    logger.info("Found %d existing records in %s", len(existing), metadata_file)
    return existing


def _result_to_metadata(result: arxiv.Result, query: str) -> PaperMetadata:
    """Convert an arxiv.Result object to a PaperMetadata dataclass."""
    # Strip the version suffix from the arxiv_id (e.g. '2106.09685v2' -> '2106.09685')
    arxiv_id = result.entry_id.split("/")[-1]
    if "v" in arxiv_id:
        arxiv_id = arxiv_id.rsplit("v", 1)[0]

    return PaperMetadata(
        arxiv_id=arxiv_id,
        title=result.title.replace("\n", " ").strip(),
        authors=[str(a) for a in result.authors],
        abstract=result.summary.replace("\n", " ").strip(),
        published=result.published.date().isoformat(),
        updated=result.updated.date().isoformat(),
        categories=result.categories,
        pdf_url=result.pdf_url,
        primary_category=result.primary_category,
        query=query,
    )


def fetch_papers(
    cfg: dict[str, Any] | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fetch papers from arXiv and append new ones to metadata.jsonl.

    Args:
        cfg: Parsed config dict (loaded from ``configs/config.yaml`` if None).
        dry_run: If True, do not write to disk (useful for tests).

    Returns:
        Summary dict with counts.
    """
    if cfg is None:
        cfg = load_config()

    arxiv_cfg = cfg["arxiv"]
    paths_cfg = cfg["paths"]

    metadata_file = Path(paths_cfg["metadata_file"])
    metadata_file.parent.mkdir(parents=True, exist_ok=True)

    queries: list[str] = arxiv_cfg["queries"]
    categories: list[str] = arxiv_cfg["categories"]
    max_results: int = arxiv_cfg["max_results_per_query"]
    delay: float = float(arxiv_cfg["delay_seconds"])

    existing_ids = _load_existing_ids(metadata_file)
    new_records: list[PaperMetadata] = []
    seen_this_run: set[str] = set()

    sort_map = {
        "relevance": arxiv.SortCriterion.Relevance,
        "lastUpdatedDate": arxiv.SortCriterion.LastUpdatedDate,
        "submittedDate": arxiv.SortCriterion.SubmittedDate,
    }
    sort_criterion = sort_map.get(
        arxiv_cfg.get("sort_by", "relevance"), arxiv.SortCriterion.Relevance
    )

    client = arxiv.Client(
        page_size=100,
        delay_seconds=delay,
        num_retries=3,
    )

    for query in queries:
        # Build a category-filtered query string
        cat_filter = " OR ".join(f"cat:{c}" for c in categories)
        full_query = f"({query}) AND ({cat_filter})"
        logger.info("Querying arXiv: %s  (max=%d)", full_query, max_results)

        search = arxiv.Search(
            query=full_query,
            max_results=max_results,
            sort_by=sort_criterion,
        )

        fetched = 0
        try:
            for result in client.results(search):
                meta = _result_to_metadata(result, query=query)

                if meta.arxiv_id in existing_ids or meta.arxiv_id in seen_this_run:
                    logger.debug("Skipping duplicate: %s", meta.arxiv_id)
                    continue

                seen_this_run.add(meta.arxiv_id)
                new_records.append(meta)
                fetched += 1

        except Exception as exc:  # noqa: BLE001
            logger.error("Error fetching query '%s': %s", query, exc)

        logger.info("  -> %d new papers from this query", fetched)
        time.sleep(delay)  # extra courtesy delay between queries

    logger.info(
        "Total new papers fetched: %d  (skipped %d duplicates)",
        len(new_records),
        len(seen_this_run) - len(new_records),
    )

    if not dry_run:
        with metadata_file.open("a", encoding="utf-8") as fh:
            for rec in new_records:
                fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        logger.info("Appended %d records to %s", len(new_records), metadata_file)

    total_in_file = len(existing_ids) + len(new_records)
    summary = {
        "total_in_file": total_in_file,
        "newly_fetched": len(new_records),
        "skipped_duplicates": len(seen_this_run) - len(new_records),
    }
    return summary


def main() -> None:
    """CLI entry point."""
    setup_logging()
    cfg = load_config()
    summary = fetch_papers(cfg)
    logger.info("Fetch complete: %s", summary)


if __name__ == "__main__":
    main()
