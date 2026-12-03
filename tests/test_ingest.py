"""
tests/test_ingest.py
---------------------
Smoke tests for Stage 1 ingestion pipeline.
Run with: ``pytest tests/test_ingest.py -v``
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ------------------------------------------------------------------ fixtures


@pytest.fixture()
def cfg(tmp_path: Path) -> dict:
    """Minimal config dict pointing all paths to tmp_path."""
    raw_dir = tmp_path / "data" / "raw"
    raw_pdfs_dir = tmp_path / "data" / "raw_pdfs"
    parsed_dir = tmp_path / "data" / "parsed"
    results_dir = tmp_path / "results"

    for d in (raw_dir, raw_pdfs_dir, parsed_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)

    return {
        "paths": {
            "raw_dir": str(raw_dir),
            "raw_pdfs_dir": str(raw_pdfs_dir),
            "parsed_dir": str(parsed_dir),
            "results_dir": str(results_dir),
            "metadata_file": str(raw_dir / "metadata.jsonl"),
            "failures_file": str(raw_dir / "download_failures.jsonl"),
            "ingestion_report": str(results_dir / "ingestion_report.json"),
        },
        "arxiv": {
            "queries": ["LoRA"],
            "categories": ["cs.CL"],
            "max_results_per_query": 2,
            "delay_seconds": 0,
            "sort_by": "relevance",
        },
        "pdf": {
            "retries": 1,
            "retry_delay_seconds": 0.1,
            "retry_backoff": 1,
            "delay_seconds": 0,
        },
        "parse": {
            "min_sections_good": 4,
            "header_footer_margin": 0.08,
            "known_sections": [
                "abstract", "introduction", "related work", "method",
                "methods", "experiments", "results", "conclusion",
            ],
            "references_headings": ["references", "bibliography"],
            "fallback_section": "unknown",
        },
    }


# ------------------------------------------------------------------ fetch tests


class TestFetchArxiv:
    def test_idempotent_skip(self, cfg: dict, tmp_path: Path) -> None:
        """Running fetch twice should not duplicate records."""
        from src.ingest.fetch_arxiv import fetch_papers

        meta_file = Path(cfg["paths"]["metadata_file"])

        # Pre-populate with one record
        existing = {
            "arxiv_id": "2106.09685",
            "title": "LoRA",
            "authors": ["Edward Hu"],
            "abstract": "LoRA paper",
            "published": "2021-06-17",
            "updated": "2022-10-16",
            "categories": ["cs.CL"],
            "pdf_url": "https://arxiv.org/pdf/2106.09685",
            "primary_category": "cs.CL",
            "query": "LoRA",
        }
        meta_file.write_text(json.dumps(existing) + "\n", encoding="utf-8")

        # Patch arxiv.Client so no network calls are made
        mock_result = MagicMock()
        mock_result.entry_id = "https://arxiv.org/abs/2106.09685v3"
        mock_result.title = "LoRA"
        mock_result.authors = [MagicMock(__str__=lambda s: "Edward Hu")]
        mock_result.summary = "LoRA abstract"
        mock_result.published = MagicMock()
        mock_result.published.date.return_value = MagicMock(isoformat=lambda: "2021-06-17")
        mock_result.updated = MagicMock()
        mock_result.updated.date.return_value = MagicMock(isoformat=lambda: "2022-10-16")
        mock_result.categories = ["cs.CL"]
        mock_result.pdf_url = "https://arxiv.org/pdf/2106.09685"
        mock_result.primary_category = "cs.CL"

        with patch("src.ingest.fetch_arxiv.arxiv.Client") as MockClient:
            MockClient.return_value.results.return_value = iter([mock_result])
            summary = fetch_papers(cfg)

        # The existing ID should be skipped
        lines = [
            l for l in meta_file.read_text().splitlines() if l.strip()
        ]
        assert len(lines) == 1, "Duplicate should have been skipped"
        assert summary["newly_fetched"] == 0

    def test_metadata_schema(self, cfg: dict, tmp_path: Path) -> None:
        """Every written record must have all required fields."""
        from src.ingest.fetch_arxiv import fetch_papers

        required_fields = {
            "arxiv_id", "title", "authors", "abstract",
            "published", "updated", "categories", "pdf_url",
            "primary_category", "query",
        }

        mock_result = MagicMock()
        mock_result.entry_id = "https://arxiv.org/abs/9999.00001v1"
        mock_result.title = "Test Paper"
        mock_result.authors = [MagicMock(__str__=lambda s: "Author A")]
        mock_result.summary = "Abstract text"
        mock_result.published = MagicMock()
        mock_result.published.date.return_value = MagicMock(isoformat=lambda: "2024-01-01")
        mock_result.updated = MagicMock()
        mock_result.updated.date.return_value = MagicMock(isoformat=lambda: "2024-01-02")
        mock_result.categories = ["cs.CL"]
        mock_result.pdf_url = "https://arxiv.org/pdf/9999.00001"
        mock_result.primary_category = "cs.CL"

        with patch("src.ingest.fetch_arxiv.arxiv.Client") as MockClient:
            MockClient.return_value.results.return_value = iter([mock_result])
            fetch_papers(cfg)

        meta_file = Path(cfg["paths"]["metadata_file"])
        lines = [l for l in meta_file.read_text().splitlines() if l.strip()]
        assert lines, "At least one record should be written"

        record = json.loads(lines[0])
        missing = required_fields - set(record.keys())
        assert not missing, f"Missing fields: {missing}"


# ------------------------------------------------------------------ download tests


class TestDownloadPdfs:
    def test_skip_existing(self, cfg: dict, tmp_path: Path) -> None:
        """Existing PDFs that are large enough should not be re-downloaded."""
        from src.ingest.download_pdfs import download_pdfs

        meta_file = Path(cfg["paths"]["metadata_file"])
        pdf_dir = Path(cfg["paths"]["raw_pdfs_dir"])

        # Write metadata
        record = {
            "arxiv_id": "1234.56789",
            "pdf_url": "https://arxiv.org/pdf/1234.56789",
        }
        meta_file.write_text(json.dumps(record) + "\n", encoding="utf-8")

        # Create a "large" existing PDF
        dest = pdf_dir / "1234.56789.pdf"
        dest.write_bytes(b"%PDF-1.4 " + b"x" * 2048)

        summary = download_pdfs(cfg)
        assert summary["skipped_existing"] == 1
        assert summary["downloaded"] == 0

    def test_dry_run(self, cfg: dict, tmp_path: Path) -> None:
        """Dry run should not write any files."""
        from src.ingest.download_pdfs import download_pdfs

        meta_file = Path(cfg["paths"]["metadata_file"])
        record = {"arxiv_id": "0000.00001", "pdf_url": "https://arxiv.org/pdf/0000.00001"}
        meta_file.write_text(json.dumps(record) + "\n", encoding="utf-8")

        summary = download_pdfs(cfg, dry_run=True)
        assert summary["downloaded"] == 1

        pdf_path = Path(cfg["paths"]["raw_pdfs_dir"]) / "0000.00001.pdf"
        assert not pdf_path.exists()


# ------------------------------------------------------------------ parse tests


class TestParsePdf:
    def test_ligature_fix(self) -> None:
        """Ligature characters should be replaced with ASCII equivalents."""
        from src.ingest.parse_pdf import _fix_ligatures

        assert _fix_ligatures("\ufb01ne-tuning") == "fine-tuning"
        assert _fix_ligatures("\ufb02oat") == "float"
        assert _fix_ligatures("e\ufb00iciency") == "efficiency"

    def test_hyphenation_fix(self) -> None:
        """End-of-line hyphens should be joined."""
        from src.ingest.parse_pdf import _fix_hyphenation

        assert _fix_hyphenation("param-\neter") == "parameter"
        assert _fix_hyphenation("fine-\ntuning") == "finetuning"

    def test_parse_real_or_minimal(self, cfg: dict, tmp_path: Path) -> None:
        """parse_all_pdfs on empty dir should return zero counts without error."""
        from src.ingest.parse_pdf import parse_all_pdfs

        # Point raw_pdfs_dir to an empty directory
        cfg["paths"]["raw_pdfs_dir"] = str(tmp_path / "empty_pdfs")
        (tmp_path / "empty_pdfs").mkdir()

        summary = parse_all_pdfs(cfg)
        assert summary["total_pdfs_found"] == 0
        assert summary["failed"] == 0


# ------------------------------------------------------------------ run_all smoke test


class TestRunAll:
    def test_run_all_smoke(self, cfg: dict, tmp_path: Path) -> None:
        """run_all should complete without error and produce the report file."""
        from src.ingest.run_all import run_all

        with (
            patch("src.ingest.run_all.fetch_papers") as mock_fetch,
            patch("src.ingest.run_all.download_pdfs") as mock_dl,
            patch("src.ingest.run_all.parse_all_pdfs") as mock_parse,
        ):
            mock_fetch.return_value = {
                "total_in_file": 3, "newly_fetched": 3, "skipped_duplicates": 0
            }
            mock_dl.return_value = {
                "total_records": 3, "downloaded": 3, "skipped_existing": 0, "failed": 0
            }
            mock_parse.return_value = {
                "total_pdfs_found": 3, "newly_parsed": 3, "skipped_existing": 0,
                "failed": 0, "avg_sections_per_paper": 5.0,
                "pct_papers_with_good_sections": 100.0, "quality_breakdown": {"good": 3},
            }

            report = run_all(cfg)

        assert report["total_metadata"] == 3
        assert report["pdfs_downloaded"] == 3
        assert report["papers_parsed"] == 3

        report_path = Path(cfg["paths"]["ingestion_report"])
        assert report_path.exists()
        loaded = json.loads(report_path.read_text())
        assert loaded["total_metadata"] == 3
