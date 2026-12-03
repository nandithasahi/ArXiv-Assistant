"""
src/ingest/parse_pdf.py
------------------------
Parse PDFs with PyMuPDF (fitz). Extracts structured sections,
strips headers/footers, fixes hyphenation and ligatures, drops References.

Output: data/parsed/{arxiv_id}.json
Schema: {arxiv_id, title, published, sections: [{name, text, page_start}]}

CLI: ``python -m src.ingest.parse_pdf``
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ constants

# Ligature normalization table
LIGATURE_MAP: dict[str, str] = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
    "\u2013": "-",   # en-dash
    "\u2014": "--",  # em-dash
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
}

LIGATURE_RE = re.compile("|".join(re.escape(k) for k in LIGATURE_MAP))

# Hyphenation: word-\nword -> wordword  (end-of-line hyphen joining)
HYPHEN_RE = re.compile(r"(\w)-\n(\w)")

# Stray newlines within paragraphs (not double-newline paragraph breaks)
SINGLE_NL_RE = re.compile(r"(?<!\n)\n(?!\n)")


# ------------------------------------------------------------------ text utils


def _fix_ligatures(text: str) -> str:
    """Replace Unicode ligature characters with ASCII equivalents."""
    return LIGATURE_RE.sub(lambda m: LIGATURE_MAP[m.group(0)], text)


def _fix_hyphenation(text: str) -> str:
    """Join words split across lines with a hyphen."""
    return HYPHEN_RE.sub(r"\1\2", text)


def _normalize_whitespace(text: str) -> str:
    """Collapse runs of spaces; normalize line endings."""
    # Replace multiple spaces with one (but keep newlines)
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines -> 2 (paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_text(text: str) -> str:
    """Apply all text-cleaning steps in order."""
    text = _fix_ligatures(text)
    text = _fix_hyphenation(text)
    text = _normalize_whitespace(text)
    return text


# ------------------------------------------------------------------ header/footer detection


def _detect_repeated_strings(
    doc: fitz.Document,
    margin_frac: float = 0.08,
    min_repeat: int = 3,
) -> set[str]:
    """
    Detect strings that appear in the header/footer zone of at least
    *min_repeat* pages (page numbers, journal names, etc.).

    Returns a set of stripped strings to exclude.
    """
    from collections import Counter

    header_strings: Counter[str] = Counter()
    footer_strings: Counter[str] = Counter()

    for page in doc:
        rect = page.rect
        h_margin = rect.height * margin_frac

        header_zone = fitz.Rect(rect.x0, rect.y0, rect.x1, rect.y0 + h_margin)
        footer_zone = fitz.Rect(rect.x0, rect.y1 - h_margin, rect.x1, rect.y1)

        for zone, counter in [(header_zone, header_strings), (footer_zone, footer_strings)]:
            blocks = page.get_text("blocks", clip=zone)
            for block in blocks:
                txt = block[4].strip()
                if txt and not txt.isdigit():  # keep raw digits for page numbers
                    counter[txt] += 1
                elif txt.isdigit():
                    counter[txt] += 1  # page numbers

    repeated: set[str] = set()
    for counter in (header_strings, footer_strings):
        for txt, count in counter.items():
            if count >= min_repeat:
                repeated.add(txt)

    return repeated


# ------------------------------------------------------------------ section detection


def _is_heading_by_font(
    block: dict[str, Any],
    body_size: float,
    size_ratio: float = 1.05,
) -> tuple[bool, str]:
    """
    Heuristic: a text span is a heading if it is larger than body text
    (by *size_ratio*) OR if it is bold and short (< 12 words).

    Returns (is_heading, heading_text).
    """
    spans: list[dict[str, Any]] = []
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            spans.append(span)

    if not spans:
        return False, ""

    text = " ".join(sp["text"] for sp in spans).strip()
    word_count = len(text.split())

    if word_count == 0 or word_count > 15:
        return False, ""

    avg_size = sum(sp["size"] for sp in spans) / len(spans)
    is_bold = any("bold" in sp.get("font", "").lower() for sp in spans)
    is_larger = avg_size >= body_size * size_ratio

    if is_larger or (is_bold and word_count <= 12):
        return True, text

    return False, ""


def _estimate_body_font_size(doc: fitz.Document, sample_pages: int = 5) -> float:
    """Estimate the modal body text font size from the first few pages."""
    from collections import Counter

    sizes: Counter[int] = Counter()
    for page in doc:
        if page.number >= sample_pages:
            break
        blocks = page.get_text("dict")["blocks"]
        for block in blocks:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    size_rounded = round(span["size"])
                    sizes[size_rounded] += len(span["text"])

    if not sizes:
        return 10.0
    return float(sizes.most_common(1)[0][0])


def _normalize_section_name(raw: str, known_sections: list[str]) -> str:
    """
    Map a detected heading to a canonical section name if it matches
    a known section (case-insensitive, partial match allowed).

    Falls back to the raw (title-cased) heading.
    """
    lower = raw.lower().strip()
    # Strip leading numbering like "1.", "2.1", "A."
    lower = re.sub(r"^[\d]+[\.\d]*\s*", "", lower)
    lower = re.sub(r"^[A-Z]\.\s*", "", lower)

    for known in known_sections:
        if known in lower or lower.startswith(known[:6]):
            return known.title()

    return raw.strip()


def _is_references_heading(text: str, ref_headings: list[str]) -> bool:
    """Return True if *text* looks like a References/Bibliography heading."""
    lower = text.lower().strip()
    lower = re.sub(r"^[\d]+[\.\d]*\s*", "", lower)
    return any(lower == rh or lower.startswith(rh) for rh in ref_headings)


# ------------------------------------------------------------------ per-page text extraction


def _extract_page_text(
    page: fitz.Page,
    repeated_strings: set[str],
    header_footer_margin: float,
) -> str:
    """
    Extract text from a page, stripping header/footer zones and
    any repeated strings detected across the document.
    """
    rect = page.rect
    h_margin = rect.height * header_footer_margin
    clip = fitz.Rect(rect.x0, rect.y0 + h_margin, rect.x1, rect.y1 - h_margin)

    blocks = page.get_text("blocks", clip=clip, sort=True)
    lines: list[str] = []
    for block in blocks:
        txt = block[4].strip()
        if not txt:
            continue
        if txt in repeated_strings:
            continue
        # Also skip pure page-number lines
        if re.fullmatch(r"\d{1,4}", txt):
            continue
        lines.append(txt)

    return "\n".join(lines)


# ------------------------------------------------------------------ main parse function


def parse_pdf(
    pdf_path: Path,
    arxiv_id: str,
    title: str,
    published: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """
    Parse a single PDF and return the structured document dict.

    Args:
        pdf_path: Path to the PDF file.
        arxiv_id: ArXiv paper identifier.
        title: Paper title from metadata.
        published: ISO date string.
        cfg: Full config dict.

    Returns:
        Dict with keys: arxiv_id, title, published, sections, parse_quality.
    """
    parse_cfg = cfg["parse"]
    known_sections: list[str] = parse_cfg["known_sections"]
    ref_headings: list[str] = parse_cfg["references_headings"]
    margin_frac: float = float(parse_cfg["header_footer_margin"])
    fallback: str = parse_cfg["fallback_section"]

    doc = fitz.open(str(pdf_path))
    body_size = _estimate_body_font_size(doc)
    repeated_strings = _detect_repeated_strings(doc, margin_frac)

    # ---- Build page-level text ----
    page_texts: list[str] = []
    for page in doc:
        txt = _extract_page_text(page, repeated_strings, margin_frac)
        page_texts.append(txt)

    # ---- Section detection pass ----
    # We do a second pass using the dict-level block info for font heuristics.
    sections: list[dict[str, Any]] = []
    current_section_name: str = fallback
    current_page_start: int = 0
    current_text_parts: list[str] = []
    found_references = False

    for page_num, page in enumerate(doc):
        if found_references:
            break

        rect = page.rect
        h_margin = rect.height * margin_frac
        clip = fitz.Rect(rect.x0, rect.y0 + h_margin, rect.x1, rect.y1 - h_margin)

        page_dict = page.get_text("dict", clip=clip, sort=True)

        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:  # 0 = text block
                continue

            is_heading, heading_text = _is_heading_by_font(block, body_size)

            if is_heading and heading_text:
                # Check for references heading -> stop
                if _is_references_heading(heading_text, ref_headings):
                    found_references = True
                    # Save whatever we have
                    if current_text_parts:
                        txt = _clean_text("\n".join(current_text_parts))
                        if txt:
                            sections.append(
                                {
                                    "name": current_section_name,
                                    "text": txt,
                                    "page_start": current_page_start,
                                }
                            )
                    break  # stop processing this page

                # Save the previous section
                if current_text_parts:
                    txt = _clean_text("\n".join(current_text_parts))
                    if txt:
                        sections.append(
                            {
                                "name": current_section_name,
                                "text": txt,
                                "page_start": current_page_start,
                            }
                        )
                    current_text_parts = []

                current_section_name = _normalize_section_name(heading_text, known_sections)
                current_page_start = page_num + 1  # 1-indexed

            else:
                # Accumulate body text
                block_text = ""
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        span_txt = span.get("text", "")
                        if span_txt in repeated_strings:
                            continue
                        block_text += span_txt + " "
                current_text_parts.append(block_text.strip())

    # Flush the last section
    if current_text_parts and not found_references:
        txt = _clean_text("\n".join(current_text_parts))
        if txt:
            sections.append(
                {
                    "name": current_section_name,
                    "text": txt,
                    "page_start": current_page_start,
                }
            )

    # ---- Fallback: if no sections detected, use full page text ----
    if not sections:
        logger.warning(
            "%s: no sections detected, using full-text fallback", arxiv_id
        )
        full_text = _clean_text("\n".join(page_texts))
        sections = [{"name": fallback, "text": full_text, "page_start": 1}]

    doc.close()

    # ---- Merge consecutive duplicate-named sections ----
    merged: list[dict[str, Any]] = []
    for sec in sections:
        if merged and merged[-1]["name"] == sec["name"]:
            merged[-1]["text"] += "\n\n" + sec["text"]
        else:
            merged.append(sec)

    num_sections = len(merged)
    parse_quality = "good" if num_sections >= parse_cfg["min_sections_good"] else "poor"

    return {
        "arxiv_id": arxiv_id,
        "title": title,
        "published": published,
        "sections": merged,
        "parse_quality": parse_quality,
        "num_sections": num_sections,
    }


# ------------------------------------------------------------------ batch runner


def parse_all_pdfs(
    cfg: dict[str, Any] | None = None,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Parse all PDFs in raw_pdfs_dir and write JSON to parsed_dir.

    Args:
        cfg: Config dict. Loaded from file if None.
        overwrite: Re-parse even if the output JSON already exists.

    Returns:
        Summary statistics dict.
    """
    if cfg is None:
        cfg = load_config()

    paths_cfg = cfg["paths"]
    raw_pdfs_dir = Path(paths_cfg["raw_pdfs_dir"])
    parsed_dir = Path(paths_cfg["parsed_dir"])
    metadata_file = Path(paths_cfg["metadata_file"])

    parsed_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata for title/published lookup
    meta_map: dict[str, dict[str, Any]] = {}
    if metadata_file.exists():
        with metadata_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rec = json.loads(line)
                        meta_map[rec["arxiv_id"]] = rec
                    except (json.JSONDecodeError, KeyError):
                        pass

    pdf_files = sorted(raw_pdfs_dir.glob("*.pdf"))
    logger.info("Found %d PDFs to parse in %s", len(pdf_files), raw_pdfs_dir)

    parsed_count = 0
    skipped_count = 0
    failed_count = 0
    quality_counts: dict[str, int] = {"good": 0, "poor": 0}
    section_counts: list[int] = []

    for pdf_path in pdf_files:
        arxiv_id = pdf_path.stem
        out_path = parsed_dir / f"{arxiv_id}.json"

        if out_path.exists() and not overwrite:
            logger.debug("Skipping already-parsed: %s", arxiv_id)
            # Still read for stats
            try:
                with out_path.open("r", encoding="utf-8") as fh:
                    doc = json.load(fh)
                    quality_counts[doc.get("parse_quality", "poor")] = (
                        quality_counts.get(doc.get("parse_quality", "poor"), 0) + 1
                    )
                    section_counts.append(doc.get("num_sections", 0))
            except Exception:  # noqa: BLE001
                pass
            skipped_count += 1
            continue

        meta = meta_map.get(arxiv_id, {})
        title = meta.get("title", "Unknown Title")
        published = meta.get("published", "")

        try:
            result = parse_pdf(pdf_path, arxiv_id, title, published, cfg)
            with out_path.open("w", encoding="utf-8") as fh:
                json.dump(result, fh, ensure_ascii=False, indent=2)

            quality_counts[result["parse_quality"]] = (
                quality_counts.get(result["parse_quality"], 0) + 1
            )
            section_counts.append(result["num_sections"])
            parsed_count += 1
            logger.info(
                "Parsed %s: %d sections [%s]",
                arxiv_id,
                result["num_sections"],
                result["parse_quality"],
            )

        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to parse %s: %s", arxiv_id, exc, exc_info=True)
            failed_count += 1

    total_parsed = parsed_count + skipped_count
    avg_sections = sum(section_counts) / len(section_counts) if section_counts else 0.0
    pct_good = (
        quality_counts.get("good", 0) / total_parsed * 100 if total_parsed else 0.0
    )

    summary = {
        "total_pdfs_found": len(pdf_files),
        "newly_parsed": parsed_count,
        "skipped_existing": skipped_count,
        "failed": failed_count,
        "avg_sections_per_paper": round(avg_sections, 2),
        "pct_papers_with_good_sections": round(pct_good, 1),
        "quality_breakdown": quality_counts,
    }
    logger.info("Parse summary: %s", summary)
    return summary


def main() -> None:
    """CLI entry point."""
    setup_logging()
    cfg = load_config()
    parse_all_pdfs(cfg)


if __name__ == "__main__":
    main()
