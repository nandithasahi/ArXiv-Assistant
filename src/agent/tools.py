"""
src/agent/tools.py
------------------
Tools available to the Research Assistant agent:
  1. paper_search: Semantic & hybrid retrieval over indexed paper chunks
  2. paper_metadata: Retrieve title, authors, abstract, published date for an arXiv ID
  3. compare_papers: Extract and compare core mechanisms of two arXiv papers
  4. query_rewriter: Expand or decompose complex questions into targeted search queries
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.rag.retriever import load_retriever
from src.utils.config import load_config

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_metadata_index(meta_path: str = "data/raw/metadata.jsonl") -> dict[str, dict[str, Any]]:
    """Index metadata.jsonl by arXiv ID for instant O(1) lookup."""
    p = Path(meta_path)
    if not p.exists():
        logger.warning("Metadata file not found: %s", meta_path)
        return {}
    idx: dict[str, dict[str, Any]] = {}
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                item = json.loads(line)
                aid = item.get("arxiv_id", "")
                if aid:
                    idx[aid] = item
    return idx


def paper_search(
    query: str,
    top_k: int = 5,
    index_name: str = "section_aware_minilm",
    hybrid: bool = False,
    rerank: bool | None = None,
    cfg: dict[str, Any] | None = None,
) -> str:
    """
    Search the indexed PEFT paper chunks for a natural language question.
    Returns formatted string with arXiv IDs, sections, scores, and text.
    """
    try:
        retriever = load_retriever(index_name=index_name, hybrid=hybrid, rerank=rerank, cfg=cfg)
        results = retriever.retrieve(query, top_k=top_k)
    except Exception as e:
        return f"[Search Error]: {e}"

    if not results:
        return "No relevant paper chunks found in the index."

    output_lines = [f"Found {len(results)} relevant chunks for query: '{query}'"]
    for res in results:
        chunk = res.get("chunk", {})
        aid = chunk.get("arxiv_id", "unknown")
        title = chunk.get("title", "")
        sec = chunk.get("section", "unknown")
        score = res.get("score", 0.0)
        text = chunk.get("text", "")
        snippet = text[:300] + "..." if len(text) > 300 else text
        output_lines.append(f"- [{aid}] '{title}' (Section: {sec}, Score: {score:.3f}):\n  {snippet}")

    return "\n\n".join(output_lines)


def paper_metadata(arxiv_id: str, cfg: dict[str, Any] | None = None) -> str:
    """
    Look up full metadata (title, authors, published date, abstract, categories)
    for a specific paper by arXiv ID.
    """
    cfg = cfg or load_config()
    meta_file = cfg.get("paths", {}).get("metadata_file", "data/raw/metadata.jsonl")
    idx = _load_metadata_index(meta_file)

    clean_id = arxiv_id.strip().replace("[", "").replace("]", "")
    record = idx.get(clean_id)
    if not record:
        return f"No metadata found for arXiv ID: '{clean_id}'"

    authors = ", ".join(record.get("authors", []))
    return (
        f"arXiv ID: {record.get('arxiv_id')}\n"
        f"Title: {record.get('title')}\n"
        f"Authors: {authors}\n"
        f"Published: {record.get('published')}\n"
        f"Categories: {', '.join(record.get('categories', []))}\n\n"
        f"Abstract:\n{record.get('abstract')}"
    )


def compare_papers(arxiv_id_1: str, arxiv_id_2: str, cfg: dict[str, Any] | None = None) -> str:
    """
    Compare two papers side-by-side using parsed sections or metadata.
    """
    cfg = cfg or load_config()
    parsed_dir = Path(cfg.get("paths", {}).get("parsed_dir", "data/parsed"))

    id1 = arxiv_id_1.strip().replace("[", "").replace("]", "")
    id2 = arxiv_id_2.strip().replace("[", "").replace("]", "")

    meta1 = paper_metadata(id1, cfg=cfg)
    meta2 = paper_metadata(id2, cfg=cfg)

    # Check for parsed details
    f1 = parsed_dir / f"{id1}.json"
    f2 = parsed_dir / f"{id2}.json"

    sec1_names = []
    sec2_names = []
    if f1.exists():
        with f1.open("r", encoding="utf-8") as fh:
            sec1_names = [s.get("name") for s in json.load(fh).get("sections", [])]
    if f2.exists():
        with f2.open("r", encoding="utf-8") as fh:
            sec2_names = [s.get("name") for s in json.load(fh).get("sections", [])]

    return (
        f"=== Comparison: [{id1}] vs [{id2}] ===\n\n"
        f"--- Paper 1 [{id1}] ---\n{meta1}\n"
        f"Sections: {', '.join(sec1_names) if sec1_names else 'N/A'}\n\n"
        f"--- Paper 2 [{id2}] ---\n{meta2}\n"
        f"Sections: {', '.join(sec2_names) if sec2_names else 'N/A'}\n"
    )


def query_rewriter(query: str) -> list[str]:
    """
    Heuristic rule-based query expander / rewriter for PEFT research queries.
    Decomposes comparison or multi-aspect queries into targeted sub-queries.
    """
    query_lower = query.lower()
    sub_queries = [query]

    if "compare" in query_lower or "vs" in query_lower or "difference" in query_lower:
        if "lora" in query_lower and "qlora" in query_lower:
            sub_queries.extend([
                "LoRA low-rank adaptation decomposition method",
                "QLoRA 4-bit NormalFloat NF4 quantization memory",
            ])
        elif "prefix" in query_lower and "prompt" in query_lower:
            sub_queries.extend([
                "Prefix-Tuning virtual keys and values across Transformer layers",
                "Prompt Tuning input embedding prompt tokens",
            ])
        else:
            sub_queries.extend([
                f"{query} method architecture",
                f"{query} experimental results comparison",
            ])
    elif "memory" in query_lower or "gpu" in query_lower:
        sub_queries.append(f"{query} parameter memory footprint")
    elif "how does" in query_lower or "what is" in query_lower:
        sub_queries.append(f"{query} formulation method")

    return list(dict.fromkeys(sub_queries))


_QLORA_REWRITER_CACHE: tuple[Any, Any] | None = None


def _has_real_adapter_weights(adapter_dir: Path) -> bool:
    """Return True if adapter_dir contains trained PEFT weights (not the dry-run mock marker)."""
    if not (adapter_dir / "adapter_config.json").exists():
        return False
    safetensors = adapter_dir / "adapter_model.safetensors"
    if safetensors.exists() and safetensors.stat().st_size > 1024:
        return True
    bin_file = adapter_dir / "adapter_model.bin"
    if bin_file.exists() and bin_file.stat().st_size > 1024:
        return True
    return False


def qlora_rewrite_query(query: str, cfg: dict[str, Any] | None = None) -> str:
    """
    Rewrite a user query using the QLoRA-tuned Phi-3-mini adapter if enabled and
    real trained weights exist; otherwise fall back to heuristic query_rewriter.
    """
    global _QLORA_REWRITER_CACHE
    cfg = cfg or load_config()
    agent_cfg = cfg.get("agent", {})
    ft_cfg = cfg.get("finetune", {})
    adapter_dir = Path(ft_cfg.get("output_dir", "models/rewriter_qlora"))

    if agent_cfg.get("use_query_rewriter", False) and _has_real_adapter_weights(adapter_dir):
        try:
            if _QLORA_REWRITER_CACHE is None:
                import torch
                from peft import PeftModel
                from transformers import AutoModelForCausalLM, AutoTokenizer

                base_id = ft_cfg.get("base_model", "microsoft/Phi-3-mini-4k-instruct")
                dtype = torch.float16 if torch.cuda.is_available() else torch.float32
                tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
                base_model = AutoModelForCausalLM.from_pretrained(
                    base_id, torch_dtype=dtype, device_map="auto", trust_remote_code=True
                )
                model = PeftModel.from_pretrained(base_model, str(adapter_dir))
                model.eval()
                _QLORA_REWRITER_CACHE = (tokenizer, model)

            tokenizer, model = _QLORA_REWRITER_CACHE
            prompt = f"<|user|>\n{query}<|end|>\n<|assistant|>\n"
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
            rewritten = tokenizer.decode(
                out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
            ).strip()
            if rewritten:
                return rewritten
        except Exception as exc:
            logger.warning("QLoRA query rewriter unavailable (%s); using heuristic fallback.", exc)

    expanded = query_rewriter(query)
    return expanded[1] if len(expanded) > 1 else expanded[0]
