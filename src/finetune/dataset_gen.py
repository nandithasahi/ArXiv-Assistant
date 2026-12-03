"""
src/finetune/dataset_gen.py
---------------------------
Generate synthetic query-rewriting dataset for training a specialized
PEFT query rewriter (e.g. Phi-3-mini QLoRA).

Schema:
  {"input": "User query...", "output": "Target expanded retrieval query..."}

Outputs:
  data/finetune/train.jsonl
  data/finetune/val.jsonl

CLI:
  python -m src.finetune.dataset_gen --num_samples 100
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)

# Base templates for generating realistic PEFT user questions -> expert rewritten queries
PEFT_CONCEPTS: list[dict[str, Any]] = [
    {
        "topic": "LoRA",
        "raw_queries": [
            "how does lora work",
            "what is lora rank",
            "lora parameter savings",
            "explain low rank adaptation",
            "why use lora instead of full fine-tuning",
        ],
        "rewrites": [
            "LoRA low-rank adaptation weight update decomposition delta W = B * A in Transformer attention weights",
            "LoRA intrinsic rank parameter r trade-off between parameter efficiency and downstream performance",
            "LoRA parameter count reduction compared to full fine-tuning across Transformer layers",
            "LoRA mathematical formulation frozen pre-trained weights W0 low-rank matrices B and A",
            "LoRA vs full fine-tuning GPU memory footprint and zero inference latency adapter merging",
        ],
    },
    {
        "topic": "QLoRA",
        "raw_queries": [
            "what is qlora",
            "how does qlora save memory",
            "normalfloat 4 bit in qlora",
            "paged optimizers qlora",
            "double quantization in qlora",
        ],
        "rewrites": [
            "QLoRA 4-bit NormalFloat NF4 quantization and double quantization for fine-tuning quantized LLMs",
            "QLoRA GPU memory reduction mechanisms backpropagating gradients through frozen 4-bit base model",
            "QLoRA NF4 NormalFloat information-theoretic optimal quantile quantization for normally distributed weights",
            "QLoRA Paged Optimizers managing memory spikes using NVIDIA unified memory CPU GPU page transfers",
            "QLoRA Double Quantization quantizing quantization constants to reduce memory by 0.37 bits per parameter",
        ],
    },
    {
        "topic": "Prefix Tuning",
        "raw_queries": [
            "prefix tuning explained",
            "how is prefix tuning different from lora",
            "prefix tuning parameters",
            "virtual tokens prefix tuning",
        ],
        "rewrites": [
            "Prefix-Tuning optimizing task-specific continuous virtual prefix vectors for keys and values across Transformer layers",
            "Prefix-Tuning vs LoRA structural differences continuous prompt prefix vs low-rank matrix decomposition",
            "Prefix-Tuning parameter efficiency keeping language model frozen and training MLP prefix projection",
            "Prefix-Tuning sequence length overhead and virtual prefix key-value caching during autoregressive generation",
        ],
    },
    {
        "topic": "Prompt Tuning",
        "raw_queries": [
            "what is prompt tuning",
            "difference between prompt tuning and prefix tuning",
            "prompt tuning scale with model size",
        ],
        "rewrites": [
            "Prompt Tuning prepending trainable prompt tokens to input embedding space while keeping language model frozen",
            "Prompt Tuning vs Prefix-Tuning embedding-level soft prompts vs multi-layer key-value prefixes",
            "Prompt Tuning performance convergence with full fine-tuning as model scale exceeds 10B parameters",
        ],
    },
    {
        "topic": "AdaLoRA",
        "raw_queries": [
            "what is adalora",
            "how does adalora allocate ranks",
            "adaptive lora rank allocation",
        ],
        "rewrites": [
            "AdaLoRA adaptive budget allocation for low-rank adaptation using singular value decomposition parameterization P Lambda Q",
            "AdaLoRA importance-aware dynamic singular value pruning across weight matrices during fine-tuning",
            "AdaLoRA parameter efficiency allocating higher rank to critical weight matrices and zero rank to unimportant layers",
        ],
    },
]


def generate_pairs(num_samples: int = 200, seed: int = 42) -> list[dict[str, str]]:
    """Generate synthetic (input, output) query rewriting pairs."""
    random.seed(seed)
    pairs: list[dict[str, str]] = []

    for _ in range(num_samples):
        concept = random.choice(PEFT_CONCEPTS)
        raw_idx = random.randint(0, len(concept["raw_queries"]) - 1)
        rew_idx = min(raw_idx, len(concept["rewrites"]) - 1)

        raw_q = concept["raw_queries"][raw_idx]
        rew_q = concept["rewrites"][rew_idx]

        # Add minor natural variations (casing, punctuation, question prefixes)
        prefixes = ["", "Can you explain ", "Tell me ", "What is the deal with ", "Search for "]
        prefix = random.choice(prefixes)
        formatted_input = f"{prefix}{raw_q}?" if prefix else raw_q

        pairs.append({
            "instruction": "Rewrite the following user research query into a precise, terminology-rich retrieval query for academic papers on efficient fine-tuning of LLMs.",
            "input": formatted_input,
            "output": rew_q,
        })

    return pairs


def build_and_save_dataset(
    cfg: dict[str, Any] | None = None,
    num_samples: int = 200,
    val_split: float = 0.15,
) -> tuple[Path, Path]:
    """Generate and write train.jsonl and val.jsonl datasets."""
    cfg = cfg or load_config()
    ft_dir = Path(cfg.get("paths", {}).get("finetune_dir", "data/finetune"))
    ft_dir.mkdir(parents=True, exist_ok=True)

    pairs = generate_pairs(num_samples=num_samples)
    random.shuffle(pairs)

    n_val = int(len(pairs) * val_split)
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    train_path = ft_dir / "train.jsonl"
    val_path = ft_dir / "val.jsonl"

    with train_path.open("w", encoding="utf-8") as fh:
        for p in train_pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as fh:
        for p in val_pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    logger.info("Generated %d training pairs -> %s", len(train_pairs), train_path)
    logger.info("Generated %d validation pairs -> %s", len(val_pairs), val_path)

    return train_path, val_path


def main() -> None:
    setup_logging()
    cfg = load_config()

    parser = argparse.ArgumentParser(description="Generate query rewriting fine-tuning dataset")
    parser.add_argument("--num_samples", type=int, default=200, help="Number of pairs to generate")
    args = parser.parse_args()

    build_and_save_dataset(cfg=cfg, num_samples=args.num_samples)


if __name__ == "__main__":
    main()
