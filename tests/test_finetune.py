"""
tests/test_finetune.py
----------------------
Unit and smoke tests for Stage 6: fine-tuning dataset generation and dry-run training.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.finetune.dataset_gen import build_and_save_dataset, generate_pairs
from src.finetune.train_qlora import run_dry_run_training


class TestFinetune:
    def test_generate_pairs(self) -> None:
        pairs = generate_pairs(num_samples=10, seed=123)
        assert len(pairs) == 10
        for p in pairs:
            assert "instruction" in p
            assert "input" in p
            assert "output" in p
            assert len(p["input"]) > 0
            assert len(p["output"]) > 0

    def test_build_and_save_dataset(self, tmp_path: Path) -> None:
        cfg = {"paths": {"finetune_dir": str(tmp_path / "ft_data")}}
        train_path, val_path = build_and_save_dataset(cfg=cfg, num_samples=20, val_split=0.2)

        assert train_path.exists()
        assert val_path.exists()

        with train_path.open("r", encoding="utf-8") as fh:
            train_lines = fh.readlines()
        with val_path.open("r", encoding="utf-8") as fh:
            val_lines = fh.readlines()

        assert len(train_lines) == 16
        assert len(val_lines) == 4

    def test_train_dry_run_smoke(self, tmp_path: Path) -> None:
        output_dir = tmp_path / "models" / "rewriter_qlora"
        results_dir = tmp_path / "results"

        cfg = {
            "paths": {
                "finetune_dir": str(tmp_path / "ft_data"),
                "results_dir": str(results_dir),
            },
            "finetune": {
                "base_model": "microsoft/Phi-3-mini-4k-instruct",
                "lora_r": 16,
                "lora_alpha": 32,
                "num_train_epochs": 1,
            },
        }

        report = run_dry_run_training(cfg, output_dir=output_dir)

        assert report["mode"] == "dry_run_cpu"
        assert report["base_model"] == "microsoft/Phi-3-mini-4k-instruct"
        assert (output_dir / "adapter_config.json").exists()
        assert (results_dir / "finetune_report.json").exists()

        with (output_dir / "adapter_config.json").open("r", encoding="utf-8") as fh:
            adata = json.load(fh)
            assert adata["peft_type"] == "LORA"
            assert adata["r"] == 16
