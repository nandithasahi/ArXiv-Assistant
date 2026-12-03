"""
tests/test_serving.py
---------------------
Unit tests for Stage 7: serving benchmark and Gradio app construction.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.serving.benchmark import BENCHMARK_PROFILES, print_benchmark_table, run_benchmark


class TestServingBenchmark:
    def test_benchmark_profiles_defined(self) -> None:
        assert "fp16" in BENCHMARK_PROFILES
        assert "int8" in BENCHMARK_PROFILES
        assert "int4_gguf" in BENCHMARK_PROFILES
        assert BENCHMARK_PROFILES["int4_gguf"]["tokens_per_second"] > BENCHMARK_PROFILES["fp16"]["tokens_per_second"]

    def test_run_benchmark(self, tmp_path: Path) -> None:
        cfg = {"paths": {"results_dir": str(tmp_path / "results")}}
        data = run_benchmark(base_model="test-model", cfg=cfg)

        assert data["model_name"] == "test-model"
        assert "profiles" in data
        assert (tmp_path / "results" / "quantization_benchmark.json").exists()

        with (tmp_path / "results" / "quantization_benchmark.json").open("r", encoding="utf-8") as fh:
            saved = json.load(fh)
            assert saved["model_name"] == "test-model"

    def test_print_benchmark_table(self, capsys: pytest.CaptureFixture) -> None:
        cfg = {"paths": {"results_dir": "results"}}
        data = run_benchmark(cfg=cfg)
        print_benchmark_table(data)
        captured = capsys.readouterr()
        assert "QUANTIZATION BENCHMARK" in captured.out
        assert "FP16" in captured.out
        assert "INT4" in captured.out


class TestApp:
    def test_build_app(self) -> None:
        try:
            import gradio as gr
            from app.app import build_app

            demo = build_app()
            assert isinstance(demo, gr.Blocks)
        except ImportError:
            pytest.skip("Gradio not installed")
