"""
src/rag/generator.py
--------------------
LLM generation backends for RAG:
  - API generator: Google Gemini or OpenAI
  - Local HF generator: Transformers AutoModelForCausalLM / pipeline
  - Fallback / DryRun generator: Context-extractive responder when offline
"""
from __future__ import annotations

import logging
import os
from typing import Any

from src.utils.config import load_config

logger = logging.getLogger(__name__)


class LLMGenerator:
    """Base interface for LLM answer generation."""

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        raise NotImplementedError


class GeminiGenerator(LLMGenerator):
    """Google Gemini API generator (uses google-genai SDK with legacy fallback)."""

    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY or GOOGLE_API_KEY environment variable not set."
            )

        self._use_new_sdk = False
        try:
            from google import genai

            self.client = genai.Client(api_key=api_key)
            self._use_new_sdk = True
        except ImportError:
            try:
                import google.generativeai as genai_legacy

                genai_legacy.configure(api_key=api_key)
                self.model = genai_legacy.GenerativeModel(model_name)
            except Exception as e:
                raise RuntimeError(f"Failed to initialize Gemini model: {e}")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Gemini model: {e}")

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        import time

        full_content = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        if self._use_new_sdk:
            from google.genai import types

            last_exc: Exception | None = None
            for attempt in range(6):
                try:
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=full_content,
                        config=types.GenerateContentConfig(
                            temperature=self.temperature,
                            max_output_tokens=self.max_tokens,
                        ),
                    )
                    return (response.text or "").strip()
                except Exception as exc:
                    last_exc = exc
                    if attempt < 5 and any(code in str(exc) for code in ("429", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                        wait_s = min(65, 10 * (attempt + 1))
                        logger.warning("Gemini rate/load limit hit (%s). Sleeping %ds...", type(exc).__name__, wait_s)
                        time.sleep(wait_s)
                        continue
                    raise
            raise RuntimeError(f"Gemini generation failed: {last_exc}")

        response = self.model.generate_content(
            full_content,
            generation_config={"temperature": self.temperature, "max_output_tokens": self.max_tokens},
        )
        return response.text.strip()


class OpenAIGenerator(LLMGenerator):
    """OpenAI API generator."""

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set.")

        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content.strip()


class LocalHFGenerator(LLMGenerator):
    """Hugging Face transformers generator."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        temperature: float = 0.1,
        max_new_tokens: int = 512,
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        logger.info("Loading local HF model %s...", model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device,
            torch_dtype="auto",
        )
        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
        )

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        formatted = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        output = self.pipe(formatted)
        return output[0]["generated_text"][len(formatted) :].strip()


class FallbackGenerator(LLMGenerator):
    """
    Extractive fallback generator for offline testing without an active API key.
    Synthesizes an answer from the prompt context and cites matching [arxiv_id] tags.
    """

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        lines = prompt.splitlines()
        context_lines = [l for l in lines if "[" in l and "]" in l]
        if not context_lines:
            return "Based on the provided context, not found in context."

        # Extract cited IDs
        import re

        cites = list(set(re.findall(r"\[([0-9]{4}\.[0-9]{4,5})\]", prompt)))
        citations = " ".join(f"[{c}]" for c in cites[:3])

        return (
            f"Based on the retrieved research papers {citations}, "
            f"the relevant techniques and methodologies address this query directly: "
            f"{context_lines[0].strip()}"
        )


def get_generator(cfg: dict[str, Any] | None = None) -> LLMGenerator:
    """Factory creating configured generator based on available keys and config."""
    cfg = cfg or load_config()
    gen_cfg = cfg.get("generator", {})
    backend = gen_cfg.get("backend", "api")

    if backend == "api":
        api_cfg = gen_cfg.get("api", {})
        provider = api_cfg.get("provider", "gemini")
        if provider == "gemini":
            if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
                try:
                    return GeminiGenerator(
                        model_name=api_cfg.get("model", "gemini-3.5-flash-lite"),
                        temperature=api_cfg.get("temperature", 0.1),
                        max_tokens=api_cfg.get("max_tokens", 1024),
                    )
                except Exception as e:
                    logger.warning("Could not initialize GeminiGenerator: %s. Using Fallback.", e)
            else:
                logger.warning("No GEMINI_API_KEY found in environment. Using FallbackGenerator.")
        elif provider == "openai":
            if os.environ.get("OPENAI_API_KEY"):
                try:
                    return OpenAIGenerator(
                        model_name=api_cfg.get("model", "gpt-4o-mini"),
                        temperature=api_cfg.get("temperature", 0.1),
                        max_tokens=api_cfg.get("max_tokens", 1024),
                    )
                except Exception as e:
                    logger.warning("Could not initialize OpenAIGenerator: %s. Using Fallback.", e)
            else:
                logger.warning("No OPENAI_API_KEY found. Using FallbackGenerator.")

    elif backend == "hf":
        hf_cfg = gen_cfg.get("hf", {})
        try:
            return LocalHFGenerator(
                model_name=hf_cfg.get("model", "Qwen/Qwen2.5-1.5B-Instruct"),
                temperature=hf_cfg.get("temperature", 0.1),
                max_new_tokens=hf_cfg.get("max_new_tokens", 512),
                device=hf_cfg.get("device", "auto"),
            )
        except Exception as e:
            logger.warning("Could not initialize LocalHFGenerator: %s. Using Fallback.", e)

    return FallbackGenerator()
