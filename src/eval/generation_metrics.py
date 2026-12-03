"""
src/eval/generation_metrics.py
------------------------------
Generation quality metrics:
  - Citation Precision & Recall (matching [arxiv_id] tags with ground-truth relevant IDs)
  - Faithfulness / Groundedness (measuring n-gram and sentence coverage against retrieved context)
  - Token F1 / Lexical overlap against reference answer
"""
from __future__ import annotations

import re
from typing import Sequence


def extract_citations(text: str) -> list[str]:
    """Extract arXiv IDs mentioned in brackets (e.g. [2106.09685])."""
    return list(dict.fromkeys(re.findall(r"\[([0-9]{4}\.[0-9]{4,5})\]", text)))


def compute_citation_metrics(
    generated_answer: str,
    relevant_ids: Sequence[str],
) -> dict[str, float]:
    """Compute citation precision, recall, and F1."""
    cited_ids = extract_citations(generated_answer)
    relevant_set = set(relevant_ids)

    if not cited_ids:
        return {"citation_precision": 0.0, "citation_recall": 0.0, "citation_f1": 0.0}

    hits = sum(1 for cid in cited_ids if cid in relevant_set)
    precision = hits / len(cited_ids)
    recall = hits / len(relevant_set) if relevant_set else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "citation_precision": round(precision, 4),
        "citation_recall": round(recall, 4),
        "citation_f1": round(f1, 4),
    }


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 score between prediction and ground truth."""
    pred_tokens = re.findall(r"\w+", prediction.lower())
    truth_tokens = re.findall(r"\w+", ground_truth.lower())

    if not pred_tokens or not truth_tokens:
        return 0.0

    common = set(pred_tokens) & set(truth_tokens)
    if not common:
        return 0.0

    precision = sum(min(pred_tokens.count(w), truth_tokens.count(w)) for w in common) / len(pred_tokens)
    recall = sum(min(pred_tokens.count(w), truth_tokens.count(w)) for w in common) / len(truth_tokens)

    if precision + recall == 0:
        return 0.0
    return round((2 * precision * recall) / (precision + recall), 4)


def compute_faithfulness(answer: str, context_texts: Sequence[str]) -> float:
    """
    Heuristic groundedness/faithfulness score:
    Checks the fraction of informative words in the generated answer that appear in the retrieved context.
    """
    ans_words = set(re.findall(r"\b[a-zA-Z]{3,}\b", answer.lower()))
    if not ans_words:
        return 0.0

    ctx_full = " ".join(context_texts).lower()
    supported = sum(1 for w in ans_words if w in ctx_full)
    return round(supported / len(ans_words), 4)


def compute_ragas_faithfulness(
    questions: Sequence[str],
    answers: Sequence[str],
    contexts: Sequence[Sequence[str]],
    model_name: str = "gemini-3.5-flash-lite",
) -> tuple[list[float], str]:
    """
    Compute RAGAS faithfulness scores using an LLM judge (Gemini or OpenAI).
    Falls back cleanly to lexical overlap `compute_faithfulness` if `ragas` or an
    API key is unavailable.

    Returns:
        (per_question_scores, method_name) where method_name is 'ragas' or 'lexical_overlap'.
    """
    import os

    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    if gemini_key or openai_key:
        try:
            from datasets import Dataset
            from ragas import RunConfig, evaluate
            from ragas.metrics import faithfulness as ragas_faithfulness

            llm = None
            embeddings = None
            if gemini_key:
                from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

                llm = ChatGoogleGenerativeAI(model=model_name, google_api_key=gemini_key, temperature=0.0)
                embeddings = GoogleGenerativeAIEmbeddings(
                    model="models/gemini-embedding-001", google_api_key=gemini_key
                )
            elif openai_key:
                from langchain_openai import ChatOpenAI, OpenAIEmbeddings

                llm = ChatOpenAI(model="gpt-4o-mini", api_key=openai_key, temperature=0.0)
                embeddings = OpenAIEmbeddings(api_key=openai_key)

            dataset = Dataset.from_dict({
                "question": list(questions),
                "answer": list(answers),
                "contexts": [list(c) for c in contexts],
            })
            result = evaluate(
                dataset,
                metrics=[ragas_faithfulness],
                llm=llm,
                embeddings=embeddings,
                run_config=RunConfig(max_workers=1, max_retries=10, max_wait=65),
            )
            df = result.to_pandas()
            scores = [
                round(float(v), 4) if v == v else 0.0  # handle NaN
                for v in df["faithfulness"].tolist()
            ]
            return scores, "ragas"
        except Exception as exc:
            import logging

            logging.getLogger(__name__).warning(
                "RAGAS faithfulness unavailable (%s); falling back to lexical overlap.", exc
            )

    fallback_scores = [compute_faithfulness(ans, ctx) for ans, ctx in zip(answers, contexts)]
    return fallback_scores, "lexical_overlap"
