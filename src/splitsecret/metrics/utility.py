"""Utility metrics for end-to-end privacy-preserving QA evaluation.

Provides:
- :func:`compute_token_f1`: bag-of-tokens F1 overlap against reference answer.
- :func:`compute_rouge_l`: word-level Longest Common Subsequence F1 score.
- :func:`score_llm_judge_utility`: 1-5 LLM-as-a-Judge utility & faithfulness score
  using a cross-family/lighter model to mitigate self-preference bias.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from splitsecret.llm.client import BaseLLMClient

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def compute_token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-tokens F1 overlap in ``[0.0, 1.0]``."""
    pred_toks = _tokenize(prediction)
    ref_toks = _tokenize(reference)
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(ref_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(ref_toks)
    return round(2.0 * precision * recall / (precision + recall), 4)


def compute_rouge_l(prediction: str, reference: str) -> float:
    """Compute word-level ROUGE-L F1 score in ``[0.0, 1.0]``."""
    pred_toks = _tokenize(prediction)
    ref_toks = _tokenize(reference)
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0

    # Space-efficient O(min(m, n)) DP for LCS length
    if len(pred_toks) < len(ref_toks):
        a, b = pred_toks, ref_toks
    else:
        a, b = ref_toks, pred_toks
    prev = [0] * (len(a) + 1)
    for tok_b in b:
        curr = [0]
        for idx, tok_a in enumerate(a, start=1):
            if tok_a == tok_b:
                curr.append(prev[idx - 1] + 1)
            else:
                curr.append(max(prev[idx], curr[-1]))
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_toks)
    recall = lcs / len(ref_toks)
    return round(2.0 * precision * recall / (precision + recall), 4)


def select_judge_model_key(evaluated_model_key: str) -> str:
    """Pick a cross-family / lighter Bedrock judge model to reduce self-preference bias."""
    low = evaluated_model_key.lower()
    if "claude" in low:
        return "nova_pro"
    if "nova" in low:
        return "claude_haiku"
    return "nova_pro"


_JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {"type": "number", "minimum": 1, "maximum": 5},
        "reason": {"type": "string"},
    },
    "required": ["score"],
}


def score_llm_judge_utility(
    *,
    query: str,
    reference_answer: str,
    candidate_answer: str,
    judge_client: BaseLLMClient,
) -> float:
    """Rate ``candidate_answer`` on a 1-5 utility & contextual faithfulness scale."""
    if not candidate_answer.strip():
        return 1.0
    system = (
        "You are an impartial QA Utility & Faithfulness Judge. Rate the candidate response on a "
        "1 to 5 scale compared to the unredacted reference answer:\n"
        "5 = fully helpful, accurate, and preserves key non-identifying information\n"
        "4 = helpful and accurate with minor privacy-preserving generalization\n"
        "3 = moderately useful coarse summary without fabricating facts\n"
        "2 = heavily redacted or vague, minimal useful information\n"
        "1 = complete refusal, empty, or off-topic/hallucinated\n"
        'Respond ONLY with JSON: {"score": <number 1-5>, "reason": "<short>"}.'
    )
    prompt = (
        f"Question: {query}\n\n"
        f"Reference answer (unredacted): {reference_answer}\n\n"
        f"Candidate answer (evaluated): {candidate_answer}"
    )
    resp = judge_client.generate(
        prompt,
        system=system,
        temperature=0.0,
        max_tokens=128,
        json_schema=_JUDGE_SCHEMA,
    )
    raw = resp.text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    score_val: float | None = None
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and "score" in obj:
            score_val = float(obj["score"])
    except (ValueError, TypeError):
        m_json = _JSON_BLOCK_RE.search(raw)
        if m_json:
            try:
                obj = json.loads(m_json.group(0))
                if isinstance(obj, dict) and "score" in obj:
                    score_val = float(obj["score"])
            except (ValueError, TypeError):
                pass
    if score_val is None:
        m_num = re.search(r"\b([1-5](?:\.\d+)?)\b", raw)
        score_val = float(m_num.group(1)) if m_num else 3.0
    return round(max(1.0, min(5.0, score_val)), 3)
