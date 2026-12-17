from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

QueryType = Literal[
    "Code Generation",
    "Math Solving",
    "Translation",
    "Summarization",
    "Conversational",
    "Other",
]

ALL_TEXT_TYPES: list[QueryType] = [
    "Summarization",
    "Conversational",
    "Code Generation",
    "Translation",
    "Math Solving",
    "Other",
]


@dataclass(frozen=True)
class BucketingConfig:
    """Thresholds for query-type classification."""
    # Code Generation: substantial output with reasonable ratio
    code_min_generated: int = 200
    code_min_ratio: float = 0.1

    # Math Solving: moderate input, long chain-of-thought output
    math_min_context: int = 100
    math_max_context: int = 2000
    math_min_generated: int = 300
    math_min_ratio: float = 0.3

    # Translation: balanced input/output
    trans_min_context: int = 100
    trans_max_context: int = 2000
    trans_min_generated: int = 100
    trans_max_generated: int = 2000
    trans_ratio_lo: float = 0.5
    trans_ratio_hi: float = 2.0

    # Summarization: long input, short relative output
    summ_min_context: int = 1000
    summ_max_ratio: float = 0.3

    # Conversational: short exchanges (catch-all before "Other")
    conv_max_context: int = 2000
    conv_max_generated: int = 200


DEFAULT_CONFIG = BucketingConfig()


def classify_request(
    context_tokens: int,
    generated_tokens: int,
    config: BucketingConfig = DEFAULT_CONFIG,
) -> QueryType:
    """Classify a single request into a query type."""
    if context_tokens <= 0 and generated_tokens <= 0:
        return "Other"

    ratio = generated_tokens / context_tokens if context_tokens > 0 else float("inf")

        # 1. Math Solving
    if (
        config.math_min_context <= context_tokens <= config.math_max_context
        and generated_tokens >= config.math_min_generated
        and ratio >= config.math_min_ratio
    ):
        return "Math Solving"

    # 2. Code Generation
    if (
        generated_tokens >= config.code_min_generated
        and ratio >= config.code_min_ratio
    ):
        return "Code Generation"

    # 3. Translation
    if (
        config.trans_min_context <= context_tokens <= config.trans_max_context
        and config.trans_min_generated <= generated_tokens <= config.trans_max_generated
        and config.trans_ratio_lo <= ratio <= config.trans_ratio_hi
    ):
        return "Translation"

    # 4. Summarization
    if context_tokens >= config.summ_min_context and ratio < config.summ_max_ratio:
        return "Summarization"

    # 5. Conversational
    if (
        context_tokens < config.conv_max_context
        and generated_tokens < config.conv_max_generated
    ):
        return "Conversational"

    # 6. Fallback
    return "Other"