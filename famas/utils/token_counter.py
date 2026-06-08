from __future__ import annotations


def merge_token_usage(items: list[dict[str, int]]) -> dict[str, int]:
    prompt_tokens = sum(item.get("prompt_tokens", 0) for item in items)
    completion_tokens = sum(item.get("completion_tokens", 0) for item in items)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }

