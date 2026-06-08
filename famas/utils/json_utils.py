from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    payload = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                payload.append(json.loads(line))
    return payload


def to_jsonable(payload: Any) -> Any:
    if hasattr(payload, "to_dict") and callable(payload.to_dict):
        return to_jsonable(payload.to_dict())
    if is_dataclass(payload):
        return to_jsonable(asdict(payload))
    if isinstance(payload, dict):
        return {str(key): to_jsonable(value) for key, value in sorted(payload.items(), key=lambda item: str(item[0]))}
    if isinstance(payload, (list, tuple)):
        return [to_jsonable(item) for item in payload]
    return payload


def dump_json(path: str | Path, payload: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def dump_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(to_jsonable(row), ensure_ascii=False, sort_keys=True) + "\n")
