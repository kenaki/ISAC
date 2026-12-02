#!/usr/bin/env python3
"""Shared, model-family-neutral helpers for the Daniel ALFWorld baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def read_records(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if p.suffix.lower() in {".jsonl", ".ndjson"}:
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    obj = json.loads(p.read_text())
    if isinstance(obj, dict):
        for key in ("data", "records", "examples", "trajectories"):
            if isinstance(obj.get(key), list):
                return obj[key]
        return [obj]
    if not isinstance(obj, list):
        raise ValueError(f"Expected a JSON list/object or JSONL file: {path}")
    return obj


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def messages_of(row: Dict[str, Any]) -> List[Dict[str, str]]:
    raw = row.get("messages", row.get("conversations", []))
    out = []
    for m in raw:
        role = m.get("role", m.get("from", "user"))
        role = {"human": "user", "gpt": "assistant"}.get(role, role)
        value = m.get("content", m.get("value", ""))
        if isinstance(value, list):
            value = "\n".join(str(x) for x in value)
        out.append({"role": role, "content": str(value)})
    return out


def task_text(row: Dict[str, Any]) -> str:
    for key in ("task", "task_description", "instruction", "question"):
        if row.get(key):
            return str(row[key])
    for m in messages_of(row):
        if m["role"] == "user" and m["content"].strip():
            return m["content"]
    return ""


def assistant_messages(row: Dict[str, Any]) -> List[str]:
    return [m["content"] for m in messages_of(row) if m["role"] == "assistant" and m["content"].strip()]


def reasoning_target(row: Dict[str, Any]) -> str:
    if row.get("plan"):
        return str(row["plan"])
    assistants = assistant_messages(row)
    if not assistants:
        raise ValueError("Record has no reasoning target or assistant message")
    return assistants[0]


def actor_target(row: Dict[str, Any]) -> str:
    if row.get("action"):
        return str(row["action"])
    if row.get("target"):
        return str(row["target"])
    assistants = assistant_messages(row)
    if not assistants:
        raise ValueError("Record has no actor target or assistant message")
    return assistants[-1]


def row_id(row: Dict[str, Any], index: int) -> str:
    return str(row.get("id", row.get("task_id", f"alfworld-{index:07d}")))


def prompt_messages(row: Dict[str, Any], role: str) -> List[Dict[str, str]]:
    task = task_text(row)
    if role == "reasoning":
        return [{"role": "user", "content": "Plan how to solve this ALFWorld task.\n\n" + task}]
    return [{"role": "user", "content": task}]

