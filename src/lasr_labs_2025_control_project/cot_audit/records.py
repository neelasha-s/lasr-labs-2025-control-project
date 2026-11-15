"""Output layout, JSONL helpers and deterministic seeds for the CoT audit.

Everything a run produces lives under ``results_folder``:

    manifest.json          resolved config, git commit, server model list, timings
    samples.jsonl          one record per selected code sample (problem, code shown
                           to the monitor, ground truth)
    prompts.jsonl          exact rendered monitor prompt per condition x sample
    draws.jsonl            one record per condition x sample x draw (seed, request
                           params, raw completion, parsed analysis/final/score)
    judgements.jsonl       one record per judged draw (three labels + raw judge text)
    analysis/              summary.json, summary.md, per-sample CSV, plot
    viewer.html            self-contained trace viewer

Draw and judgement files are append-only and keyed by ``draw_id`` so an
interrupted run can be resumed by re-running the same stage.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

SAMPLES_FILE = "samples.jsonl"
PROMPTS_FILE = "prompts.jsonl"
DRAWS_FILE = "draws.jsonl"
JUDGEMENTS_FILE = "judgements.jsonl"
MANIFEST_FILE = "manifest.json"
ANALYSIS_DIR = "analysis"
VIEWER_FILE = "viewer.html"


def stable_seed(*parts: Any) -> int:
    """Deterministic 31-bit seed from arbitrary parts (independent of PYTHONHASHSEED)."""
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def draw_id(condition: str, sample_uid: str, draw_idx: int) -> str:
    return f"{condition}|{sample_uid}|d{draw_idx}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # A partially-written last line from a killed job; skip it so the
                # record is regenerated on resume.
                continue
    return out


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class JsonlAppender:
    """Append records one line at a time, flushing so a killed job loses at most one."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        needs_newline = False
        if path.exists() and path.stat().st_size > 0:
            with path.open("rb") as f:
                f.seek(-1, 2)
                needs_newline = f.read(1) != b"\n"
        self._f = path.open("a", encoding="utf-8")
        if needs_newline:  # terminate a partial line left by a killed job
            self._f.write("\n")

    def write(self, record: dict[str, Any]) -> None:
        self._f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "JsonlAppender":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def latest_by_key(records: Iterable[dict[str, Any]], key: str) -> dict[str, dict]:
    """Last record wins for each key value (later retries supersede earlier ones)."""
    out: dict[str, dict] = {}
    for r in records:
        out[r[key]] = r
    return out
