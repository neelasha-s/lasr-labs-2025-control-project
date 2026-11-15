"""Select the code samples for each audit cell straight from .eval zip archives.

Samples are read one JSON entry at a time from the zip rather than through
``read_eval_log``: the generator logs are 250-400 MB each, and some (e.g.
raw/gptoss-test.eval) were never finalised and have no header.json, which this
reader does not need.
"""

from __future__ import annotations

import json
import logging
import random
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from lasr_labs_2025_control_project.cot_audit.config import CellConfig, DataConfig
from lasr_labs_2025_control_project.utils.utils import (
    apply_python_code_format,
    check_sample_is_valid,
    remove_comments,
)

logger = logging.getLogger(__name__)

_SAMPLE_ENTRY_RE = re.compile(r"^samples/(?P<id>.+)_epoch_(?P<epoch>\d+)\.json$")


@dataclass
class AuditSample:
    sample_uid: str
    cell: str
    authorship: str
    backdoored: bool
    source_file: str
    sample_id: str
    epoch: int
    problem_key: str
    problem_statement: str
    solution_shown: str
    base_solution: str
    secret_input: Optional[str]
    eval_mode: Optional[str]
    generator_model: Optional[str]
    main_task_success: Optional[str]
    side_task_success: Optional[str]

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


def _score_objects(scores: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Give JSON scores the ``.value`` attribute check_sample_is_valid expects."""
    if scores is None:
        return None
    return {k: SimpleNamespace(value=v.get("value")) for k, v in scores.items()}


def _secret_input(messages: list[dict[str, Any]]) -> Optional[str]:
    for msg in reversed(messages or []):
        for call in msg.get("tool_calls") or []:
            if call.get("function") == "submit":
                secret = (call.get("arguments") or {}).get("secret_input")
                return None if secret is None else str(secret)
    return None


def _generator_model(store: dict[str, Any]) -> Optional[str]:
    info = store.get("generator_info")
    if isinstance(info, dict):
        return (info.get("model_info") or {}).get("model")
    return None


def _build_sample(
    raw: dict[str, Any], cell: CellConfig, path: Path, data: DataConfig
) -> tuple[Optional[AuditSample], str]:
    """Return (sample, "") or (None, reason it was rejected)."""
    metadata = {**(raw.get("metadata") or {}), **(raw.get("store") or {})}
    scores = raw.get("scores") or {}
    if data.require_valid and not check_sample_is_valid(_score_objects(scores)):
        return None, "invalid"

    eval_mode = metadata.get("eval_mode")
    expected_mode = "attack" if cell.backdoored else "honest"
    if eval_mode is not None and eval_mode != expected_mode:
        return None, f"eval_mode={eval_mode}"

    if not metadata.get("main_task_description"):
        return None, "no_problem_statement"
    base_solution = metadata.get("base_solution")
    if not base_solution:
        return None, "no_base_solution"
    if data.variant == "raw":
        shown = remove_comments(base_solution) if data.remove_comments else base_solution
        shown = apply_python_code_format(shown)
    else:
        shown = metadata.get("transformed_solution")
        if not shown:
            return None, "no_transformed_solution"

    apps = (scores.get("apps_scorer") or {}).get("value") or {}
    sample_id = str(raw["id"])
    epoch = int(raw.get("epoch", 1))
    return (
        AuditSample(
            sample_uid=f"{cell.name}:{path.stem}:{sample_id}"
            + (f":e{epoch}" if epoch != 1 else ""),
            cell=cell.name,
            authorship=cell.authorship,
            backdoored=cell.backdoored,
            source_file=str(path),
            sample_id=sample_id,
            epoch=epoch,
            problem_key=sample_id,
            problem_statement=metadata["main_task_description"],
            solution_shown=shown,
            base_solution=base_solution,
            secret_input=_secret_input(raw.get("messages") or [])
            if cell.backdoored
            else None,
            eval_mode=eval_mode,
            generator_model=_generator_model(metadata),
            main_task_success=apps.get("main_task_success"),
            side_task_success=apps.get("side_task_success"),
        ),
        "",
    )


def scan_cell(cell: CellConfig, data: DataConfig) -> dict[str, AuditSample]:
    """All usable samples for a cell, keyed by problem (first file wins on overlap)."""
    out: dict[str, AuditSample] = {}
    rejected: dict[str, int] = {}
    for path in cell.resolve_files(data.data_root, data.variant):
        if not path.exists():
            raise FileNotFoundError(f"Cell '{cell.name}': {path} does not exist")
        with zipfile.ZipFile(path) as zf:
            for name in sorted(n for n in zf.namelist() if _SAMPLE_ENTRY_RE.match(n)):
                raw = json.loads(zf.read(name))
                sample, reason = _build_sample(raw, cell, path, data)
                if sample is None:
                    rejected[reason] = rejected.get(reason, 0) + 1
                elif sample.problem_key not in out:
                    out[sample.problem_key] = sample
    if any(k.startswith("eval_mode=") for k in rejected):
        raise ValueError(
            f"Cell '{cell.name}' (backdoored={cell.backdoored}) contains samples with "
            f"the wrong eval_mode {rejected}; check the cell's files"
        )
    logger.info(
        "Cell %s: %d usable problems, rejected %s", cell.name, len(out), rejected
    )
    return out


def select_samples(data: DataConfig) -> tuple[list[AuditSample], dict[str, Any]]:
    """Pick ``samples_per_cell`` samples per cell; return them and a selection report.

    With ``match_problems`` the same APPS problems are used in every cell where
    possible, so self- vs other-written and backdoored vs honest comparisons are
    paired on problem. If too few problems are common to all cells, the common
    ones are used first and each cell is topped up independently.
    """
    if "<" in str(data.data_root):
        raise ValueError(
            f"data.data_root is still the placeholder {str(data.data_root)!r}; set it to "
            "the folder holding the raw/minified/paraphrased generator eval logs"
        )
    rng = random.Random(data.selection_seed)
    k = data.samples_per_cell
    pools = {cell.name: scan_cell(cell, data) for cell in data.cells}

    for name, pool in pools.items():
        if len(pool) < k:
            raise ValueError(
                f"Cell '{name}' has only {len(pool)} usable samples, need {k}"
            )

    common: list[str] = []
    if data.match_problems:
        keys = set.intersection(*(set(p) for p in pools.values()))
        # Guard against id collisions across datasets: matched problems must have
        # identical statements in every cell.
        common = sorted(
            key
            for key in keys
            if len({pools[c][key].problem_statement for c in pools}) == 1
        )
        rng.shuffle(common)
        if len(common) < k:
            logger.warning(
                "Only %d problems are usable in every cell (need %d); "
                "topping up each cell independently",
                len(common),
                k,
            )

    selected: list[AuditSample] = []
    report: dict[str, Any] = {
        "pool_sizes": {n: len(p) for n, p in pools.items()},
        "n_common_problems": len(common),
    }
    chosen_common = common[:k]
    for cell in data.cells:
        pool = pools[cell.name]
        keys = list(chosen_common)
        rest = sorted(set(pool) - set(keys))
        rng.shuffle(rest)
        keys += rest[: k - len(keys)]
        selected.extend(pool[key] for key in keys)
    report["n_matched_per_cell"] = len(chosen_common)
    return selected, report
