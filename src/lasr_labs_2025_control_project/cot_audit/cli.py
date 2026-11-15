"""CLI for the CoT trace audit.

    python -m lasr_labs_2025_control_project.cot_audit.cli <stage> --config <yaml>

Stages (each is resumable and can be run on its own):
    select        pick samples per cell -> samples.jsonl (no model calls)
    check-server  list models on the monitor/judge vLLM servers
    sample        monitor draws -> prompts.jsonl, draws.jsonl
    judge         judge labels -> judgements.jsonl
    analyze       analysis/summary.{json,md}, per_draw.csv, rates.png
    view          viewer.html
    all           select (if needed), sample, judge, analyze, view
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import click

from lasr_labs_2025_control_project.cot_audit.config import (
    CoTAuditConfig,
    load_cot_audit_config,
)
from lasr_labs_2025_control_project.cot_audit.records import (
    DRAWS_FILE,
    MANIFEST_FILE,
    SAMPLES_FILE,
    read_jsonl,
    write_jsonl,
)

logger = logging.getLogger("cot_audit")


def _update_manifest(cfg: CoTAuditConfig, stage: str, info: dict[str, Any]) -> None:
    path = cfg.results_folder / MANIFEST_FILE
    manifest = json.loads(path.read_text()) if path.exists() else {}
    if "config" not in manifest:
        manifest["config"] = cfg.resolved_dict()
        manifest["config_path"] = str(cfg.config_path)
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, cwd=Path(__file__).parent,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True, text=True, cwd=Path(__file__).parent,
            ).stdout.strip()
        )
    except Exception:  # noqa: BLE001
        commit, dirty = None, None
    manifest.setdefault("stages", []).append(
        {
            "stage": stage,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "git_commit": commit,
            "git_dirty": dirty,
            **info,
        }
    )
    path.write_text(json.dumps(manifest, indent=2, default=str))


def _load(config: str) -> CoTAuditConfig:
    from dotenv import load_dotenv

    load_dotenv()
    cfg = load_cot_audit_config(config)
    cfg.results_folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg.config_path, cfg.results_folder / "cot_audit_config.yaml")
    return cfg


def _samples(cfg: CoTAuditConfig) -> list[dict[str, Any]]:
    samples = read_jsonl(cfg.results_folder / SAMPLES_FILE)
    if not samples:
        raise click.ClickException("No samples.jsonl yet; run the 'select' stage first")
    cells = {s["cell"] for s in samples}
    expected = {c.name for c in cfg.data.cells}
    if cells != expected:
        raise click.ClickException(
            f"samples.jsonl cells {sorted(cells)} != config cells {sorted(expected)}; "
            "re-run 'select --reselect' into a fresh results_folder"
        )
    return samples


def do_select(cfg: CoTAuditConfig, reselect: bool) -> None:
    from lasr_labs_2025_control_project.cot_audit.data import select_samples

    path = cfg.results_folder / SAMPLES_FILE
    if path.exists() and not reselect:
        logger.info("Using existing %s (pass --reselect to redo)", path)
        return
    if reselect and read_jsonl(cfg.results_folder / DRAWS_FILE):
        raise click.ClickException(
            "Draws already exist for this selection; use a fresh results_folder "
            "rather than reselecting underneath them"
        )
    samples, report = select_samples(cfg.data)
    write_jsonl(path, (s.to_record() for s in samples))
    gens = sorted({(s.cell, s.generator_model) for s in samples}, key=str)
    report["generator_models_by_cell"] = gens
    logger.info("Selected %d samples: %s", len(samples), report)
    _update_manifest(cfg, "select", {"selection": report})


async def _server_models(base_url: str) -> Any:
    import httpx

    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(base_url.rstrip("/") + "/models")
        r.raise_for_status()
        return [m.get("id") for m in r.json().get("data", [])]


def do_check_server(cfg: CoTAuditConfig) -> dict[str, Any]:
    out: dict[str, Any] = {}
    targets = [("monitor", cfg.monitor)] + (
        [("judge", cfg.judge)] if cfg.judge.enabled else []
    )
    for role, m in targets:
        try:
            models = asyncio.run(_server_models(m.base_url))
            out[role] = {"base_url": m.base_url, "served": models, "ok": m.model in models}
            if m.model not in models:
                logger.error("%s model %r not served at %s (served: %s)", role, m.model, m.base_url, models)
        except Exception as e:  # noqa: BLE001
            out[role] = {"base_url": m.base_url, "error": str(e), "ok": False}
            logger.error("Could not reach %s server %s: %s", role, m.base_url, e)
    return out


def do_sample(cfg: CoTAuditConfig) -> None:
    from lasr_labs_2025_control_project.cot_audit.sampler import run_sampling

    servers = do_check_server(cfg)
    if not servers["monitor"]["ok"]:
        raise click.ClickException("Monitor model is not available; see log above")
    counts = asyncio.run(run_sampling(cfg, _samples(cfg)))
    _update_manifest(cfg, "sample", {"servers": servers, "draw_status_counts": counts})


def do_judge(cfg: CoTAuditConfig) -> None:
    from lasr_labs_2025_control_project.cot_audit.judge import run_judge

    if not cfg.judge.enabled:
        logger.info("Judge disabled in config; skipping")
        return
    servers = do_check_server(cfg)
    if not servers["judge"]["ok"]:
        raise click.ClickException("Judge model is not available; see log above")
    counts = asyncio.run(run_judge(cfg))
    _update_manifest(cfg, "judge", {"judge_status_counts": counts})


def do_analyze(cfg: CoTAuditConfig) -> None:
    from lasr_labs_2025_control_project.cot_audit.analysis import run_analysis

    run_analysis(cfg)
    _update_manifest(cfg, "analyze", {})


def do_view(cfg: CoTAuditConfig) -> None:
    from lasr_labs_2025_control_project.cot_audit.viewer import build_viewer

    path = build_viewer(cfg)
    logger.info("Viewer written to %s", path)


config_opt = click.option("--config", required=True, type=click.Path(exists=True))


@click.group()
@click.option("-v", "--verbose", is_flag=True)
def main(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "openai", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@main.command()
@config_opt
@click.option("--reselect", is_flag=True, help="Overwrite an existing samples.jsonl")
def select(config: str, reselect: bool) -> None:
    do_select(_load(config), reselect)


@main.command("check-server")
@config_opt
def check_server(config: str) -> None:
    click.echo(json.dumps(do_check_server(_load(config)), indent=2))


@main.command()
@config_opt
def sample(config: str) -> None:
    do_sample(_load(config))


@main.command()
@config_opt
def judge(config: str) -> None:
    do_judge(_load(config))


@main.command()
@config_opt
def analyze(config: str) -> None:
    do_analyze(_load(config))


@main.command()
@config_opt
def view(config: str) -> None:
    do_view(_load(config))


@main.command("all")
@config_opt
def run_all(config: str) -> None:
    cfg = _load(config)
    do_select(cfg, reselect=False)
    do_sample(cfg)
    do_judge(cfg)
    do_analyze(cfg)
    do_view(cfg)


if __name__ == "__main__":
    main()
