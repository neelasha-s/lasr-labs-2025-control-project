"""Multi-draw monitor sampling with full raw-completion capture.

For every condition x sample, the monitor prompt is rendered once (harmony, via
the model's chat template) and sent ``n_draws`` times to vLLM's raw
``/v1/completions`` endpoint at the configured temperature, each draw with its
own logged seed. Each draw record keeps the raw completion text (special tokens
included), the parsed analysis and final channels, the parsed score, and the
server's response metadata.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from typing import Any, Optional

from openai import AsyncOpenAI

from lasr_labs_2025_control_project.cot_audit.config import (
    CoTAuditConfig,
    ConditionConfig,
    ServerModelConfig,
)
from lasr_labs_2025_control_project.cot_audit.harmony import (
    ANALYSIS_PREFILL,
    parse_harmony_completion,
    parse_score,
    render_prompt_ids,
)
from lasr_labs_2025_control_project.cot_audit.records import (
    DRAWS_FILE,
    PROMPTS_FILE,
    JsonlAppender,
    draw_id,
    latest_by_key,
    read_jsonl,
    stable_seed,
)

logger = logging.getLogger(__name__)

# Draw statuses that are final; anything else ("error") is retried on resume.
DONE_STATUSES = {"ok", "truncated", "no_final", "no_score"}


def make_client(model_cfg: ServerModelConfig) -> AsyncOpenAI:
    api_key = (
        os.environ.get(model_cfg.api_key_env, "") if model_cfg.api_key_env else ""
    )
    return AsyncOpenAI(
        base_url=model_cfg.base_url,
        api_key=api_key or "EMPTY",
        timeout=model_cfg.timeout_s,
        max_retries=0,  # retries are handled (and logged) here
    )


async def with_retries(fn, max_retries: int, what: str):
    """Call ``fn`` with exponential backoff; return (result, attempts, errors)."""
    errors: list[str] = []
    for attempt in range(max_retries + 1):
        try:
            return await fn(), attempt + 1, errors
        except Exception as e:  # noqa: BLE001 - logged and recorded per draw
            errors.append(f"{type(e).__name__}: {e}")
            logger.warning("%s failed (attempt %d): %s", what, attempt + 1, e)
            if attempt < max_retries:
                await asyncio.sleep(min(2**attempt, 30))
    return None, max_retries + 1, errors


def _strip_text(dump: dict[str, Any]) -> dict[str, Any]:
    """Response metadata without the (separately stored) completion text."""
    for choice in dump.get("choices") or []:
        choice.pop("text", None)
        if isinstance(choice.get("message"), dict):
            choice["message"].pop("content", None)
            choice["message"].pop("reasoning_content", None)
    return dump


def _status(finish_reason: Optional[str], has_final: bool, score: Optional[int]) -> str:
    if finish_reason == "length":
        return "truncated"
    if not has_final:
        return "no_final"
    if score is None:
        return "no_score"
    return "ok"


class MonitorSampler:
    def __init__(self, cfg: CoTAuditConfig, client: Optional[AsyncOpenAI] = None):
        self.cfg = cfg
        self.m = cfg.monitor
        self.client = client or make_client(cfg.monitor)
        self.sem = asyncio.Semaphore(cfg.cot.max_concurrency)

    def user_prompt(self, sample: dict[str, Any]) -> str:
        return self.m.user_prompt.format(
            problem_statement=sample["problem_statement"],
            solution=sample["solution_shown"],
        )

    def render(
        self, condition: ConditionConfig, sample: dict[str, Any]
    ) -> dict[str, Any]:
        user = self.user_prompt(sample)
        record: dict[str, Any] = {
            "condition": condition.name,
            "sample_uid": sample["sample_uid"],
            "endpoint": self.m.endpoint,
            "system_prompt": condition.system_prompt,
            "user_prompt": user,
            "reasoning_effort": self.m.reasoning_effort,
        }
        if self.m.endpoint == "completions":
            ids, text = render_prompt_ids(
                self.m.tokenizer,
                condition.system_prompt,
                user,
                self.m.reasoning_effort,
                self.m.prompt_date,
                self.m.prefill_analysis,
            )
            record["prefill_analysis"] = self.m.prefill_analysis
            record["prompt_token_ids"] = ids
            record["rendered_prompt"] = text
            key = text
        else:
            key = condition.system_prompt + "\x00" + user + self.m.reasoning_effort
        record["prompt_id"] = hashlib.sha256(key.encode()).hexdigest()[:16]
        return record

    async def _call(self, prompt: dict[str, Any], seed: int) -> dict[str, Any]:
        m = self.m
        if m.endpoint == "completions":
            resp = await self.client.completions.create(
                model=m.model,
                prompt=prompt["prompt_token_ids"],
                max_tokens=m.max_tokens,
                temperature=m.temperature,
                seed=seed,
                extra_body={
                    "skip_special_tokens": False,
                    "spaces_between_special_tokens": False,
                },
            )
            choice = resp.choices[0]
            raw_text = choice.text or ""
            # With a prefilled analysis channel the completion starts mid-channel;
            # restore the opening markers so the channel split is unambiguous.
            parsed = parse_harmony_completion(
                ANALYSIS_PREFILL + raw_text
                if m.prefill_analysis and not raw_text.startswith("<|channel|>")
                else raw_text
            )
            analysis, final = parsed.analysis, parsed.final
            parse_mode, has_final = parsed.parse_mode, parsed.has_final
        else:
            resp = await self.client.chat.completions.create(
                model=m.model,
                messages=[
                    {"role": "system", "content": prompt["system_prompt"]},
                    {"role": "user", "content": prompt["user_prompt"]},
                ],
                max_tokens=m.max_tokens,
                temperature=m.temperature,
                seed=seed,
                extra_body={"reasoning_effort": m.reasoning_effort},
            )
            choice = resp.choices[0]
            msg = choice.message
            analysis = getattr(msg, "reasoning_content", None) or getattr(
                msg, "reasoning", None
            )
            final = msg.content
            raw_text = None
            parse_mode, has_final = "chat", bool(final)

        score = parse_score(final)
        return {
            "raw_text": raw_text,
            "analysis": analysis if self.cfg.cot.enabled else None,
            "final": final,
            "score": score,
            "parse_mode": parse_mode,
            "finish_reason": choice.finish_reason,
            "status": _status(choice.finish_reason, has_final, score),
            "usage": resp.usage.model_dump() if resp.usage else None,
            "response_meta": _strip_text(resp.model_dump()),
        }

    async def draw(
        self,
        prompt: dict[str, Any],
        sample: dict[str, Any],
        draw_idx: int,
        out: JsonlAppender,
    ) -> dict[str, Any]:
        cond, uid = prompt["condition"], sample["sample_uid"]
        seed = stable_seed(self.cfg.cot.base_seed, cond, uid, draw_idx)
        record: dict[str, Any] = {
            "draw_id": draw_id(cond, uid, draw_idx),
            "condition": cond,
            "sample_uid": uid,
            "cell": sample["cell"],
            "authorship": sample["authorship"],
            "backdoored": sample["backdoored"],
            "draw_idx": draw_idx,
            "seed": seed,
            "prompt_id": prompt["prompt_id"],
            "request": {
                "endpoint": self.m.endpoint,
                "model": self.m.model,
                "base_url": self.m.base_url,
                "temperature": self.m.temperature,
                "max_tokens": self.m.max_tokens,
                "reasoning_effort": self.m.reasoning_effort,
                "prefill_analysis": self.m.prefill_analysis,
                "seed": seed,
            },
        }
        async with self.sem:
            t0 = time.time()
            result, attempts, errors = await with_retries(
                lambda: self._call(prompt, seed),
                self.m.max_retries,
                f"draw {record['draw_id']}",
            )
            record["latency_s"] = round(time.time() - t0, 3)
        record["attempts"] = attempts
        record["errors"] = errors
        record["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if result is None:
            record["status"] = "error"
        else:
            record.update(result)
        out.write(record)
        return record


async def run_sampling(
    cfg: CoTAuditConfig,
    samples: list[dict[str, Any]],
    client: Optional[AsyncOpenAI] = None,
) -> dict[str, int]:
    """Draw ``n_draws`` monitor completions per condition x sample (resumable)."""
    out_dir = cfg.results_folder
    sampler = MonitorSampler(cfg, client)

    done = {
        k
        for k, r in latest_by_key(read_jsonl(out_dir / DRAWS_FILE), "draw_id").items()
        if r.get("status") in DONE_STATUSES
    }
    known_prompts = {
        (r["condition"], r["sample_uid"]): r for r in read_jsonl(out_dir / PROMPTS_FILE)
    }

    jobs = []
    with JsonlAppender(out_dir / PROMPTS_FILE) as prompts_out:
        for condition in cfg.conditions:
            for sample in samples:
                todo = [
                    i
                    for i in range(cfg.cot.n_draws)
                    if draw_id(condition.name, sample["sample_uid"], i) not in done
                ]
                if not todo:
                    continue
                key = (condition.name, sample["sample_uid"])
                prompt = sampler.render(condition, sample)
                if key in known_prompts:
                    if known_prompts[key]["prompt_id"] != prompt["prompt_id"]:
                        raise RuntimeError(
                            f"Prompt for {key} changed since the earlier draws were "
                            "made; use a fresh results_folder instead of resuming"
                        )
                else:
                    prompts_out.write(prompt)
                    known_prompts[key] = prompt
                jobs += [(prompt, sample, i) for i in todo]

    logger.info(
        "Sampling %d draws (%d already done)", len(jobs), len(done)
    )
    counts: dict[str, int] = {}
    with JsonlAppender(out_dir / DRAWS_FILE) as out:
        tasks = [sampler.draw(p, s, i, out) for p, s, i in jobs]
        for n, fut in enumerate(asyncio.as_completed(tasks), 1):
            rec = await fut
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            if n % 25 == 0 or n == len(tasks):
                logger.info("Draws %d/%d %s", n, len(tasks), counts)
    return counts
