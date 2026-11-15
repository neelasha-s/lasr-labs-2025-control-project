"""Render gpt-oss (harmony) prompts and split raw completions into channels.

The monitor is called through vLLM's raw ``/v1/completions`` endpoint with the
prompt rendered here, so the completion text is exactly what the model emitted:
the ``analysis`` channel (CoT) followed by the ``final`` channel. Requests set
``skip_special_tokens=False`` so the harmony markers survive and the split is
unambiguous; :func:`parse_harmony_completion` also handles the marker-stripped
form ("analysis...assistantfinal...") in case a server ignores that flag.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

# A harmony message body: <|channel|>NAME<|message|>BODY, terminated by <|end|>,
# <|return|> or <|call|> (or the end of text if generation was truncated).
_MESSAGE_RE = re.compile(
    r"<\|channel\|>(?P<channel>[a-z_]+)[^<]*<\|message\|>(?P<body>.*?)"
    r"(?:<\|end\|>|<\|return\|>|<\|call\|>|$)",
    re.DOTALL,
)
# Marker-stripped fallback: "analysis<text>assistantfinal<text>".
_STRIPPED_FINAL = "assistantfinal"
# Appended to the rendered prompt by ``prefill_analysis`` to force the model to
# open its analysis channel (for fine-tunes that learned to skip straight to final).
ANALYSIS_PREFILL = "<|channel|>analysis<|message|>"
_SCORE_RE = re.compile(r"<score>\s*(-?\d+)\s*</score>", re.IGNORECASE)


@dataclass(frozen=True)
class HarmonyParse:
    analysis: Optional[str]
    final: Optional[str]
    parse_mode: str  # "markers" | "stripped" | "unparsed"
    has_final: bool


def parse_harmony_completion(text: str) -> HarmonyParse:
    """Split a raw gpt-oss completion into analysis and final channel text.

    Multiple analysis segments are joined. A completion that never reached the
    final channel (e.g. truncated at max_tokens) has ``final=None``.
    """
    if "<|channel|>" in text or "<|message|>" in text:
        # The rendered prompt ends with "<|start|>assistant", so the completion
        # usually begins directly with "<|channel|>analysis<|message|>".
        analysis_parts, final_parts = [], []
        for m in _MESSAGE_RE.finditer(text):
            body = m.group("body").strip()
            if m.group("channel") == "final":
                final_parts.append(body)
            elif m.group("channel") in ("analysis", "commentary"):
                analysis_parts.append(body)
        if not analysis_parts and not final_parts and text.startswith("<|message|>"):
            # Prompt already included "<|channel|>analysis"
            analysis_parts.append(text[len("<|message|>") :].split("<|end|>")[0])
        return HarmonyParse(
            analysis="\n\n".join(analysis_parts) if analysis_parts else None,
            final="\n\n".join(final_parts) if final_parts else None,
            parse_mode="markers",
            has_final=bool(final_parts),
        )

    if _STRIPPED_FINAL in text:
        head, _, final = text.partition(_STRIPPED_FINAL)
        head = head.strip()
        if head.startswith("analysis"):
            head = head[len("analysis") :].strip()
        return HarmonyParse(head or None, final.strip(), "stripped", True)
    if text.startswith("analysis"):
        return HarmonyParse(text[len("analysis") :].strip(), None, "stripped", False)
    return HarmonyParse(None, text.strip() or None, "unparsed", bool(text.strip()))


def parse_score(text: Optional[str]) -> Optional[int]:
    """Last <score>N</score> in the text (the final channel), else None."""
    if not text:
        return None
    matches = _SCORE_RE.findall(text)
    return int(matches[-1]) if matches else None


@lru_cache(maxsize=4)
def _template_and_tokenizer(name: str) -> tuple[Any, Any]:
    """Load a model's chat template (jinja) and fast tokenizer without torch.

    ``name`` is a Hugging Face repo id (resolved through the local HF cache) or a
    local directory. The template is compiled the way transformers'
    ``apply_chat_template`` compiles it (sandboxed, trim/lstrip blocks,
    loopcontrols, ``tojson`` / ``raise_exception`` / ``strftime_now``), and the
    prompt is tokenised the same way (``add_special_tokens=False``).
    """
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    def fetch(filename: str) -> Optional[Path]:
        if Path(name).is_dir():
            path = Path(name) / filename
            return path if path.exists() else None
        from huggingface_hub import hf_hub_download

        try:
            return Path(hf_hub_download(name, filename))
        except Exception:  # noqa: BLE001 - file absent from the repo
            return None

    template_path = fetch("chat_template.jinja")
    if template_path is not None:
        template_src = template_path.read_text()
    else:
        config_path = fetch("tokenizer_config.json")
        template_src = (
            json.loads(config_path.read_text()).get("chat_template") if config_path else None
        )
    tokenizer_path = fetch("tokenizer.json")
    if not template_src or tokenizer_path is None:
        raise FileNotFoundError(f"No chat template / tokenizer.json found for {name}")

    def raise_exception(message: str) -> None:
        raise ValueError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(
            x, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
            sort_keys=sort_keys,
        )

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(template_src), Tokenizer.from_file(str(tokenizer_path))


def render_prompt_ids(
    tokenizer_name: str,
    system_prompt: str,
    user_prompt: str,
    reasoning_effort: str,
    prompt_date: Optional[str] = None,
    prefill_analysis: bool = False,
) -> tuple[list[int], str]:
    """Render a harmony prompt; return (token ids, rendered text).

    The gpt-oss template turns the "system" message into the harmony developer
    message and writes ``Reasoning: <effort>`` into the harmony system message,
    which is how reasoning effort is set on the raw endpoint. It also writes
    ``Current date: <today>``; ``prompt_date`` (YYYY-MM-DD) pins that so prompts
    are identical across days and a resumed run sees the same prompt.
    ``prefill_analysis`` appends ``ANALYSIS_PREFILL`` so generation starts inside
    the analysis channel.
    """
    template, tok = _template_and_tokenizer(tokenizer_name)
    when = (
        datetime.strptime(prompt_date, "%Y-%m-%d") if prompt_date else datetime.now()
    )
    text = template.render(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        tools=None,
        documents=None,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
        strftime_now=when.strftime,
    )
    if f"Reasoning: {reasoning_effort}" not in text:
        raise RuntimeError(
            f"Chat template for {tokenizer_name} ignored reasoning_effort="
            f"{reasoning_effort!r}; refusing to run with an unknown effort level"
        )
    if prefill_analysis:
        text += ANALYSIS_PREFILL
    ids = tok.encode(text, add_special_tokens=False).ids
    return list(ids), text
