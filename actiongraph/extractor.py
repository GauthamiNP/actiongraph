"""Extraction pipeline: transcript -> structured LLM output -> grounding -> confidence -> review routing."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional, Protocol

from .dates import find_deadline
from .evidence import ground_quote
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt
from .schema import ActionItem, CommitmentType, Evidence, MeetingExtraction
from .transcript import Utterance, participants, render_numbered

DEFAULT_MODEL = os.environ.get("ACTIONGRAPH_MODEL", "claude-opus-5-5")
DEFAULT_EFFORT = os.environ.get("ACTIONGRAPH_EFFORT", "high")
REVIEW_THRESHOLD = float(os.environ.get("ACTIONGRAPH_REVIEW_THRESHOLD", "0.7"))


class ExtractionError(RuntimeError):
    pass


@dataclass
class MeetingContext:
    title: str
    meeting_date: date
    open_actions: List[dict] = field(default_factory=list)  # carried-over actions: id, action, owner, deadline


class Extractor(Protocol):
    name: str

    def extract(self, utts: List[Utterance], ctx: MeetingContext) -> MeetingExtraction: ...


# --------------------------------------------------------------------------- Claude

class ClaudeExtractor:
    """Calls Claude with a JSON-schema structured output, so the reply always validates."""

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT, client=None,
                 use_fallbacks: Optional[bool] = None):
        import anthropic

        self.model = model
        self.effort = effort
        self.client = client or anthropic.Anthropic()
        self.use_fallbacks = (os.environ.get("ACTIONGRAPH_FALLBACKS", "1") == "1"
                              if use_fallbacks is None else use_fallbacks)
        self.schema = anthropic.transform_schema(MeetingExtraction)
        self.name = f"claude:{model}:{effort}:{PROMPT_VERSION}"

    def extract(self, utts: List[Utterance], ctx: MeetingContext) -> MeetingExtraction:
        user = build_user_prompt(
            render_numbered(utts), ctx.title, ctx.meeting_date.isoformat(),
            ctx.meeting_date.strftime("%A"), participants(utts), ctx.open_actions,
        )
        kwargs = dict(
            model=self.model,
            max_tokens=32000,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": self.schema}},
        )
        if self.use_fallbacks:
            # On a safety-classifier decline, the API re-runs the request on a fallback model.
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        with self.client.beta.messages.stream(**kwargs) as stream:
            resp = stream.get_final_message()

        if resp.stop_reason == "refusal":
            raise ExtractionError(f"Model declined the request: {getattr(resp, 'stop_details', None)}")
        if resp.stop_reason == "max_tokens":
            raise ExtractionError("Output hit max_tokens; transcript may need to be split.")
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text is None:
            raise ExtractionError("No structured output returned.")
        return MeetingExtraction.model_validate_json(text)


# --------------------------------------------------------------------------- Ollama (free, local)

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("ACTIONGRAPH_OLLAMA_MODEL", "qwen3:8b")
OLLAMA_NUM_CTX = int(os.environ.get("ACTIONGRAPH_OLLAMA_NUM_CTX", "16384"))
# Reasoning models (qwen3, deepseek-r1...) "think" before answering by default, which is
# slow on a laptop. Off by default; set ACTIONGRAPH_OLLAMA_THINK=1 to compare.
OLLAMA_THINK = os.environ.get("ACTIONGRAPH_OLLAMA_THINK", "0") == "1"


def _http_post_json(url: str, body: dict, timeout: float) -> dict:
    import json
    import urllib.request

    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ollama_models(host: str = OLLAMA_HOST) -> Optional[List[str]]:
    """Names of pulled models, or None if Ollama isn't reachable."""
    import json
    import urllib.request

    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=1) as r:
            return [m.get("name", "") for m in json.loads(r.read()).get("models", [])]
    except Exception:
        return None


def _has_model(models: List[str], model: str) -> bool:
    want = model if ":" in model else model + ":latest"
    return any(m == want or m == model for m in models)


def ollama_available(host: str = OLLAMA_HOST, model: Optional[str] = None) -> bool:
    models = ollama_models(host)
    if models is None:
        return False
    return model is None or _has_model(models, model)


class OllamaExtractor:
    """Runs a local open model through Ollama. Free; nothing leaves your machine.

    Uses Ollama's structured outputs: the JSON schema goes in the `format` field, so
    generation is constrained to valid MeetingExtraction JSON (same as the Claude path).
    """

    def __init__(self, model: str = OLLAMA_MODEL, host: str = OLLAMA_HOST, num_ctx: int = OLLAMA_NUM_CTX,
                 timeout: float = 900, post=None, retries: int = 1, think: bool = OLLAMA_THINK):
        self.think = think
        self.model, self.host, self.num_ctx, self.timeout, self.retries = model, host, num_ctx, timeout, retries
        self.post = post or _http_post_json
        self.schema = MeetingExtraction.model_json_schema()
        self.name = f"ollama:{model}{':think' if think else ''}:{PROMPT_VERSION}"

    def extract(self, utts: List[Utterance], ctx: MeetingContext) -> MeetingExtraction:
        user = build_user_prompt(
            render_numbered(utts), ctx.title, ctx.meeting_date.isoformat(),
            ctx.meeting_date.strftime("%A"), participants(utts), ctx.open_actions,
        )
        return self.structured(SYSTEM_PROMPT, user, MeetingExtraction)

    def structured(self, system: str, user: str, model_cls):
        """One schema-constrained call; returns a validated `model_cls` instance."""
        import urllib.error

        from pydantic import ValidationError

        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user + "\n\nRespond with JSON matching the schema."}],
            "format": model_cls.model_json_schema(),
            "stream": False,
            # Ollama's default context (2-4k tokens) silently truncates long transcripts.
            "options": {"temperature": 0, "num_ctx": self.num_ctx},
            "think": self.think,
        }
        last_err: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                resp = self.post(f"{self.host}/api/chat", body, self.timeout)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise ExtractionError(f"Ollama model '{self.model}' is not pulled. "
                                          f"Run `ollama pull {self.model}`, or use --extractor baseline.") from e
                detail = e.read().decode(errors="replace")[:300]
                if "think" in detail.lower() and "think" in body:
                    body.pop("think")
                    continue
                raise ExtractionError(f"Ollama returned HTTP {e.code}: {detail}") from e
            except OSError as e:
                raise ExtractionError(
                    f"Could not reach Ollama at {self.host}. Is it running (`ollama serve`) and is "
                    f"the model pulled (`ollama pull {self.model}`)? ({e})") from e
            if "error" in resp:
                if "think" in str(resp["error"]).lower() and "think" in body:
                    body.pop("think")  # model has no thinking switch: retry without it
                    continue
                raise ExtractionError(f"Ollama error: {resp['error']}")
            if resp.get("done_reason") == "length":
                last_err = ExtractionError("Ollama output was cut off; raise ACTIONGRAPH_OLLAMA_NUM_CTX.")
                continue
            try:
                return model_cls.model_validate_json(resp["message"]["content"])
            except (ValidationError, KeyError) as e:
                last_err = e
        raise ExtractionError(f"Ollama returned output that does not match the schema: {last_err}")


# --------------------------------------------------------------------------- Free hosted APIs (OpenAI-compatible)

# Free tiers that speak the OpenAI chat-completions protocol. Model names change often;
# override with ACTIONGRAPH_API_MODEL.
PRESETS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "model": "openai/gpt-oss-20b"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "key_env": "GEMINI_API_KEY",
               "model": "gemini-2.5-flash"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY",
                   "model": "meta-llama/llama-3.3-70b-instruct:free"},
}


class OpenAICompatExtractor:
    """Extractor for free hosted models (Groq, Google Gemini, OpenRouter free models).

    Sends the MeetingExtraction schema as `response_format: json_schema` (strict). If a
    provider rejects that, falls back to JSON mode with the schema in the prompt. Either
    way the reply is validated against the Pydantic schema and retried once if invalid.
    """

    def __init__(self, provider: str, model: Optional[str] = None, api_key: Optional[str] = None,
                 base_url: Optional[str] = None, post=None, timeout: float = 300, retries: int = 1):
        if provider not in PRESETS:
            raise ValueError(f"Unknown provider {provider!r}; choose from {sorted(PRESETS)}")
        p = PRESETS[provider]
        self.provider = provider
        self.base_url = (base_url or os.environ.get("ACTIONGRAPH_API_BASE_URL") or p["base_url"]).rstrip("/")
        self.model = model or os.environ.get("ACTIONGRAPH_API_MODEL") or p["model"]
        self.api_key = api_key or os.environ.get(p["key_env"])
        if not self.api_key:
            raise ExtractionError(f"Set {p['key_env']} (free key) to use the {provider} extractor.")
        self.post = post or self._post
        self.timeout, self.retries = timeout, retries
        self.schema = MeetingExtraction.model_json_schema()
        self.name = f"{provider}:{self.model}:{PROMPT_VERSION}"

    def _post(self, url: str, body: dict, timeout: float) -> dict:
        import json
        import urllib.error
        import urllib.request

        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            return {"error": {"status": e.code, "message": e.read().decode(errors="replace")[:500]}}

    def extract(self, utts: List[Utterance], ctx: MeetingContext) -> MeetingExtraction:
        user = build_user_prompt(
            render_numbered(utts), ctx.title, ctx.meeting_date.isoformat(),
            ctx.meeting_date.strftime("%A"), participants(utts), ctx.open_actions,
        )
        return self.structured(SYSTEM_PROMPT, user, MeetingExtraction)

    def structured(self, system: str, user: str, model_cls):
        """One schema-constrained call; returns a validated `model_cls` instance."""
        import json
        from pydantic import ValidationError

        schema = model_cls.model_json_schema()
        strict_fmt = {"type": "json_schema",
                      "json_schema": {"name": model_cls.__name__, "strict": True, "schema": schema}}
        json_mode_note = ("\n\nReply with a single JSON object that matches this JSON schema:\n"
                          + json.dumps(schema))
        modes = [(strict_fmt, ""), ({"type": "json_object"}, json_mode_note)]
        last_err: object = None
        for fmt, extra in modes:
            for _ in range(self.retries + 1):
                body = {"model": self.model, "temperature": 0, "response_format": fmt,
                        "messages": [{"role": "system", "content": system},
                                     {"role": "user", "content": user + extra}]}
                resp = self.post(f"{self.base_url}/chat/completions", body, self.timeout)
                if "error" in resp:
                    err = resp["error"]
                    status = err.get("status") if isinstance(err, dict) else None
                    last_err = err
                    if status in (401, 403):
                        raise ExtractionError(f"{self.provider} rejected the API key: {err}")
                    if status == 429:
                        raise ExtractionError(f"{self.provider} free-tier rate limit hit; wait a minute. {err}")
                    break  # schema mode unsupported or other error: try the next mode
                choice = resp["choices"][0]
                if choice.get("finish_reason") == "length":
                    last_err = "output cut off (finish_reason=length)"
                    continue
                try:
                    return model_cls.model_validate_json(choice["message"]["content"] or "")
                except (ValidationError, KeyError, TypeError) as e:
                    last_err = e
        raise ExtractionError(f"{self.provider} did not return valid structured output: {last_err}")


# --------------------------------------------------------------------------- Baseline

_FIRST_PERSON = re.compile(
    r"\b(I'll|I will|I'm going to|I am going to|I can|let me|I'll try to|leave it with me|I've got it|"
    r"I'll take|I'll handle|I'll own|I'll get)\b(.*)", re.I)
_HEDGE = re.compile(r"\b(take a look|look into|check|probably|try|maybe|see if|dig into|think about|"
                    r"leave it with me|circle back|poke at|ping)\b", re.I)
_REQUEST = re.compile(r"\b(can you|could you|would you|will you)\b(.*)", re.I)
_ACCEPT = re.compile(r"^\s*(sure|yes|yep|yeah|will do|on it|ok|okay|absolutely|happy to|got it|no problem)\b", re.I)
_PAST = re.compile(r"\b(already|yesterday|last week)\b", re.I)


class BaselineExtractor:
    """Regex/heuristic extractor. Needs no API key; used as an eval baseline and in tests."""

    name = "baseline-rules"

    def extract(self, utts: List[Utterance], ctx: MeetingContext) -> MeetingExtraction:
        items: List[ActionItem] = []
        for i, u in enumerate(utts):
            for sent in re.split(r"(?<=[.!?])\s+", u.text):
                m = _FIRST_PERSON.search(sent)
                if m and not _PAST.search(sent) and not sent.strip().endswith("?"):
                    items.append(self._item(sent, u, ctx, [Evidence(quote=sent.strip(), line=u.line, speaker=u.speaker)]))
            rq = _REQUEST.search(u.text)
            if rq and i + 1 < len(utts):
                nxt = utts[i + 1]
                if nxt.speaker != u.speaker and _ACCEPT.match(nxt.text):
                    req_sent = next(s for s in re.split(r"(?<=[.!?])\s+", u.text) if _REQUEST.search(s))
                    ans = re.split(r"(?<=[.!?])\s+", nxt.text)[0]
                    items.append(self._item(req_sent, nxt, ctx, [
                        Evidence(quote=req_sent.strip(), line=u.line, speaker=u.speaker),
                        Evidence(quote=ans.strip(), line=nxt.line, speaker=nxt.speaker)]))
        return MeetingExtraction(summary="(baseline extractor: no summary)", action_items=items,
                                 decisions=[], blockers=[], follow_ups=[], prior_action_updates=[])

    @staticmethod
    def _item(sent: str, owner_utt: Utterance, ctx: MeetingContext, ev: List[Evidence]) -> ActionItem:
        dl_text, dl = find_deadline(" ".join(e.quote for e in ev), ctx.meeting_date)
        implicit = bool(_HEDGE.search(sent)) and dl is None
        return ActionItem(
            action=sent.strip()[:160], owner=owner_utt.speaker,
            deadline=dl.isoformat() if dl else None, deadline_text=dl_text,
            commitment_type=CommitmentType.implicit if implicit else CommitmentType.explicit,
            confidence=0.6 if implicit else 0.8, ambiguity_notes=None, evidence=ev)


# --------------------------------------------------------------------------- Post-processing

@dataclass
class ProcessedAction:
    item: ActionItem
    grounded: bool
    final_confidence: float
    needs_review: bool
    review_reasons: List[str]
    evidence_lines: List[int]


def score_action(item: ActionItem, utts: List[Utterance], threshold: float = REVIEW_THRESHOLD) -> ProcessedAction:
    from .evidence import match_participant

    reasons: List[str] = []
    if item.owner is not None and item.owner.strip().lower() in ("", "null", "none", "unknown", "n/a", "tbd"):
        item.owner = None  # small models sometimes write the string "null"
    people = {p.lower() for p in participants(utts)}
    if item.owner and item.owner.lower() not in people:
        fixed = match_participant(item.owner, participants(utts))
        if fixed:
            item.owner = fixed  # "Priya (accepted)" / "priya" -> "Priya"
    conf = max(0.0, min(1.0, item.confidence))

    results = [ground_quote(e.quote, e.line, utts) for e in item.evidence]
    grounded = bool(results) and all(r.grounded for r in results)
    lines = [r.line for r in results if r.line]
    if any(r.fuzzy for r in results):
        reasons.append("evidence is near-verbatim, not exact")
        conf *= 0.9
    if not item.evidence:
        reasons.append("no evidence cited")
    elif not grounded:
        reasons.append("evidence quote not found in transcript")
        conf = min(conf, 0.2)
    if item.owner is None:
        reasons.append("no owner")
        conf *= 0.6
    elif item.owner.lower() not in people:
        reasons.append(f"owner '{item.owner}' is not a speaker in this meeting")
        conf *= 0.75
    if item.deadline_text and not item.deadline:
        reasons.append("deadline mentioned but not resolvable")
        conf *= 0.9
    if item.commitment_type == CommitmentType.implicit:
        conf *= 0.95
    if item.ambiguity_notes:
        reasons.append(item.ambiguity_notes)
        conf *= 0.85
    conf = round(conf, 3)
    needs_review = (not grounded) or conf < threshold
    if needs_review and conf < threshold and not reasons:
        reasons.append("low model confidence")
    return ProcessedAction(item, grounded, conf, needs_review, reasons, lines)


def evidence_grounded(evidence: List[Evidence], utts: List[Utterance]) -> bool:
    return bool(evidence) and all(ground_quote(e.quote, e.line, utts).grounded for e in evidence)


def _has_credentials() -> bool:
    if any(os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")):
        return True
    return os.path.isdir(os.path.expanduser("~/.config/anthropic"))  # `ant auth login` profile


def get_extractor(kind: Optional[str] = None) -> Extractor:
    """baseline | ollama | groq | gemini | openrouter | claude.

    Auto (free options first): Ollama if running, else a free hosted API whose key is set,
    else Claude if Anthropic credentials exist, else the rule-based baseline.
    """
    kind = kind or os.environ.get("ACTIONGRAPH_EXTRACTOR") or _auto_kind()
    if kind == "baseline":
        return BaselineExtractor()
    if kind == "ollama":
        return OllamaExtractor()
    if kind in PRESETS:
        return OpenAICompatExtractor(kind)
    if kind == "claude":
        return ClaudeExtractor()
    raise ValueError(f"Unknown extractor {kind!r}")


EXTRACTOR_CHOICES = ["baseline", "ollama", *PRESETS, "claude"]


def _auto_kind() -> str:
    import sys

    models = ollama_models()
    if models is not None:
        if _has_model(models, OLLAMA_MODEL):
            return "ollama"
        print(f"warning: Ollama is running but model '{OLLAMA_MODEL}' is not pulled "
              f"(run `ollama pull {OLLAMA_MODEL}`); using another extractor.", file=sys.stderr)
    for name, p in PRESETS.items():
        if os.environ.get(p["key_env"]):
            return name
    return "claude" if _has_credentials() else "baseline"
