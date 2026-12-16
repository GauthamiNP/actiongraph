"""Transcript loading and normalisation.

Accepts plain "Speaker: text" transcripts, WebVTT/SRT captions (with or without
speaker tags), or JSON segments from speech-to-text. Everything becomes a list of
numbered utterances so the LLM can cite line numbers and we can verify quotes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from typing import Iterable, List, Optional


@dataclass
class Utterance:
    line: int
    speaker: str
    text: str
    start: Optional[float] = None  # seconds, when known (audio / captions)

    def to_dict(self) -> dict:
        return asdict(self)


_SPEAKER_RE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?([A-Z][\w .'\-]{0,40}?)\s*:\s*(.+)$")
_TS_RE = re.compile(r"^\s*(\d{1,2}:)?\d{1,2}:\d{2}([.,]\d{1,3})?\s*-->\s*")
_VTT_VOICE_RE = re.compile(r"^<v\s+([^>]+)>(.*?)(?:</v>)?$")


def _merge(utts: Iterable[Utterance], merge: bool = True) -> List[Utterance]:
    """Drop empty lines, optionally merge consecutive lines from the same speaker, and renumber."""
    out: List[Utterance] = []
    for u in utts:
        if not u.text.strip():
            continue
        if merge and out and out[-1].speaker == u.speaker and u.speaker != "Unknown" and len(out[-1].text) < 600:
            out[-1].text = f"{out[-1].text} {u.text.strip()}"
        else:
            out.append(Utterance(0, u.speaker, u.text.strip(), u.start))
    for i, u in enumerate(out, 1):
        u.line = i
    return out


def parse_text(raw: str) -> List[Utterance]:
    raw = raw.replace("\r\n", "\n").lstrip("﻿")
    stripped = raw.lstrip()
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            return parse_segments(json.loads(stripped))
        except (json.JSONDecodeError, TypeError, KeyError):
            pass
    if stripped.startswith("WEBVTT") or "-->" in raw:
        return _parse_captions(raw)

    utts: List[Utterance] = []
    current = "Unknown"
    for line in raw.split("\n"):
        if not line.strip():
            continue
        m = _SPEAKER_RE.match(line)
        if m:
            current = m.group(1).strip()
            utts.append(Utterance(0, current, m.group(2)))
        else:
            utts.append(Utterance(0, current, line.strip()))
    return _merge(utts, merge=False)  # keep the author's line structure for plain text


def _parse_captions(raw: str) -> List[Utterance]:
    utts: List[Utterance] = []
    start = None
    for line in raw.split("\n"):
        s = line.strip()
        if not s or s == "WEBVTT" or s.isdigit() or s.startswith("NOTE"):
            continue
        if _TS_RE.match(s):
            ts = s.split("-->")[0].strip().replace(",", ".")
            parts = [float(p) for p in ts.split(":")]
            start = sum(p * 60 ** i for i, p in enumerate(reversed(parts)))
            continue
        v = _VTT_VOICE_RE.match(s)
        if v:
            utts.append(Utterance(0, v.group(1).strip(), v.group(2), start))
            continue
        m = _SPEAKER_RE.match(s)
        if m:
            utts.append(Utterance(0, m.group(1).strip(), m.group(2), start))
        else:
            utts.append(Utterance(0, utts[-1].speaker if utts else "Unknown", s, start))
    return _merge(utts)


def parse_segments(segments) -> List[Utterance]:
    """JSON list of {speaker?, text, start?} (e.g. speech-to-text output)."""
    if isinstance(segments, dict):
        segments = segments.get("segments") or segments.get("utterances") or []
    return _merge(
        Utterance(0, str(s.get("speaker") or "Unknown"), str(s["text"]), s.get("start")) for s in segments
    )


def render_numbered(utts: List[Utterance]) -> str:
    return "\n".join(f"[L{u.line}] {u.speaker}: {u.text}" for u in utts)


def participants(utts: List[Utterance]) -> List[str]:
    seen: List[str] = []
    for u in utts:
        if u.speaker not in seen and u.speaker != "Unknown":
            seen.append(u.speaker)
    return seen
