"""Evidence grounding: check that every quote the model cites really is in the transcript.

A quote counts as grounded when, after normalising case, punctuation and whitespace, it
appears in the cited line (or any line: models often cite the wrong line number).
Models also tend to copy the line prefix ("[L6] Priya: ...") or join fragments with
"...", so those are stripped / matched piece by piece. As a last step a quote that is
near-verbatim (one or two words changed) is accepted as `fuzzy`. Anything else is an
ungrounded quote: the item is flagged as a possible hallucination and sent to review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import List, Optional

from .transcript import Utterance

_NORM_RE = re.compile(r"[^a-z0-9' ]+")
_PREFIX_RE = re.compile(r"^\s*(?:\[?L\d+\]?\s*[:\-]?\s*)?(?:[A-Z][\w .'\-]{0,40}?\s*:\s+)?")
_ELLIPSIS_RE = re.compile(r"\s*(?:\.\.\.|\u2026)\s*")
FUZZY_THRESHOLD = 0.85


def norm(s: str) -> str:
    s = s.lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", " ").replace("\u201d", " ")
    s = _NORM_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class GroundingResult:
    grounded: bool
    line: Optional[int]  # corrected line number
    exact_line_match: bool
    fuzzy: bool = False


def _clean(quote: str, speakers: set) -> str:
    q = quote.strip().strip('"').strip("'").strip("\u201c\u201d")
    m = _PREFIX_RE.match(q)
    if m and m.group(0):
        head = m.group(0)
        name = re.sub(r"^\s*\[?L\d+\]?\s*[:\-]?\s*", "", head).rstrip(": ").strip()
        # only strip "Name:" when Name is a real speaker, so "Note: ..." stays intact
        if not name or name.lower() in speakers:
            q = q[len(head):]
    return q


def _find(piece: str, utts: List[Utterance], cited_line: int) -> Optional[int]:
    by_line = {u.line: u for u in utts}
    u = by_line.get(cited_line)
    if u and piece in norm(u.text):
        return cited_line
    for u in utts:
        if piece in norm(u.text):
            return u.line
    for a, b in zip(utts, utts[1:]):  # spanning two consecutive utterances
        if piece in norm(a.text + " " + b.text):
            return a.line
    return None


def _fuzzy(q: str, utts: List[Utterance], cited_line: int) -> Optional[int]:
    order = sorted(utts, key=lambda u: abs(u.line - cited_line))[:6]
    qw = q.split()
    for u in order:
        tw = norm(u.text).split()
        n = len(qw)
        for i in range(0, max(1, len(tw) - n + 1)):
            window = " ".join(tw[i:i + n + 2])
            if SequenceMatcher(None, q, window[:len(q) + 12]).ratio() >= FUZZY_THRESHOLD:
                return u.line
    return None


def ground_quote(quote: str, cited_line: int, utts: List[Utterance]) -> GroundingResult:
    speakers = {u.speaker.lower() for u in utts}
    q = norm(_clean(quote, speakers))
    if len(q) < 3:
        return GroundingResult(False, None, False)
    line = _find(q, utts, cited_line)
    if line is not None:
        return GroundingResult(True, line, line == cited_line)
    pieces = [norm(p) for p in _ELLIPSIS_RE.split(_clean(quote, speakers)) if len(norm(p)) >= 3]
    if len(pieces) > 1:
        lines = [_find(p, utts, cited_line) for p in pieces]
        if all(lines):
            return GroundingResult(True, lines[0], lines[0] == cited_line)
    if len(q.split()) >= 4:
        line = _fuzzy(q, utts, cited_line)
        if line is not None:
            return GroundingResult(True, line, line == cited_line, fuzzy=True)
    return GroundingResult(False, None, False)


def match_participant(name: Optional[str], people: List[str]) -> Optional[str]:
    """Map a model's owner string ('priya', 'Priya (accepted)', 'Priya Sharma') to a speaker."""
    if not name:
        return None
    by_lower = {p.lower(): p for p in people}
    n = re.sub(r"\(.*?\)", "", name).strip().strip(".").lower()
    if n in by_lower:
        return by_lower[n]
    first = n.split()[0] if n.split() else ""
    if first in by_lower:
        return by_lower[first]
    return None
