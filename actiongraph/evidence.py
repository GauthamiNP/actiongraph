"""Evidence grounding: check that every quote the model cites really is in the transcript.

A quote counts as grounded when, after normalising case/punctuation/whitespace, it is
a substring of the cited line (or, failing that, of any line: the model may cite the
wrong line number). Items whose evidence cannot be grounded are flagged as
hallucinations and never auto-accepted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from .transcript import Utterance

_NORM_RE = re.compile(r"[^a-z0-9' ]+")


def norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'")
    s = _NORM_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class GroundingResult:
    grounded: bool
    line: Optional[int]  # corrected line number
    exact_line_match: bool


def ground_quote(quote: str, cited_line: int, utts: List[Utterance]) -> GroundingResult:
    q = norm(quote)
    if len(q) < 3:
        return GroundingResult(False, None, False)
    by_line = {u.line: u for u in utts}
    u = by_line.get(cited_line)
    if u and q in norm(u.text):
        return GroundingResult(True, cited_line, True)
    for u in utts:
        if q in norm(u.text):
            return GroundingResult(True, u.line, False)
    # quote may span two consecutive utterances
    for a, b in zip(utts, utts[1:]):
        if q in norm(a.text + " " + b.text):
            return GroundingResult(True, a.line, a.line == cited_line)
    return GroundingResult(False, None, False)
