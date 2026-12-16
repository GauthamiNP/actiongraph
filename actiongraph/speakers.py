"""Automatic speaker identification.

Two free steps:

1. Diarization (who spoke when): `diarize()` runs the open pyannote model
   `pyannote/speaker-diarization-3.1` locally and `assign_speakers()` labels each
   Whisper segment with the speaker that overlaps it most ("Speaker 1", "Speaker 2"...).
2. Naming (which label is which person): `name_speakers()` replaces generic labels with
   real names using cues in the conversation itself:
   - self-introductions: "I'm Priya", "this is Priya", "Priya here"
   - being addressed: "Priya, can you...?" / "Thanks, Priya" -> the next different
     speaker is probably Priya.
   Votes are counted per label; each name goes to at most one label.

Labels nobody can name stay "Speaker N"; owners for their items then go to review.
"""

from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from .transcript import Utterance

GENERIC_RE = re.compile(r"^(speaker[ _]?\d+|spk[ _]?\d+|unknown)$", re.I)

_NOT_NAMES = set("""I Okay OK So And But Yes Yeah Yep No Hi Hey Thanks Thank Great Good Sure Right Well
Also Actually Maybe Hmm Um Uh Oh Cool Perfect Fair Noted Morning Everyone All Team Guys Folks Let Can Could
Would Will Should The This That What When Where Who Why How It We You They He She Is Are Was Do Did
Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July August
September October November December Postgres Redis Grafana Figma API CI SDK SSO Q1 Q2 Q3 Q4""".split())

_NAME = r"([A-Z][a-z]{1,20})"
_SELF_RES = [re.compile(p) for p in (
    rf"\b(?:I'm|I am|this is|it's|my name is)\s+{_NAME}\b",
    rf"^\s*{_NAME}\s+here\b",
)]
_ADDRESS_RES = [re.compile(p) for p in (
    rf"(?:^|[.!?]\s+)(?:okay|ok|so|and|right|great|hey|hi)?[, ]*{_NAME}\s*,\s*(?:can|could|would|will|are|is|do|did|what|how|when|you)\b",
    rf"\b(?:thanks|thank you|over to you|go ahead|you're up)\s*,?\s+{_NAME}\b",
    rf"\b{_NAME}\s*,\s*(?:can|could|would|will) you\b",
    rf",\s*{_NAME}\s*\?\s*$",
)]


def is_generic(label: str) -> bool:
    return bool(GENERIC_RE.match(label.strip()))


def _names(text: str, patterns) -> List[str]:
    out = []
    for p in patterns:
        for m in p.finditer(text):
            n = m.group(1)
            if n not in _NOT_NAMES:
                out.append(n)
    return out


def name_speakers(utts: List[Utterance], min_votes: int = 1) -> Dict[str, str]:
    """Return {generic label: name} and rewrite the utterances in place."""
    votes: Dict[str, Counter] = defaultdict(Counter)
    for i, u in enumerate(utts):
        if is_generic(u.speaker):
            for n in _names(u.text, _SELF_RES):
                votes[u.speaker][n] += 3  # self-introductions are strong evidence
        addressed = _names(u.text, _ADDRESS_RES)
        if addressed:
            nxt = next((v for v in utts[i + 1:i + 3] if v.speaker != u.speaker), None)
            if nxt is not None and is_generic(nxt.speaker):
                for n in addressed:
                    votes[nxt.speaker][n] += 1

    # assign greedily by strongest vote, one name per label and one label per name
    cands: List[Tuple[int, str, str]] = sorted(
        ((c, label, name) for label, cnt in votes.items() for name, c in cnt.items()), reverse=True)
    mapping: Dict[str, str] = {}
    used = {u.speaker for u in utts if not is_generic(u.speaker)}
    for c, label, name in cands:
        if c < min_votes or label in mapping or name in used:
            continue
        mapping[label] = name
        used.add(name)
    for u in utts:
        u.speaker = mapping.get(u.speaker, u.speaker)
    return mapping


# ------------------------------------------------------------------ diarization

def diarize(audio_path: str) -> List[Tuple[float, float, str]]:
    """[(start, end, label)] using pyannote (free, runs locally).

    Needs `pip install "actiongraph[diarize]"` and a free Hugging Face token in HF_TOKEN
    after accepting the model terms at https://huggingface.co/pyannote/speaker-diarization-3.1
    """
    try:
        from pyannote.audio import Pipeline
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Diarization needs pyannote.audio: pip install 'actiongraph[diarize]'") from e
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("Set HF_TOKEN (free Hugging Face token) to use speaker diarization.")
    pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=token)
    ann = pipe(audio_path)
    ann = getattr(ann, "speaker_diarization", ann)  # pyannote 4 returns a wrapper
    return [(turn.start, turn.end, label) for turn, _, label in ann.itertracks(yield_label=True)]


def assign_speakers(segments: List[Tuple[float, float, str]],
                    turns: List[Tuple[float, float, str]]) -> List[Tuple[str, str, float]]:
    """Give each (start, end, text) segment the diarization label with most overlap.

    Labels are renamed to "Speaker 1", "Speaker 2"... in order of first appearance.
    Returns [(speaker, text, start)].
    """
    pretty: Dict[str, str] = {}
    out = []
    for start, end, text in segments:
        best: Optional[str] = None
        best_ov = 0.0
        for ts, te, label in turns:
            ov = min(end, te) - max(start, ts)
            if ov > best_ov:
                best, best_ov = label, ov
        if best is None:  # no overlap: nearest turn
            best = min(turns, key=lambda t: abs((t[0] + t[1]) / 2 - (start + end) / 2))[2] if turns else "Unknown"
        if best != "Unknown" and best not in pretty:
            pretty[best] = f"Speaker {len(pretty) + 1}"
        out.append((pretty.get(best, "Unknown"), text, start))
    return out
