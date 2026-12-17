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
September October November December Last First Next Then Now Finally Anyway Honestly Ticket Agenda
Quick Speaking Sorry Please Wait Look Listen Postgres Redis Grafana Figma API CI SDK SSO Q1 Q2 Q3 Q4""".split())

_NAME = r"([A-Z][a-z]{1,20})"
_SELF_RES = [re.compile(p) for p in (
    rf"\b(?:I'm|I am|(?i:my name is))\s+{_NAME}\b(?!\s+(?:here|there)\b)",
    rf"^\s*(?i:hi|hey|hello)?[, ]*(?i:this is|it's)\s+{_NAME}\b",
    rf"^\s*{_NAME}\s+here\b",
)]
# Addressing someone who is expected to answer next ("Priya, can you...?", "Hugo, the update?")
# (?i:...) makes the cue words case-insensitive while names still need a capital letter.
_FORWARD_RES = [re.compile(p) for p in (
    rf"(?:^|[.!?]\s+)(?i:okay|ok|so|and|right|great|hey|hi|also)?[, ]*{_NAME}\s*,\s*(?i:can|could|would|will|are|is|do|did|what|how|when|where|you|your|any|we|should|shall|want)\b",
    rf"(?:^|[.!?]\s+)(?i:okay|ok|so|and|right|great|hey|hi|also)?[, ]*{_NAME}\s*,[^.!?]*\?",
    rf"\b(?i:over to you|go ahead|you're up|what do you think|your turn)\s*,?\s+{_NAME}\b",
    rf"\b{_NAME}\s*,\s*(?i:can|could|would|will) you\b",
    rf",\s*{_NAME}\s*\?\s*$",
    rf"^\s*{_NAME}\s*\?\s*$",
)]
# Reacting to someone who just spoke ("Thanks, Ravi.", "Good point, Zara")
_BACKWARD_RES = [re.compile(p) for p in (
    rf"\b(?i:thanks|thank you|thx|good point|agreed|nice|great|fair|noted)\s*,?\s+{_NAME}\b",
)]
_ADDRESS_RES = _FORWARD_RES + _BACKWARD_RES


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
    addressed_by: Dict[str, set] = defaultdict(set)
    for i, u in enumerate(utts):
        if is_generic(u.speaker):
            for n in _names(u.text, _SELF_RES):
                votes[u.speaker][n] += 3  # self-introductions are strong evidence
        forward = _names(u.text, _FORWARD_RES)
        if forward:
            nxt = next((v for v in utts[i + 1:i + 3] if v.speaker != u.speaker), None)
            if nxt is not None and is_generic(nxt.speaker):
                for n in forward:
                    votes[nxt.speaker][n] += 1
        backward = _names(u.text, _BACKWARD_RES)
        if backward:
            prv = next((v for v in reversed(utts[max(0, i - 2):i]) if v.speaker != u.speaker), None)
            if prv is not None and is_generic(prv.speaker):
                for n in backward:
                    votes[prv.speaker][n] += 1
        for n in forward + backward:
            addressed_by[n].add(u.speaker)  # you don't address yourself by name

    # assign greedily by strongest vote, one name per label and one label per name
    cands: List[Tuple[int, str, str]] = sorted(
        ((c, label, name) for label, cnt in votes.items() for name, c in cnt.items()), reverse=True)
    mapping: Dict[str, str] = {}
    used = {u.speaker for u in utts if not is_generic(u.speaker)}
    for c, label, name in cands:
        if c < min_votes or label in mapping or name in used or label in addressed_by[name]:
            continue
        mapping[label] = name
        used.add(name)

    # Elimination. The pool is every name someone addressed directly (so probably present).
    # A label can't be a name it addressed or talked about. When the remaining labels and
    # names pair up in only one way, assign it.
    mentions: Dict[str, set] = defaultdict(set)
    for u in utts:
        for n in re.findall(_NAME, u.text):
            mentions[u.speaker].add(n)
    labels_left = [lb for lb in dict.fromkeys(u.speaker for u in utts) if is_generic(lb) and lb not in mapping
                   and not lb.lower().startswith("unknown")]
    names_left = [n for n in addressed_by if n not in used]
    changed = True
    while changed and labels_left and names_left:
        changed = False
        if len(labels_left) == len(names_left):
            for lb in list(labels_left):
                cands = [n for n in names_left if n not in mentions[lb]]
                if len(cands) == 1:
                    mapping[lb] = cands[0]
                    labels_left.remove(lb)
                    names_left.remove(cands[0])
                    changed = True
        for n in list(names_left):
            homes = [lb for lb in labels_left if n not in mentions[lb]]
            if len(homes) == 1:  # everyone else talked about or to this person
                mapping[homes[0]] = n
                labels_left.remove(homes[0])
                names_left.remove(n)
                changed = True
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


# ------------------------------------------------------------------ LLM-assisted naming

SPEAKER_SYSTEM = """You identify who is who in a meeting transcript where speakers are labelled "Speaker 1", "Speaker 2" and so on.

For each generic label, decide which real person it is, using only evidence in the transcript:
someone being addressed by name and that label answering, someone introducing themselves, someone
being thanked right after that label spoke, or other speakers referring to what that person just said.
A speaker almost never says their own name, so a label that mentions a name is usually not that person.

Return name null when the transcript does not make it clear. A wrong name is much worse than null.
For every name you give, quote the exact transcript text (without the speaker label) that shows it."""


def llm_name_speakers(utts: List[Utterance], llm, known: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Name the labels the rules left generic, with a free LLM (Ollama / Groq / Gemini).

    `llm` is any extractor with a `structured(system, user, model_cls)` method. Every
    answer is checked: the name must appear in the transcript, the quote must be real and
    contain the name, and no name may go to two labels. Rewrites `utts` in place.
    """
    from pydantic import BaseModel, ConfigDict

    from .evidence import norm
    from .transcript import render_numbered

    class Guess(BaseModel):
        model_config = ConfigDict(extra="forbid")
        label: str
        name: Optional[str]
        quote: Optional[str]

    class Guesses(BaseModel):
        model_config = ConfigDict(extra="forbid")
        speakers: List[Guess]

    labels = [lb for lb in dict.fromkeys(u.speaker for u in utts) if is_generic(lb)
              and not lb.lower().startswith("unknown")]
    if not labels or not hasattr(llm, "structured"):
        return {}
    taken = {u.speaker for u in utts if not is_generic(u.speaker)}
    user = (f"Labels to identify: {', '.join(labels)}\n"
            f"Already identified (do not reuse these names): {', '.join(sorted(taken)) or 'none'}\n\n"
            f"<transcript>\n{render_numbered(utts)}\n</transcript>")
    try:
        res = llm.structured(SPEAKER_SYSTEM, user, Guesses)
    except Exception:
        return {}

    full = norm(" ".join(u.text for u in utts))
    mapping: Dict[str, str] = {}
    for g in res.speakers:
        if g.label not in labels or not g.name or not g.quote or g.label in mapping:
            continue
        name = g.name.strip().split()[0]
        if (name in taken or name in mapping.values() or name in _NOT_NAMES
                or norm(name) not in full.split() or norm(g.quote) not in full
                or norm(name) not in norm(g.quote).split()):
            continue
        # the label itself saying the name is evidence against, unless it is an introduction
        own = norm(" ".join(u.text for u in utts if u.speaker == g.label))
        if norm(name) in own.split() and name not in _names(" ".join(u.text for u in utts if u.speaker == g.label), _SELF_RES):
            continue
        mapping[g.label] = name
    for u in utts:
        u.speaker = mapping.get(u.speaker, u.speaker)
    return mapping


def identify_speakers(utts: List[Utterance], llm=None) -> Dict[str, str]:
    """Rules first (precise), then the LLM for what is left, if one is given."""
    mapping = name_speakers(utts)
    if llm is not None:
        mapping.update(llm_name_speakers(utts, llm))
    return mapping
