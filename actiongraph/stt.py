"""Speech-to-text for meeting audio, using faster-whisper (local, free).

    pip install "actiongraph[audio]"              # transcription
    pip install "actiongraph[audio,diarize]"      # + automatic speaker identification

With diarization on (default when pyannote is installed and HF_TOKEN is set), each
segment gets a speaker label and the pipeline's `identify_speakers()` turns labels into names from
cues like "Priya, can you...?" or "I'm Priya". Without it, speakers are "Unknown".
"""

from __future__ import annotations

import os
from typing import List, Optional

from .speakers import assign_speakers, diarize
from .transcript import Utterance, parse_segments

WHISPER_MODEL = os.environ.get("ACTIONGRAPH_WHISPER_MODEL", "small")


def _diarization_available() -> bool:
    try:
        import pyannote.audio  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("HF_TOKEN"))


def transcribe(audio_path: str, model_size: str = WHISPER_MODEL, diarize_speakers: Optional[bool] = None) -> List[Utterance]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Audio transcription needs faster-whisper: pip install 'actiongraph[audio]'") from e
    model = WhisperModel(model_size, device="auto", compute_type="auto")
    segments, _info = model.transcribe(audio_path, vad_filter=True)
    segs = [(s.start, s.end, s.text.strip()) for s in segments]

    if diarize_speakers is None:
        diarize_speakers = _diarization_available()
    if diarize_speakers:
        labelled = assign_speakers(segs, diarize(audio_path))
        # names are filled in by the pipeline (rules + LLM) when the meeting is processed
        return parse_segments([{"speaker": sp, "text": t, "start": st} for sp, t, st in labelled])
    return parse_segments([{"speaker": "Unknown", "text": t, "start": st} for st, _e, t in segs])
