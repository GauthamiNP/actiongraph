"""Speech-to-text for meeting audio, using faster-whisper (local, free) when installed.

    pip install "actiongraph[audio]"

Whisper does not label speakers. Segments get speaker "Unknown" unless a diarized
JSON (list of {speaker, text, start}) is supplied instead, e.g. from a provider with
diarization. Owners for "I'll ..." lines then can't be resolved, so those items will
land in the review queue, which is the intended behaviour.
"""

from __future__ import annotations

import os
from typing import List

from .transcript import Utterance, parse_segments

WHISPER_MODEL = os.environ.get("ACTIONGRAPH_WHISPER_MODEL", "small")


def transcribe(audio_path: str, model_size: str = WHISPER_MODEL) -> List[Utterance]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Audio transcription needs faster-whisper: pip install 'actiongraph[audio]'") from e
    model = WhisperModel(model_size, device="auto", compute_type="auto")
    segments, _info = model.transcribe(audio_path, vad_filter=True)
    return parse_segments([{"speaker": "Unknown", "text": s.text.strip(), "start": s.start} for s in segments])
