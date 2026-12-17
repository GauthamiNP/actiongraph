from actiongraph.speakers import assign_speakers, name_speakers
from actiongraph.transcript import parse_text

T = """Speaker 1: Okay, let's start. Priya, can you write the runbook by Thursday?
Speaker 2: Sure, I'll have it done by Thursday.
Speaker 3: Hi all, I'm Ravi, I'll look at the flaky tests.
Speaker 1: Thanks, Ravi. Tom, are you on call next week?
Speaker 4: Yes, I am."""


def test_name_speakers_from_address_and_intro():
    utts = parse_text(T)
    mapping = name_speakers(utts)
    assert mapping == {"Speaker 2": "Priya", "Speaker 3": "Ravi", "Speaker 4": "Tom"}
    assert [u.speaker for u in utts] == ["Speaker 1", "Priya", "Ravi", "Speaker 1", "Tom"]


def test_name_speakers_ignores_non_names_and_known_speakers():
    utts = parse_text("Speaker 1: Monday, can you believe it?\nSpeaker 2: No.\nMaya: Thanks, Maya.")
    assert name_speakers(utts) == {}


def test_assign_speakers_by_overlap():
    segs = [(0.0, 2.0, "hello"), (2.1, 5.0, "I'll do it"), (5.2, 6.0, "great")]
    turns = [(0.0, 2.05, "SPK_B"), (2.05, 5.1, "SPK_A"), (5.1, 6.5, "SPK_B")]
    out = assign_speakers(segs, turns)
    assert [s for s, _, _ in out] == ["Speaker 1", "Speaker 2", "Speaker 1"]


def test_rename_speaker(tmp_path):
    from datetime import date
    from actiongraph.extractor import BaselineExtractor
    from actiongraph.pipeline import process_meeting
    from actiongraph.store import Store
    s = Store(str(tmp_path / "s.db"))
    mid = process_meeting(s, "Speaker 1: I'll send the deck by Friday.\nSpeaker 2: Great.", "M",
                          date(2026, 12, 1), extractor=BaselineExtractor())
    s.rename_speaker(mid, "Speaker 1", "Ana")
    m = s.meeting(mid)
    assert m["actions"][0]["owner"] == "Ana" and m["actions"][0]["evidence"][0]["speaker"] == "Ana"
    assert "Ana" in m["participants"] and m["transcript"][0]["speaker"] == "Ana"


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer

    def structured(self, system, user, model_cls):
        return model_cls.model_validate(self.answer)


def test_llm_naming_is_verified():
    from actiongraph.speakers import llm_name_speakers
    utts = parse_text("Speaker 1: Morning. Is the deploy done, Sam?\nSpeaker 2: Yes, done.\n"
                      "Speaker 3: I'll fix the docs.")
    ans = {"speakers": [
        {"label": "Speaker 2", "name": "Sam", "quote": "Is the deploy done, Sam?"},
        {"label": "Speaker 3", "name": "Kim", "quote": "Kim will fix the docs"},  # invented quote
        {"label": "Speaker 1", "name": "Sam", "quote": "Is the deploy done, Sam?"},  # duplicate name
    ]}
    assert llm_name_speakers(utts, FakeLLM(ans)) == {"Speaker 2": "Sam"}
    assert [u.speaker for u in utts] == ["Speaker 1", "Sam", "Speaker 3"]
