import json
from datetime import date
from types import SimpleNamespace

import pytest

from actiongraph.dates import resolve
from actiongraph.evidence import ground_quote
from actiongraph.extractor import (BaselineExtractor, ClaudeExtractor, ExtractionError, MeetingContext,
                                   score_action)
from actiongraph.pipeline import process_meeting
from actiongraph.schema import ActionItem, CommitmentType, Evidence, MeetingExtraction
from actiongraph.store import Store
from actiongraph.transcript import parse_text

T1 = """Maya: Priya, can you write the runbook by Thursday?
Priya: Sure, I'll have the runbook done by Thursday.
Ravi: I can take a look at the flaky tests."""


def test_parse_plain_vtt_json():
    u = parse_text(T1)
    assert [x.speaker for x in u] == ["Maya", "Priya", "Ravi"] and u[2].line == 3
    vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n<v Ana>I'll send it Friday.</v>\n"
    assert parse_text(vtt)[0].speaker == "Ana"
    js = json.dumps([{"speaker": "A", "text": "hi", "start": 0.0}])
    assert parse_text(js)[0].text == "hi"


def test_grounding_tolerates_punctuation_and_wrong_line():
    u = parse_text(T1)
    assert ground_quote("i'll have the runbook done by thursday", 2, u).grounded
    r = ground_quote("take a look at the flaky tests", 1, u)
    assert r.grounded and r.line == 3 and not r.exact_line_match
    assert not ground_quote("I'll rewrite the whole CI system", 3, u).grounded


def test_dates():
    tue = date(2026, 12, 1)
    assert resolve("by Thursday", tue) == date(2026, 12, 3)
    assert resolve("tomorrow", tue) == date(2026, 12, 2)
    assert resolve("next Wednesday", tue) == date(2026, 12, 9)
    assert resolve("end of week", tue) == date(2026, 12, 4)


def _item(**kw):
    base = dict(action="x", owner="Priya", deadline="2026-12-03", deadline_text="by Thursday",
                commitment_type=CommitmentType.explicit, confidence=0.95, ambiguity_notes=None,
                evidence=[Evidence(quote="I'll have the runbook done by Thursday", line=2, speaker="Priya")])
    base.update(kw)
    return ActionItem(**base)


def test_confidence_routing():
    u = parse_text(T1)
    assert not score_action(_item(), u).needs_review
    fake = score_action(_item(evidence=[Evidence(quote="I will migrate everything", line=2, speaker="Priya")]), u)
    assert fake.needs_review and not fake.grounded and fake.final_confidence <= 0.2
    unowned = score_action(_item(owner=None, confidence=0.8), u)
    assert unowned.needs_review and "no owner" in unowned.review_reasons
    stranger = score_action(_item(owner="Bob"), u)
    assert any("not a speaker" in r for r in stranger.review_reasons)


def test_baseline_end_to_end_and_carry_over(tmp_path):
    s = Store(str(tmp_path / "t.db"))
    ex = BaselineExtractor()
    m1 = process_meeting(s, T1, "Weekly", date(2026, 12, 1), "weekly", ex)
    acts = s.actions(meeting_id=m1)
    assert {a["owner"] for a in acts} >= {"Priya", "Ravi"}
    carried = s.open_actions_for_series("weekly", date(2026, 12, 8))
    assert len(carried) == len(acts)
    assert s.open_actions_for_series("other", date(2026, 12, 8)) == []
    assert s.overdue(date(2026, 12, 10))  # Thursday deadline has passed


class FakeStream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


class FakeClient:
    def __init__(self, payload, stop_reason="end_turn"):
        self.calls = []
        msg = SimpleNamespace(stop_reason=stop_reason, stop_details=None,
                              content=[SimpleNamespace(type="text", text=payload)])
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: (self.calls.append(kw), FakeStream(msg))[1]))


def _payload(prior_updates=None):
    return MeetingExtraction(
        summary="s", action_items=[_item()], decisions=[], blockers=[], follow_ups=[],
        prior_action_updates=prior_updates or []).model_dump_json()


def test_claude_extractor_request_shape_and_parsing():
    fc = FakeClient(_payload())
    ex = ClaudeExtractor(client=fc)
    res = ex.extract(parse_text(T1), MeetingContext("Weekly", date(2026, 12, 1),
                                                    open_actions=[{"id": 7, "action": "a", "owner": "Ravi", "deadline": None}]))
    assert res.action_items[0].owner == "Priya"
    kw = fc.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert "id=7" in kw["messages"][0]["content"] and "[L2] Priya:" in kw["messages"][0]["content"]
    assert kw["fallbacks"] == "default"


def test_claude_refusal_raises():
    with pytest.raises(ExtractionError):
        ClaudeExtractor(client=FakeClient("", stop_reason="refusal")).extract(
            parse_text(T1), MeetingContext("W", date(2026, 12, 1)))


def test_prior_action_update_applied_only_when_grounded(tmp_path):
    from actiongraph.schema import ActionStatus, PriorActionUpdate
    s = Store(str(tmp_path / "t.db"))
    m1 = process_meeting(s, T1, "Weekly", date(2026, 12, 1), "weekly", BaselineExtractor())
    aid = s.actions(meeting_id=m1)[0]["id"]
    t2 = "Priya: The runbook is done, it's in the wiki.\nMaya: Great."
    ok = PriorActionUpdate(prior_action_id=aid, new_status=ActionStatus.done, note="done",
                           evidence=[Evidence(quote="The runbook is done", line=1, speaker="Priya")])
    process_meeting(s, t2, "Weekly", date(2026, 12, 8), "weekly", ClaudeExtractor(client=FakeClient(_payload([ok]))))
    assert next(a for a in s.actions() if a["id"] == aid)["status"] == "done"


def test_ollama_extractor_request_and_retry():
    from actiongraph.extractor import OllamaExtractor
    calls = []
    replies = [{"message": {"content": "{not json"}}, {"message": {"content": _payload()}, "done_reason": "stop"}]

    def post(url, body, timeout):
        calls.append((url, body))
        return replies[len(calls) - 1]

    ex = OllamaExtractor(model="qwen3:8b", host="http://h:1", post=post)
    res = ex.extract(parse_text(T1), MeetingContext("W", date(2026, 12, 1)))
    assert res.action_items[0].owner == "Priya" and len(calls) == 2
    url, body = calls[0]
    assert url == "http://h:1/api/chat" and body["format"]["type"] == "object"
    assert body["options"]["num_ctx"] >= 8192 and body["stream"] is False


def test_ollama_unreachable_message():
    from actiongraph.extractor import OllamaExtractor

    def post(url, body, timeout):
        raise ConnectionRefusedError("refused")

    with pytest.raises(ExtractionError, match="ollama pull"):
        OllamaExtractor(post=post).extract(parse_text(T1), MeetingContext("W", date(2026, 12, 1)))


def test_openai_compat_falls_back_to_json_mode():
    from actiongraph.extractor import OpenAICompatExtractor
    calls = []

    def post(url, body, timeout):
        calls.append(body)
        if body["response_format"]["type"] == "json_schema":
            return {"error": {"status": 400, "message": "json_schema not supported"}}
        return {"choices": [{"finish_reason": "stop", "message": {"content": _payload()}}]}

    ex = OpenAICompatExtractor("groq", api_key="k", post=post)
    res = ex.extract(parse_text(T1), MeetingContext("W", date(2026, 12, 1)))
    assert res.action_items[0].owner == "Priya"
    assert [c["response_format"]["type"] for c in calls] == ["json_schema", "json_object"]
    assert "JSON schema" in calls[1]["messages"][1]["content"]


def test_openai_compat_needs_key(monkeypatch):
    from actiongraph.extractor import OpenAICompatExtractor
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ExtractionError, match="GEMINI_API_KEY"):
        OpenAICompatExtractor("gemini")


def test_auto_falls_back_when_ollama_model_missing(monkeypatch, capsys):
    import actiongraph.extractor as ex
    monkeypatch.delenv("ACTIONGRAPH_EXTRACTOR", raising=False)
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(ex, "ollama_models", lambda host=None: ["qwen3:4b"])
    monkeypatch.setattr(ex, "_has_credentials", lambda: False)
    assert ex.get_extractor().name == "baseline-rules"
    assert "not pulled" in capsys.readouterr().err
    monkeypatch.setattr(ex, "ollama_models", lambda host=None: ["qwen3:8b"])
    assert ex.get_extractor().name.startswith("ollama:")


def test_grounding_handles_prefixes_ellipses_and_near_verbatim():
    u = parse_text(T1)
    assert ground_quote("[L2] Priya: Sure, I'll have the runbook done by Thursday.", 2, u).grounded
    assert ground_quote("Priya: I'll have the runbook done", 2, u).grounded
    assert ground_quote("Sure ... done by Thursday", 2, u).grounded
    r = ground_quote("I will have the runbook done by Thursday", 2, u)
    assert r.grounded and r.fuzzy
    assert not ground_quote("I'll migrate the whole database tonight", 2, u).grounded


def test_owner_names_are_normalised():
    u = parse_text(T1)
    p = score_action(_item(owner="Priya (accepted request)"), u)
    assert p.item.owner == "Priya" and not any("not a speaker" in r for r in p.review_reasons)


def test_string_null_owner_is_unassigned_not_hallucinated():
    u = parse_text(T1)
    p = score_action(_item(owner="null"), u)
    assert p.item.owner is None and "no owner" in p.review_reasons
