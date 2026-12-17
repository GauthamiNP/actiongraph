"""End-to-end processing of one meeting: parse -> carry-over context -> extract -> verify -> store."""

from __future__ import annotations

from datetime import date
from typing import List, Optional, Union

from .extractor import (Extractor, MeetingContext, evidence_grounded, get_extractor, score_action)
from .speakers import identify_speakers, is_generic
from .store import Store
from .transcript import Utterance, parse_text, participants


def _ev(evidence) -> list:
    return [e.model_dump() for e in evidence]


def process_meeting(store: Store, transcript: Union[str, List[Utterance]], title: str, meeting_date: date,
                    series: str = "default", extractor: Optional[Extractor] = None) -> int:
    utts = parse_text(transcript) if isinstance(transcript, str) else transcript
    if not utts:
        raise ValueError("Transcript is empty or could not be parsed.")
    extractor = extractor or get_extractor()
    if any(is_generic(u.speaker) for u in utts):
        # "Speaker 2" -> "Priya" where the conversation makes it clear (rules, then the LLM)
        identify_speakers(utts, extractor if hasattr(extractor, "structured") else None)

    carried = store.open_actions_for_series(series, meeting_date)
    ctx = MeetingContext(title=title, meeting_date=meeting_date, open_actions=carried)
    result = extractor.extract(utts, ctx)

    mid = store.add_meeting(title, series, meeting_date, result.summary, participants(utts),
                            [u.to_dict() for u in utts], extractor.name)

    for item in result.action_items:
        p = score_action(item, utts)
        store.add_action(
            mid, action=item.action, owner=item.owner, deadline=item.deadline, deadline_text=item.deadline_text,
            commitment_type=item.commitment_type.value, llm_confidence=item.confidence,
            confidence=p.final_confidence, grounded=p.grounded, needs_review=p.needs_review,
            review_status="pending" if p.needs_review else "auto_accepted", review_reasons=p.review_reasons,
            evidence=_ev(item.evidence))

    for d in result.decisions:
        store.add_simple("decisions", mid, {"decision": d.decision, "made_by": d.made_by,
                                            "grounded": int(evidence_grounded(d.evidence, utts)),
                                            "evidence": _ev(d.evidence)})
    for b in result.blockers:
        store.add_simple("blockers", mid, {"blocker": b.blocker, "affects": b.affects,
                                           "grounded": int(evidence_grounded(b.evidence, utts)),
                                           "evidence": _ev(b.evidence)})
    for f in result.follow_ups:
        store.add_simple("follow_ups", mid, {"topic": f.topic,
                                             "grounded": int(evidence_grounded(f.evidence, utts)),
                                             "evidence": _ev(f.evidence)})

    carried_ids = {a["id"] for a in carried}
    for u in result.prior_action_updates:
        if u.prior_action_id not in carried_ids:
            continue  # model referenced an id it was not given: ignore
        store.add_action_update(u.prior_action_id, mid, u.new_status.value, u.note,
                                evidence_grounded(u.evidence, utts), _ev(u.evidence))
    store.commit()
    return mid
