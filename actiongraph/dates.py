"""Small relative-date resolver used by the rule-based baseline and to sanity-check LLM deadlines."""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Optional, Tuple

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

DEADLINE_RE = re.compile(
    r"\b(by|before|on|until|end of|eod|eow|tomorrow|today|tonight|next|this)\b[^.,;!?]*?"
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|today|tonight|week|month|eod|eow|day)\b",
    re.I,
)


def resolve(phrase: str, meeting: date) -> Optional[date]:
    p = phrase.lower()
    if "tomorrow" in p:
        return meeting + timedelta(days=1)
    if "today" in p or "tonight" in p or "eod" in p or "end of day" in p:
        return meeting
    next_week = "next week" in p or re.search(r"\bnext (monday|tuesday|wednesday|thursday|friday)\b", p)
    for i, wd in enumerate(WEEKDAYS):
        if wd in p:
            delta = (i - meeting.weekday()) % 7
            if next_week:
                # the given weekday in the following calendar week
                start_next = meeting + timedelta(days=7 - meeting.weekday())
                return start_next + timedelta(days=i)
            return meeting + timedelta(days=delta)
    if "end of week" in p or "eow" in p or "this week" in p:
        return meeting + timedelta(days=(4 - meeting.weekday()) % 7)
    if "next week" in p:
        start_next = meeting + timedelta(days=7 - meeting.weekday())
        return start_next + timedelta(days=4)
    if "end of month" in p or "end of the month" in p:
        nxt = (meeting.replace(day=28) + timedelta(days=4))
        return nxt - timedelta(days=nxt.day)
    return None


def find_deadline(text: str, meeting: date) -> Tuple[Optional[str], Optional[date]]:
    m = DEADLINE_RE.search(text)
    if not m:
        return None, None
    return m.group(0), resolve(m.group(0), meeting)
