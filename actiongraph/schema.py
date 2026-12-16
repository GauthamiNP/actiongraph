"""Structured output schema for meeting extraction.

These Pydantic models are sent to the LLM as a JSON schema (structured outputs),
so the model's reply is guaranteed to validate. No free-form parsing anywhere.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CommitmentType(str, Enum):
    explicit = "explicit"  # "I'll finish the deck by Friday"
    implicit = "implicit"  # "I'll take a look", "let me check with legal"


class ActionStatus(str, Enum):
    open = "open"
    in_progress = "in_progress"
    blocked = "blocked"
    done = "done"
    dropped = "dropped"


class Evidence(Strict):
    quote: str = Field(
        description="Exact, verbatim span copied from the transcript utterance text "
        "(no speaker label, no paraphrase, no ellipses)."
    )
    line: int = Field(description="Line number [L#] of the utterance the quote comes from.")
    speaker: str = Field(description="Speaker of that line, as written in the transcript.")


class ActionItem(Strict):
    action: str = Field(description="Short imperative description of the task.")
    owner: Optional[str] = Field(
        description="Person responsible, using a name from the participant list. null if nobody took it."
    )
    deadline: Optional[str] = Field(
        description="Deadline as ISO date YYYY-MM-DD resolved against the meeting date. null if none stated."
    )
    deadline_text: Optional[str] = Field(
        description="The deadline phrase as spoken, e.g. 'by Friday', 'end of next week'. null if none."
    )
    commitment_type: CommitmentType
    confidence: float = Field(
        description="0.0-1.0: how sure you are this is a real commitment with the stated owner and deadline."
    )
    ambiguity_notes: Optional[str] = Field(
        description="Why a human should double-check this item (unclear owner, hedged language, "
        "conflicting deadlines...). null if unambiguous."
    )
    evidence: List[Evidence] = Field(
        description="One or more verbatim transcript quotes that support this action item."
    )


class Decision(Strict):
    decision: str
    made_by: Optional[str]
    evidence: List[Evidence]


class Blocker(Strict):
    blocker: str
    affects: Optional[str] = Field(description="Task or person blocked, if stated.")
    evidence: List[Evidence]


class FollowUp(Strict):
    topic: str = Field(description="Open question or topic to revisit in a future meeting.")
    evidence: List[Evidence]


class PriorActionUpdate(Strict):
    prior_action_id: int = Field(description="id of an open action from a previous meeting.")
    new_status: ActionStatus
    note: str
    evidence: List[Evidence]


class MeetingExtraction(Strict):
    summary: str = Field(description="2-3 sentence neutral summary of the meeting.")
    action_items: List[ActionItem]
    decisions: List[Decision]
    blockers: List[Blocker]
    follow_ups: List[FollowUp]
    prior_action_updates: List[PriorActionUpdate] = Field(
        description="Status changes this meeting reveals for actions carried over from earlier meetings."
    )
