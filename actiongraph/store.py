"""SQLite storage for meetings, actions, decisions, blockers, follow-ups and action history."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import date, datetime, timezone
from typing import Iterable, List, Optional

DEFAULT_DB = os.environ.get("ACTIONGRAPH_DB", "actiongraph.db")

OPEN_STATUSES = ("open", "in_progress", "blocked")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meetings (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    series TEXT NOT NULL DEFAULT 'default',
    meeting_date TEXT NOT NULL,
    summary TEXT,
    participants TEXT,          -- json list
    transcript TEXT NOT NULL,   -- json list of utterances
    extractor TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS actions (
    id INTEGER PRIMARY KEY,
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    action TEXT NOT NULL,
    owner TEXT,
    deadline TEXT,
    deadline_text TEXT,
    commitment_type TEXT NOT NULL,
    llm_confidence REAL,
    confidence REAL,
    grounded INTEGER NOT NULL,
    needs_review INTEGER NOT NULL,
    review_status TEXT NOT NULL,      -- auto_accepted | pending | approved | rejected
    review_reasons TEXT,              -- json list
    status TEXT NOT NULL DEFAULT 'open',
    evidence TEXT NOT NULL,           -- json list of {quote,line,speaker}
    last_seen_meeting_id INTEGER,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS action_updates (
    id INTEGER PRIMARY KEY,
    action_id INTEGER NOT NULL REFERENCES actions(id) ON DELETE CASCADE,
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    new_status TEXT NOT NULL,
    note TEXT,
    grounded INTEGER NOT NULL,
    evidence TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY,
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    decision TEXT NOT NULL, made_by TEXT, grounded INTEGER NOT NULL, evidence TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS blockers (
    id INTEGER PRIMARY KEY,
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    blocker TEXT NOT NULL, affects TEXT, grounded INTEGER NOT NULL, evidence TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS follow_ups (
    id INTEGER PRIMARY KEY,
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    topic TEXT NOT NULL, grounded INTEGER NOT NULL, evidence TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str = DEFAULT_DB):
        self.path = path
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    # ---------------------------------------------------------------- writes
    def add_meeting(self, title: str, series: str, meeting_date: date, summary: str,
                    participants: List[str], transcript: List[dict], extractor: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO meetings(title, series, meeting_date, summary, participants, transcript, extractor, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (title, series, meeting_date.isoformat(), summary, json.dumps(participants),
             json.dumps(transcript), extractor, _now()))
        return cur.lastrowid

    def add_action(self, meeting_id: int, **f) -> int:
        cur = self.conn.execute(
            "INSERT INTO actions(meeting_id, action, owner, deadline, deadline_text, commitment_type, llm_confidence,"
            " confidence, grounded, needs_review, review_status, review_reasons, status, evidence,"
            " last_seen_meeting_id, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (meeting_id, f["action"], f.get("owner"), f.get("deadline"), f.get("deadline_text"),
             f["commitment_type"], f.get("llm_confidence"), f.get("confidence"), int(f["grounded"]),
             int(f["needs_review"]), f["review_status"], json.dumps(f.get("review_reasons", [])),
             f.get("status", "open"), json.dumps(f["evidence"]), meeting_id, _now()))
        return cur.lastrowid

    def add_simple(self, table: str, meeting_id: int, values: dict) -> None:
        assert table in ("decisions", "blockers", "follow_ups")
        cols = ["meeting_id", *values.keys()]
        vals = [meeting_id, *(json.dumps(v) if isinstance(v, (list, dict)) else v for v in values.values())]
        self.conn.execute(f"INSERT INTO {table}({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals)

    def add_action_update(self, action_id: int, meeting_id: int, new_status: str, note: str,
                          grounded: bool, evidence: list) -> None:
        self.conn.execute(
            "INSERT INTO action_updates(action_id, meeting_id, new_status, note, grounded, evidence, created_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (action_id, meeting_id, new_status, note, int(grounded), json.dumps(evidence), _now()))
        if grounded:
            self.conn.execute("UPDATE actions SET status=?, last_seen_meeting_id=?, updated_at=? WHERE id=?",
                              (new_status, meeting_id, _now(), action_id))

    def set_action_status(self, action_id: int, status: str) -> None:
        self.conn.execute("UPDATE actions SET status=?, updated_at=? WHERE id=?", (status, _now(), action_id))
        self.conn.commit()

    def review_action(self, action_id: int, approve: bool, edits: Optional[dict] = None) -> None:
        edits = {k: v for k, v in (edits or {}).items() if k in ("action", "owner", "deadline")}
        sets = ", ".join(f"{k}=?" for k in edits)
        params = list(edits.values())
        sql = "UPDATE actions SET review_status=?, needs_review=0, updated_at=?" + (", " + sets if sets else "")
        self.conn.execute(sql + " WHERE id=?", ["approved" if approve else "rejected", _now(), *params, action_id])
        self.conn.commit()

    def rename_speaker(self, meeting_id: int, old: str, new: str) -> None:
        """Replace a speaker label (e.g. 'Speaker 2') with a real name across one meeting."""
        m = self._rows("SELECT transcript, participants FROM meetings WHERE id=?", (meeting_id,))[0]
        tr = [{**u, "speaker": new if u["speaker"] == old else u["speaker"]} for u in m["transcript"]]
        parts = list(dict.fromkeys(new if p == old else p for p in m["participants"]))
        self.conn.execute("UPDATE meetings SET transcript=?, participants=? WHERE id=?",
                          (json.dumps(tr), json.dumps(parts), meeting_id))
        for t in ("actions", "decisions", "blockers", "follow_ups"):
            for r in self._rows(f"SELECT id, evidence FROM {t} WHERE meeting_id=?", (meeting_id,)):
                ev = [{**e, "speaker": new if e["speaker"] == old else e["speaker"]} for e in r["evidence"]]
                self.conn.execute(f"UPDATE {t} SET evidence=? WHERE id=?", (json.dumps(ev), r["id"]))
        self.conn.execute("UPDATE actions SET owner=? WHERE meeting_id=? AND owner=?", (new, meeting_id, old))
        self.conn.execute("UPDATE decisions SET made_by=? WHERE meeting_id=? AND made_by=?", (new, meeting_id, old))
        self.conn.commit()

    def commit(self) -> None:
        self.conn.commit()

    # ---------------------------------------------------------------- reads
    def _rows(self, sql: str, params: Iterable = ()) -> List[dict]:
        out = []
        for r in self.conn.execute(sql, tuple(params)):
            d = dict(r)
            for k in ("evidence", "review_reasons", "participants", "transcript"):
                if k in d and isinstance(d[k], str):
                    d[k] = json.loads(d[k])
            out.append(d)
        return out

    def meetings(self) -> List[dict]:
        return self._rows(
            "SELECT m.id, m.title, m.series, m.meeting_date, m.summary, m.participants, m.extractor,"
            " (SELECT COUNT(*) FROM actions a WHERE a.meeting_id=m.id AND a.review_status!='rejected') AS n_actions,"
            " (SELECT COUNT(*) FROM decisions d WHERE d.meeting_id=m.id) AS n_decisions"
            " FROM meetings m ORDER BY m.meeting_date DESC, m.id DESC")

    def meeting(self, meeting_id: int) -> Optional[dict]:
        rows = self._rows("SELECT * FROM meetings WHERE id=?", (meeting_id,))
        if not rows:
            return None
        m = rows[0]
        m["actions"] = self.actions(meeting_id=meeting_id, include_rejected=True)
        for t in ("decisions", "blockers", "follow_ups"):
            m[t] = self._rows(f"SELECT * FROM {t} WHERE meeting_id=?", (meeting_id,))
        m["action_updates"] = self._rows(
            "SELECT u.*, a.action FROM action_updates u JOIN actions a ON a.id=u.action_id WHERE u.meeting_id=?",
            (meeting_id,))
        return m

    def actions(self, meeting_id: Optional[int] = None, owner: Optional[str] = None,
                open_only: bool = False, include_rejected: bool = False) -> List[dict]:
        sql = ("SELECT a.*, m.title AS meeting_title, m.meeting_date, m.series FROM actions a"
               " JOIN meetings m ON m.id=a.meeting_id WHERE 1=1")
        p: list = []
        if meeting_id is not None:
            sql += " AND a.meeting_id=?"; p.append(meeting_id)
        if owner:
            sql += " AND a.owner=?"; p.append(owner)
        if open_only:
            sql += f" AND a.status IN ({','.join('?' * len(OPEN_STATUSES))})"; p.extend(OPEN_STATUSES)
        if not include_rejected:
            sql += " AND a.review_status!='rejected'"
        return self._rows(sql + " ORDER BY a.deadline IS NULL, a.deadline, a.id", p)

    def open_actions_for_series(self, series: str, before: date) -> List[dict]:
        return self._rows(
            "SELECT a.id, a.action, a.owner, a.deadline FROM actions a JOIN meetings m ON m.id=a.meeting_id"
            f" WHERE m.series=? AND m.meeting_date<=? AND a.status IN ({','.join('?' * len(OPEN_STATUSES))})"
            " AND a.review_status!='rejected' ORDER BY a.id",
            (series, before.isoformat(), *OPEN_STATUSES))

    def overdue(self, today: Optional[date] = None) -> List[dict]:
        today = today or date.today()
        return [a for a in self.actions(open_only=True) if a["deadline"] and a["deadline"] < today.isoformat()]

    def review_queue(self) -> List[dict]:
        return self._rows(
            "SELECT a.*, m.title AS meeting_title, m.meeting_date FROM actions a JOIN meetings m ON m.id=a.meeting_id"
            " WHERE a.review_status='pending' ORDER BY a.confidence")

    def decisions(self) -> List[dict]:
        return self._rows("SELECT d.*, m.title AS meeting_title, m.meeting_date FROM decisions d"
                          " JOIN meetings m ON m.id=d.meeting_id ORDER BY m.meeting_date DESC")

    def blockers(self) -> List[dict]:
        return self._rows("SELECT b.*, m.title AS meeting_title, m.meeting_date FROM blockers b"
                          " JOIN meetings m ON m.id=b.meeting_id ORDER BY m.meeting_date DESC")

    def follow_ups(self) -> List[dict]:
        return self._rows("SELECT f.*, m.title AS meeting_title, m.meeting_date FROM follow_ups f"
                          " JOIN meetings m ON m.id=f.meeting_id ORDER BY m.meeting_date DESC")
