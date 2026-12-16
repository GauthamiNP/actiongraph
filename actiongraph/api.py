"""REST API.  Run:  uvicorn actiongraph.api:app --reload"""

from __future__ import annotations

import os
import tempfile
from datetime import date
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from .extractor import ExtractionError
from .pipeline import process_meeting
from .store import Store

app = FastAPI(title="ActionGraph", version="0.1.0")
store = Store()

AUDIO_EXT = {".mp3", ".wav", ".m4a", ".mp4", ".webm", ".ogg", ".flac"}


@app.post("/meetings")
async def upload_meeting(file: UploadFile = File(...), title: str = Form(...),
                         meeting_date: date = Form(...), series: str = Form("default")):
    ext = os.path.splitext(file.filename or "")[1].lower()
    data = await file.read()
    try:
        if ext in AUDIO_EXT:
            from .stt import transcribe
            with tempfile.NamedTemporaryFile(suffix=ext) as tmp:
                tmp.write(data); tmp.flush()
                transcript = transcribe(tmp.name)
        else:
            transcript = data.decode("utf-8", errors="replace")
        mid = process_meeting(store, transcript, title, meeting_date, series)
    except (ExtractionError, ValueError, RuntimeError) as e:
        raise HTTPException(status_code=422, detail=str(e))
    return store.meeting(mid)


@app.get("/meetings")
def list_meetings():
    return store.meetings()


@app.get("/meetings/{meeting_id}")
def get_meeting(meeting_id: int):
    m = store.meeting(meeting_id)
    if not m:
        raise HTTPException(404)
    return m


@app.get("/actions")
def list_actions(owner: Optional[str] = None, open_only: bool = False):
    return store.actions(owner=owner, open_only=open_only)


@app.get("/actions/overdue")
def overdue():
    return store.overdue()


@app.get("/review")
def review_queue():
    return store.review_queue()


class Review(BaseModel):
    approve: bool
    action: Optional[str] = None
    owner: Optional[str] = None
    deadline: Optional[str] = None


@app.post("/actions/{action_id}/review")
def review(action_id: int, body: Review):
    store.review_action(action_id, body.approve, body.model_dump(exclude={"approve"}, exclude_none=True))
    return {"ok": True}


class StatusUpdate(BaseModel):
    status: str


@app.post("/actions/{action_id}/status")
def set_status(action_id: int, body: StatusUpdate):
    if body.status not in ("open", "in_progress", "blocked", "done", "dropped"):
        raise HTTPException(422, "bad status")
    store.set_action_status(action_id, body.status)
    return {"ok": True}


@app.get("/decisions")
def decisions():
    return store.decisions()
