"""ActionGraph dashboard.  Run:  streamlit run dashboard/app.py"""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import date

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from actiongraph.extractor import ExtractionError, get_extractor  # noqa: E402
from actiongraph.pipeline import process_meeting  # noqa: E402
from actiongraph.store import Store  # noqa: E402

SERIES_1 = "#257de0"
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".mp4", ".webm", ".ogg", ".flac"}

st.set_page_config(page_title="ActionGraph", layout="wide")


@st.cache_resource
def get_store() -> Store:
    return Store(os.environ.get("ACTIONGRAPH_DB", "actiongraph.db"))


store = get_store()
today = date.today()


def evidence_md(evidence: list) -> str:
    return "\n".join(f"> **[L{e['line']}] {e['speaker']}:** “{e['quote']}”" for e in evidence)


def badge(a: dict) -> str:
    if a["status"] in ("done", "dropped"):
        return a["status"]
    if a["deadline"] and a["deadline"] < today.isoformat():
        return "OVERDUE"
    return a["status"]


# ------------------------------------------------------------------ sidebar: upload
with st.sidebar:
    st.header("Add a meeting")
    with st.form("upload", clear_on_submit=True):
        up = st.file_uploader("Transcript (.txt, .vtt, .srt, .json) or audio",
                              type=["txt", "vtt", "srt", "json", "mp3", "wav", "m4a", "mp4", "webm", "ogg", "flac"])
        pasted = st.text_area("…or paste a transcript", height=120,
                              placeholder="Alex: I'll send the deck by Friday.\nSam: …")
        title = st.text_input("Meeting title")
        series = st.text_input("Series (recurring meeting name)", value="default",
                               help="Open actions carry over between meetings in the same series.")
        mdate = st.date_input("Meeting date", value=today)
        go = st.form_submit_button("Extract")
    if go:
        try:
            if up is not None and os.path.splitext(up.name)[1].lower() in AUDIO_EXT:
                from actiongraph.stt import transcribe
                with tempfile.NamedTemporaryFile(suffix=os.path.splitext(up.name)[1]) as tmp:
                    tmp.write(up.getvalue()); tmp.flush()
                    with st.spinner("Transcribing audio…"):
                        transcript = transcribe(tmp.name)
            elif up is not None:
                transcript = up.getvalue().decode("utf-8", errors="replace")
            else:
                transcript = pasted
            if not (transcript and title):
                st.error("Add a transcript and a title.")
            else:
                ex = get_extractor()
                with st.spinner(f"Extracting with {ex.name}…"):
                    mid = process_meeting(store, transcript, title, mdate, series or "default", ex)
                st.success(f"Saved meeting #{mid}")
        except (ExtractionError, ValueError, RuntimeError) as e:
            st.error(str(e))
    st.caption(f"Extractor: `{get_extractor().name}`")
    if not store.meetings():
        st.divider()
        st.caption("Empty dashboard? Load the sample meetings to try it out.")
        if st.button("Load sample meetings"):
            import glob
            import re
            data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval", "data")
            ex = get_extractor()
            with st.spinner(f"Processing 8 sample meetings with {ex.name}…"):
                for f in sorted(glob.glob(os.path.join(data, "*.txt"))):
                    d = date.fromisoformat(os.path.basename(f)[:10])
                    name = re.sub(r"[_-]+", " ", os.path.basename(f)[11:-4])
                    try:
                        process_meeting(store, open(f, encoding="utf-8").read(), name, d, name, ex)
                    except (ExtractionError, ValueError, RuntimeError) as e:
                        st.error(f"{name}: {e}")
                        break
            st.rerun()

# ------------------------------------------------------------------ data
meetings = store.meetings()
actions = store.actions()
open_actions = [a for a in actions if a["status"] in ("open", "in_progress", "blocked")]
overdue = store.overdue(today)
queue = store.review_queue()

st.title("ActionGraph")
c = st.columns(5)
c[0].metric("Meetings", len(meetings))
c[1].metric("Open actions", len(open_actions))
c[2].metric("Overdue", len(overdue))
c[3].metric("Awaiting review", len(queue))
c[4].metric("Decisions", len(store.decisions()))

tabs = st.tabs(["Action items", "Review queue", "Meetings", "Decisions & blockers", "Owners"])

# ------------------------------------------------------------------ action items
with tabs[0]:
    f1, f2, f3 = st.columns(3)
    owners = sorted({a["owner"] or "unassigned" for a in actions})
    sel_owner = f1.multiselect("Owner", owners)
    sel_status = f2.multiselect("Status", ["OVERDUE", "open", "in_progress", "blocked", "done", "dropped"],
                                default=["OVERDUE", "open", "in_progress", "blocked"])
    sel_type = f3.multiselect("Commitment", ["explicit", "implicit"])
    rows = [a for a in actions
            if (not sel_owner or (a["owner"] or "unassigned") in sel_owner)
            and (not sel_status or badge(a) in sel_status)
            and (not sel_type or a["commitment_type"] in sel_type)]
    if not rows:
        st.info("No action items match.")
    for a in rows:
        label = (f"{'🔴 ' if badge(a) == 'OVERDUE' else ''}**{a['action']}** · {a['owner'] or 'unassigned'}"
                 f" · due {a['deadline'] or '—'} · {badge(a)}")
        with st.expander(label):
            st.caption(f"{a['commitment_type']} commitment · confidence {a['confidence']:.2f} · "
                       f"from *{a['meeting_title']}* ({a['meeting_date']}) · review: {a['review_status']}")
            st.markdown(evidence_md(a["evidence"]))
            new = st.selectbox("Status", ["open", "in_progress", "blocked", "done", "dropped"],
                               index=["open", "in_progress", "blocked", "done", "dropped"].index(a["status"]),
                               key=f"st{a['id']}")
            if new != a["status"]:
                store.set_action_status(a["id"], new)
                st.rerun()

# ------------------------------------------------------------------ review queue
with tabs[1]:
    st.caption("Items below the confidence threshold, or whose evidence could not be found in the transcript.")
    if not queue:
        st.success("Nothing to review.")
    for a in queue:
        with st.container(border=True):
            st.markdown(f"**{a['action']}**  \n{a['commitment_type']} · confidence **{a['confidence']:.2f}** · "
                        f"*{a['meeting_title']}* ({a['meeting_date']})")
            if not a["grounded"]:
                st.error("Evidence not found in transcript: possible hallucination.")
            for r in a["review_reasons"]:
                st.markdown(f"- {r}")
            st.markdown(evidence_md(a["evidence"]))
            e1, e2, e3 = st.columns(3)
            act = e1.text_input("Action", a["action"], key=f"ra{a['id']}")
            own = e2.text_input("Owner", a["owner"] or "", key=f"ro{a['id']}")
            dl = e3.text_input("Deadline (YYYY-MM-DD)", a["deadline"] or "", key=f"rd{a['id']}")
            b1, b2, _ = st.columns([1, 1, 4])
            if b1.button("Approve", key=f"ok{a['id']}", type="primary"):
                store.review_action(a["id"], True, {"action": act, "owner": own or None, "deadline": dl or None})
                st.rerun()
            if b2.button("Reject", key=f"no{a['id']}"):
                store.review_action(a["id"], False)
                st.rerun()

# ------------------------------------------------------------------ meetings
with tabs[2]:
    if not meetings:
        st.info("No meetings yet. Add one from the sidebar.")
    for m in meetings:
        with st.expander(f"{m['meeting_date']} · **{m['title']}** · {m['series']} · "
                         f"{m['n_actions']} actions, {m['n_decisions']} decisions"):
            full = store.meeting(m["id"])
            st.write(full["summary"])
            st.caption("Participants: " + ", ".join(full["participants"]) + f" · extractor `{full['extractor']}`")
            generic = [p for p in full["participants"] if p.lower().startswith(("speaker", "unknown"))]
            if generic:
                st.caption("Some speakers could not be named automatically. Rename them here:")
                rc = st.columns([2, 2, 1])
                old = rc[0].selectbox("Speaker", generic, key=f"old{m['id']}")
                new = rc[1].text_input("Real name", key=f"new{m['id']}")
                if rc[2].button("Rename", key=f"ren{m['id']}") and new.strip():
                    store.rename_speaker(m["id"], old, new.strip())
                    st.rerun()
            if full["action_updates"]:
                st.markdown("**Carried-over actions updated in this meeting**")
                for u in full["action_updates"]:
                    flag = "" if u["grounded"] else " ⚠️ ungrounded, not applied"
                    st.markdown(f"- *{u['action']}* → **{u['new_status']}**: {u['note']}{flag}")
            for label, key, field in (("Action items", "actions", "action"), ("Decisions", "decisions", "decision"),
                                      ("Blockers", "blockers", "blocker"), ("Follow-ups", "follow_ups", "topic")):
                if full[key]:
                    st.markdown(f"**{label}**")
                    for x in full[key]:
                        extra = f" · {x['owner'] or 'unassigned'}" if key == "actions" else ""
                        st.markdown(f"- {x[field]}{extra}")
            with st.popover("Transcript"):
                for u in full["transcript"]:
                    st.markdown(f"`L{u['line']}` **{u['speaker']}:** {u['text']}")

# ------------------------------------------------------------------ decisions & blockers
with tabs[3]:
    l, r = st.columns(2)
    with l:
        st.subheader("Decisions")
        for d in store.decisions():
            st.markdown(f"**{d['decision']}**  \n*{d['meeting_title']}*, {d['meeting_date']}")
            st.markdown(evidence_md(d["evidence"]))
    with r:
        st.subheader("Blockers")
        for b in store.blockers():
            st.markdown(f"**{b['blocker']}**" + (f" (affects {b['affects']})" if b["affects"] else "")
                        + f"  \n*{b['meeting_title']}*, {b['meeting_date']}")
        st.subheader("Follow-ups")
        for f in store.follow_ups():
            st.markdown(f"- {f['topic']} *({f['meeting_title']})*")

# ------------------------------------------------------------------ owners
with tabs[4]:
    if open_actions:
        df = pd.DataFrame([{"owner": a["owner"] or "unassigned",
                            "overdue": bool(a["deadline"] and a["deadline"] < today.isoformat())}
                           for a in open_actions])
        by_owner = df.groupby("owner").agg(open=("owner", "size"), overdue=("overdue", "sum")) \
                     .sort_values("open", ascending=False)
        st.subheader("Open actions by owner")
        st.bar_chart(by_owner["open"], color=SERIES_1, horizontal=True)
        st.dataframe(by_owner, width="stretch")
    else:
        st.info("No open actions.")
