"""Command line:  python -m actiongraph.cli ingest samples/*.txt --series platform-weekly"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import date

from .extractor import EXTRACTOR_CHOICES, get_extractor
from .pipeline import process_meeting
from .store import Store
from .transcript import parse_text

AUDIO_EXT = {".mp3", ".wav", ".m4a", ".mp4", ".webm", ".ogg", ".flac"}


def _date_from_name(path: str) -> date:
    m = re.search(r"(\d{4}-\d{2}-\d{2})", os.path.basename(path))
    return date.fromisoformat(m.group(1)) if m else date.today()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="actiongraph")
    ap.add_argument("--db", default=os.environ.get("ACTIONGRAPH_DB", "actiongraph.db"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="process transcript/audio files in date order")
    ing.add_argument("files", nargs="+")
    ing.add_argument("--series", default="default")
    ing.add_argument("--extractor", choices=EXTRACTOR_CHOICES)

    ex = sub.add_parser("extract", help="print structured extraction for one file without storing")
    ex.add_argument("file")
    ex.add_argument("--extractor", choices=EXTRACTOR_CHOICES)

    sub.add_parser("overdue")
    args = ap.parse_args(argv)
    store = Store(args.db)

    if args.cmd == "ingest":
        extractor = get_extractor(args.extractor)
        for f in sorted(args.files, key=_date_from_name):
            title = re.sub(r"[_-]+", " ", re.sub(r"\d{4}-\d{2}-\d{2}", "", os.path.splitext(os.path.basename(f))[0])).strip()
            if os.path.splitext(f)[1].lower() in AUDIO_EXT:
                from .stt import transcribe
                transcript = transcribe(f)
            else:
                transcript = open(f, encoding="utf-8").read()
            mid = process_meeting(store, transcript, title or f, _date_from_name(f), args.series, extractor)
            m = store.meeting(mid)
            pending = sum(a["review_status"] == "pending" for a in m["actions"])
            print(f"[{mid}] {m['meeting_date']} {m['title']}: {len(m['actions'])} actions "
                  f"({pending} to review), {len(m['decisions'])} decisions, "
                  f"{len(m['action_updates'])} carried-over updates")
    elif args.cmd == "extract":
        from .extractor import MeetingContext
        utts = parse_text(open(args.file, encoding="utf-8").read())
        res = get_extractor(args.extractor).extract(utts, MeetingContext(args.file, _date_from_name(args.file)))
        print(json.dumps(res.model_dump(mode="json"), indent=2))
    elif args.cmd == "overdue":
        for a in store.overdue():
            print(f"#{a['id']} due {a['deadline']} [{a['owner'] or 'unassigned'}] {a['action']}")


def run(argv=None):
    import sys

    from .extractor import ExtractionError
    try:
        main(argv)
    except (ExtractionError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    run()
