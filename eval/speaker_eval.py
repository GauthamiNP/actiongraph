"""How well does automatic speaker naming recover real names?

Takes each labelled transcript, replaces speaker names with "Speaker 1..N" (as a
diarizer would output), runs the speaker identification, and reports the share of
utterances whose real name was recovered, and the share given a wrong name.

    python eval/speaker_eval.py                       # rules only (no LLM, instant)
    python eval/speaker_eval.py --extractor ollama    # rules + free LLM
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from actiongraph.extractor import EXTRACTOR_CHOICES, get_extractor  # noqa: E402
from actiongraph.speakers import identify_speakers  # noqa: E402
from actiongraph.transcript import parse_text, participants  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

ap = argparse.ArgumentParser()
ap.add_argument("--extractor", choices=EXTRACTOR_CHOICES, help="LLM to use after the rules")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
llm = get_extractor(args.extractor) if args.extractor else None

tot = right = wrong = 0
for path in sorted(glob.glob(os.path.join(DATA, "*.txt"))):
    if args.quick and '"quick": true' not in open(path[:-4] + ".gold.json").read():
        continue
    utts = parse_text(open(path, encoding="utf-8").read())
    truth = [u.speaker for u in utts]
    anon = {p: f"Speaker {i + 1}" for i, p in enumerate(participants(utts))}
    for u in utts:
        u.speaker = anon.get(u.speaker, u.speaker)
    identify_speakers(utts, llm)
    r = sum(u.speaker == t for u, t in zip(utts, truth))
    w = sum(not u.speaker.startswith("Speaker") and u.speaker != t for u, t in zip(utts, truth))
    tot += len(utts); right += r; wrong += w
    print(f"{os.path.basename(path):40} named correctly {r}/{len(utts)}  wrong {w}", flush=True)
print(f"\nMethod: rules{' + ' + llm.name if llm else ' only'}")
print(f"Overall: {right / tot:.1%} of utterances correctly named, {wrong / tot:.1%} wrongly named, "
      f"{(tot - right - wrong) / tot:.1%} left as 'Speaker N'")
