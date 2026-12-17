"""Evaluate action-item extraction against hand-labelled transcripts.

    python eval/run_eval.py --extractor baseline
    python eval/run_eval.py --extractor claude --out eval/results/claude.json

Matching: each predicted item is matched one-to-one to a gold item (greedy, best score
first). A pair is a candidate when the predicted evidence lines overlap the gold
evidence lines; the score adds line overlap and word overlap of the action text.
With --strict-owner, owners must also agree.

Metrics
- precision / recall / F1, overall and separately for explicit and implicit items.
  Recall by type uses the gold label. Precision by type uses the predicted label, so a
  gold-implicit item predicted as explicit counts as a hit for explicit precision and
  as a type error (reported separately as type accuracy).
- hallucination rate: share of predicted items whose evidence quote is not in the
  transcript, or whose owner is not a meeting participant. These are fabrications,
  as opposed to false positives that cite real text.
- owner / deadline / type accuracy over matched pairs.
- review routing: share of false positives that the confidence gate sent to human
  review (higher is better) and share of true positives auto-accepted.

Each transcript is evaluated on its own (no carried-over context) so scores do not
depend on ordering.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from actiongraph.evidence import ground_quote  # noqa: E402
from actiongraph.extractor import EXTRACTOR_CHOICES, MeetingContext, get_extractor, score_action  # noqa: E402
from actiongraph.transcript import parse_text, participants  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
STOP = set("the a an to of and for on in with by it its is be this that".split())


def words(s: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP}


def jacc(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def prf(tp: int, fp: int, fn: int, tp_pred: int | None = None) -> dict:
    """tp_pred: true positives counted by predicted label (for per-type precision); defaults to tp."""
    tpp = tp if tp_pred is None else tp_pred
    p = tpp / (tpp + fp) if tpp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "tp": tp, "fp": fp, "fn": fn,
            "tp_pred": tpp}


def match(preds: list, gold: list, strict_owner: bool) -> list:
    cands = []
    for i, p in enumerate(preds):
        for j, g in enumerate(gold):
            pl, gl = set(p["lines"]), set(g["lines"])
            if not pl & gl:
                continue
            if strict_owner and (p["owner"] or "").lower() != (g["owner"] or "").lower():
                continue
            score = jacc(pl, gl) + 0.5 * jacc(words(p["action"]), words(g["action"]))
            cands.append((score, i, j))
    used_p, used_g, pairs = set(), set(), []
    for score, i, j in sorted(cands, reverse=True):
        if i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j); pairs.append((i, j))
    return pairs


def _paths(quick: bool) -> list:
    paths = sorted(glob.glob(os.path.join(DATA, "*.txt")))
    if quick:
        paths = [p for p in paths if json.load(open(p[:-4] + ".gold.json")).get("quick")]
    return paths


def extract_all(extractor, paths: list, cache_dir: str | None = None, workers: int = 1,
                progress: bool = True) -> dict:
    """{path: MeetingExtraction}. Cached per meeting, so an interrupted run resumes."""
    from concurrent.futures import ThreadPoolExecutor

    from actiongraph.schema import MeetingExtraction

    if cache_dir:
        cache_dir = os.path.join(cache_dir, re.sub(r"[^A-Za-z0-9._-]+", "_", extractor.name))
        os.makedirs(cache_dir, exist_ok=True)

    def one(path):
        cp = os.path.join(cache_dir, os.path.basename(path)[:-4] + ".json") if cache_dir else None
        if cp and os.path.exists(cp):
            return path, MeetingExtraction.model_validate_json(open(cp).read()), True
        gold_doc = json.load(open(path[:-4] + ".gold.json"))
        utts = parse_text(open(path, encoding="utf-8").read())
        ctx = MeetingContext(gold_doc["title"], date.fromisoformat(gold_doc["meeting_date"]))
        t0 = time.time()
        res = extractor.extract(utts, ctx)
        if cp:
            open(cp, "w").write(res.model_dump_json())
        if progress and time.time() - t0 >= 1:
            print(f"  {os.path.basename(path)}: {len(res.action_items)} items in {time.time() - t0:.0f}s",
                  file=sys.stderr, flush=True)
        return path, res, False

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return {p: r for p, r, _ in pool.map(one, paths)}


def evaluate(extractor, strict_owner: bool = False, verbose: bool = False, quick: bool = False,
             cache_dir: str | None = None, workers: int = 1) -> dict:
    tot = {k: {"tp": 0, "fp": 0, "fn": 0, "tp_pred": 0} for k in ("all", "explicit", "implicit")}
    halluc = n_pred = 0
    owner_ok = deadline_ok = type_ok = n_match = 0
    fp_reviewed = fp_total = tp_auto = tp_total = 0
    per_meeting, errors = [], []

    paths = _paths(quick)
    results = extract_all(extractor, paths, cache_dir, workers)
    for path in paths:
        gold_doc = json.load(open(path[:-4] + ".gold.json"))
        utts = parse_text(open(path, encoding="utf-8").read())
        people = {p.lower() for p in participants(utts)}
        result = results[path]

        preds = []
        for item in result.action_items:
            scored = score_action(item, utts)  # also normalises the owner name
            grounding = [ground_quote(e.quote, e.line, utts) for e in item.evidence]
            lines = [r.line for r in grounding if r.line]
            why = []
            if not scored.grounded:
                bad = [e.quote for e, r in zip(item.evidence, grounding) if not r.grounded]
                why.append("quote not in transcript: " + " | ".join(bad) if bad else "no evidence")
            if item.owner is not None and item.owner.lower() not in people:
                why.append(f"owner not a participant: {item.owner}")
            fabricated = bool(why)
            if fabricated:
                errors.append({"meeting": os.path.basename(path), "kind": "hallucination",
                               "action": item.action, "owner": item.owner, "why": why})
            preds.append({"action": item.action, "owner": item.owner, "deadline": item.deadline,
                          "type": item.commitment_type.value, "lines": lines, "fabricated": fabricated,
                          "needs_review": scored.needs_review, "confidence": scored.final_confidence})
        gold = gold_doc["actions"]
        pairs = match(preds, gold, strict_owner)
        mp, mg = {i for i, _ in pairs}, {j for _, j in pairs}

        n_pred += len(preds)
        halluc += sum(p["fabricated"] for p in preds)
        m_tp = m_fp = m_fn = 0
        for i, j in pairs:
            p, g = preds[i], gold[j]
            if g.get("optional"):
                continue  # neither rewarded nor penalised
            n_match += 1
            owner_ok += (p["owner"] or "").lower() == (g["owner"] or "").lower()
            deadline_ok += p["deadline"] == g["deadline"]
            type_ok += p["type"] == g["type"]
            tot["all"]["tp"] += 1; tot["all"]["tp_pred"] += 1; m_tp += 1
            tot[g["type"]]["tp"] += 1          # recall side, by gold type
            tot[p["type"]]["tp_pred"] += 1     # precision side, by predicted type
            tp_total += 1; tp_auto += not p["needs_review"]
        for i, p in enumerate(preds):
            if i not in mp:
                tot["all"]["fp"] += 1; m_fp += 1
                tot[p["type"]]["fp"] += 1
                fp_total += 1; fp_reviewed += p["needs_review"]
                errors.append({"meeting": os.path.basename(path), "kind": "false_positive", **p})
        for j, g in enumerate(gold):
            if j not in mg and not g.get("optional"):
                tot["all"]["fn"] += 1; m_fn += 1
                tot[g["type"]]["fn"] += 1
                errors.append({"meeting": os.path.basename(path), "kind": "missed", **g})
        per_meeting.append({"meeting": os.path.basename(path), **prf(m_tp, m_fp, m_fn)})

    report = {"extractor": extractor.name, "strict_owner": strict_owner,
              "subset": "quick" if quick else "full", "n_meetings": len(paths),
              "overall": prf(**tot["all"]),
              "explicit": prf(**tot["explicit"]),
              "implicit": prf(**tot["implicit"]),
              "hallucination_rate": round(halluc / n_pred, 3) if n_pred else 0.0,
              "n_predicted": n_pred,
              "matched_accuracy": {
                  "owner": round(owner_ok / n_match, 3) if n_match else None,
                  "deadline": round(deadline_ok / n_match, 3) if n_match else None,
                  "type": round(type_ok / n_match, 3) if n_match else None},
              "review_routing": {
                  "false_positives_sent_to_review": round(fp_reviewed / fp_total, 3) if fp_total else None,
                  "true_positives_auto_accepted": round(tp_auto / tp_total, 3) if tp_total else None},
              "per_meeting": per_meeting, "errors": errors}
    return report


def fmt(r: dict) -> str:
    rows = [f"Extractor: {r['extractor']}  ({r['n_meetings']} meetings, {r['subset']} set; strict owner: {r['strict_owner']})", "",
            f"{'slice':<10}{'P':>8}{'R':>8}{'F1':>8}{'TP(p)':>7}{'FP':>5}{'TP(r)':>7}{'FN':>5}"]
    for k in ("overall", "explicit", "implicit"):
        m = r[k]
        rows.append(f"{k:<10}{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}"
                    f"{m['tp_pred']:>7}{m['fp']:>5}{m['tp']:>7}{m['fn']:>5}")
    rows.append("TP(p) counts hits by predicted type (precision), TP(r) by gold type (recall).")
    a, rr = r["matched_accuracy"], r["review_routing"]
    rows += ["", f"Hallucination rate: {r['hallucination_rate']:.3f}  ({r['n_predicted']} predicted items)",
             f"Matched accuracy: owner={a['owner']}  deadline={a['deadline']}  type={a['type']}",
             f"Review routing: FPs sent to review={rr['false_positives_sent_to_review']}  "
             f"TPs auto-accepted={rr['true_positives_auto_accepted']}"]
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", choices=EXTRACTOR_CHOICES, default=None)
    ap.add_argument("--strict-owner", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--quick", action="store_true", help="5-meeting subset for a fast check")
    ap.add_argument("--workers", type=int, default=1, help="parallel requests (hosted APIs)")
    ap.add_argument("--no-cache", action="store_true", help="ignore cached extractions in eval/cache/")
    args = ap.parse_args()
    cache = None if args.no_cache else os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
    r = evaluate(get_extractor(args.extractor), args.strict_owner, quick=args.quick,
                 cache_dir=cache, workers=args.workers)
    print(fmt(r))
    if args.verbose:
        for e in r["errors"]:
            print(f"  [{e['kind']}] {e['meeting']}: {e.get('owner')} | {e['action']}"
                  + (f"  <- {'; '.join(e['why'])}" if e.get("why") else ""))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(r, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
