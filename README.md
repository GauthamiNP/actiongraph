# ActionGraph

End-to-end meeting intelligence: turn messy meeting transcripts (or audio) into a reliable record of **decisions, action items, owners, deadlines, blockers and follow-ups**, where every action item is backed by verbatim transcript evidence, scored for confidence, and routed to human review when it is ambiguous. Unresolved actions carry over into the next meeting of the same series, and a dashboard shows meetings, decisions, owners and overdue tasks.

```
 transcript / audio ──► parse & number lines ──► Claude (JSON-schema structured output)
        │  (faster-whisper)                         │  + open actions carried over from the series
        ▼                                           ▼
  [L1] Maya: ...                          MeetingExtraction (Pydantic)
  [L2] Priya: ...                                    │
                                                     ▼
                         evidence grounding (quote must exist in transcript)
                         confidence scoring  ──►  auto-accept  |  human review queue
                                                     │
                                                     ▼
                                   SQLite ──► FastAPI  +  Streamlit dashboard
```

## Spec coverage

| Requirement | Where |
|---|---|
| Upload transcripts or generate from audio (speech-to-text) | `actiongraph/transcript.py` (plain `Speaker: text`, WebVTT, SRT, JSON segments), `actiongraph/stt.py` (faster-whisper) |
| Schema `action \| owner \| deadline \| confidence \| evidence` | `actiongraph/schema.py` (`ActionItem`, plus decisions, blockers, follow-ups, prior-action updates) |
| Explicit vs implicit commitments | `commitment_type` field; definitions and examples in `actiongraph/prompts.py` |
| Structured LLM outputs, no free-form parsing | `ClaudeExtractor` sends the Pydantic schema as `output_config.format` (JSON schema), so the reply always validates |
| Exact transcript evidence on every item | `evidence` is a required list of `{quote, line, speaker}`; `actiongraph/evidence.py` checks each quote really is in the transcript |
| Confidence scoring + human review | `score_action()` in `actiongraph/extractor.py` combines the model's confidence with grounding, owner and deadline checks; below threshold goes to the review queue |
| Store history, carry over unresolved actions | `actiongraph/store.py` (SQLite); open actions in the same series are passed to the next extraction, and `prior_action_updates` mark them done / blocked / dropped |
| Dashboard | `dashboard/app.py` (Streamlit): action items with overdue flags, review queue, meetings, decisions and blockers, owners |
| Evaluation: P / R / F1 for explicit and implicit, hallucination rate | `eval/run_eval.py` with hand-labelled transcripts in `eval/data/` |

## Quick start

```bash
pip install -e ".[dev]"            # add ".[audio]" for speech-to-text
ant auth login                     # or: export ANTHROPIC_API_KEY=sk-ant-...

# process the sample meetings (the second one picks up the first one's open actions)
python -m actiongraph.cli ingest samples/*.txt --series platform-weekly

streamlit run dashboard/app.py     # dashboard on http://localhost:8501
uvicorn actiongraph.api:app        # REST API on http://localhost:8000/docs
```

With no Claude credentials found, ActionGraph falls back to a rule-based baseline extractor so everything still runs. Force a choice with `--extractor claude|baseline` or `ACTIONGRAPH_EXTRACTOR`.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ACTIONGRAPH_MODEL` | `claude-opus-5-5` | Claude model for extraction |
| `ACTIONGRAPH_EFFORT` | `high` | `low` / `medium` / `high` / `xhigh` / `max` |
| `ACTIONGRAPH_REVIEW_THRESHOLD` | `0.7` | Final confidence below this goes to review |
| `ACTIONGRAPH_FALLBACKS` | `1` | Server-side refusal fallback (re-runs on a fallback model if a safety classifier declines) |
| `ACTIONGRAPH_DB` | `actiongraph.db` | SQLite path |
| `ACTIONGRAPH_WHISPER_MODEL` | `small` | faster-whisper model size |

## How reliability is enforced

1. **Numbered transcript.** Every utterance gets a line id (`[L12] Priya: ...`). The model must cite line ids and copy quotes verbatim.
2. **Schema-constrained output.** The response is constrained to the `MeetingExtraction` JSON schema, so there is no regex or "find the JSON in the reply" step.
3. **Grounding check.** Each quote is normalised (case, punctuation, curly quotes) and must be a substring of the cited line; a wrong line number is corrected rather than rejected, but a quote that appears nowhere marks the item as a hallucination, caps its confidence at 0.2 and forces review.
4. **Confidence is not just the model's opinion.** Final confidence = model confidence, then reduced for: no owner, owner who is not a speaker, an unresolved deadline phrase, an implicit commitment, or ambiguity notes from the model. Every reason is stored and shown in the review queue.
5. **Carry-over is guarded.** A status change for an earlier action is applied only if the model references an id it was actually given and its evidence is grounded.

## Evaluation

```bash
python eval/run_eval.py --extractor claude -v --out eval/results/claude.json
python eval/run_eval.py --extractor baseline -v
```

The labelled set (`eval/data/*.gold.json`) is 8 transcripts with 37 gold action items (25 explicit, 12 implicit, plus one optional), written to include the hard cases: requests accepted by someone else ("can you…?" / "consider it done"), commitments with no "I'll" ("That's on me", "Leave it with me", "On it"), reassignments mid-meeting, things already done, hedged non-commitments ("maybe after"), and first-person statements that are not tasks ("I'll be out next week", "I'll say this up front").

**Matching.** Predicted and gold items are paired one-to-one when their evidence lines overlap, ranked by line overlap plus action-text word overlap. `--strict-owner` also requires the owner to match.

**Metrics.**
- Precision, recall and F1 overall and separately for explicit and implicit items (recall by gold type, precision by predicted type).
- **Hallucination rate**: share of predicted items whose evidence isn't in the transcript or whose owner isn't a participant.
- Owner, deadline and type accuracy on matched pairs.
- Review routing: share of false positives the confidence gate sent to review, and share of true positives auto-accepted.

**Results so far.** Rule-based baseline (`eval/results/baseline.json`):

| slice | P | R | F1 |
|---|---|---|---|
| overall | 0.767 | 0.892 | 0.825 |
| explicit | 0.743 | 0.840 | 0.788 |
| implicit | 0.875 | 1.000 | 0.933 |

Hallucination rate 0.000 (the baseline only quotes sentences verbatim), deadline accuracy 0.61, type accuracy 0.79, and only 10% of its false positives reach review. Claude results: run the command above. Since the set is small, treat differences of a few points as noise and grow the set (e.g. with AMI or ICSI meeting corpus excerpts) before tuning prompts against it.

## Project layout

```
actiongraph/
  schema.py      Pydantic schema sent as the structured-output format
  prompts.py     system prompt (versioned) and user prompt builder
  extractor.py   ClaudeExtractor, BaselineExtractor, confidence scoring
  evidence.py    quote grounding
  transcript.py  parsers for text / VTT / SRT / JSON segments
  stt.py         faster-whisper transcription
  dates.py       relative deadline resolution (baseline + checks)
  store.py       SQLite storage, carry-over and overdue queries
  pipeline.py    one meeting end to end
  api.py         FastAPI
  cli.py         ingest / extract / overdue
dashboard/app.py Streamlit dashboard
eval/            labelled data and evaluation runner
tests/           unit tests (no API key needed; Claude client is faked)
```

## Known limits

- Whisper does not label speakers, so audio-only meetings produce `Unknown` speakers and owner resolution relies on names said aloud; those items mostly land in review. Upload a diarized JSON (`[{"speaker", "text", "start"}]`) for best results.
- Very long meetings are sent in one request (1M-token context); output is capped at 32k tokens and an `ExtractionError` is raised if that is hit.
