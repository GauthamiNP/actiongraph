# ActionGraph

I built ActionGraph to turn messy meeting transcripts (or audio) into a reliable record of **decisions, action items, owners, deadlines, blockers and follow-ups**. Every action item it extracts is backed by verbatim transcript evidence and gets a confidence score, and anything ambiguous goes to a human review queue instead of straight into the tracker. Unresolved actions carry over into the next meeting of the same series, and a dashboard shows meetings, decisions, owners and overdue tasks.

My goal with this project was to practise LLM application engineering end to end: structured outputs, prompt engineering, and, most of all, measuring whether the system is actually right.

## How it works

```
 transcript / audio ──► parse & number lines ──► LLM: Ollama or Claude (JSON-schema output)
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

## Screenshots

These show the dashboard after I loaded my 8 labelled meetings. I used the rule-based baseline extractor for these, so the action text is the raw sentence and there are no summaries or decisions. An LLM extractor fills those in.

**Action items**, with overdue ones flagged and filters for owner, status and commitment type:

![Action items](docs/screenshots/actions.png)

**Review queue.** Low-confidence or ungrounded items wait here with the reasons and the transcript evidence. I can edit the action, owner and deadline before approving.

![Review queue](docs/screenshots/review.png)

**Meetings**, each with its participants, extracted items and the full transcript:

![Meetings](docs/screenshots/meetings.png)

**Open actions by owner:**

![Owners](docs/screenshots/owners.png)

## What I set out to build, and where it lives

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
```

Then pick an LLM backend (see [Choosing an extractor](#choosing-an-extractor)). I use the free, local option:

```bash
brew install ollama                # or download from https://ollama.com/download
ollama serve                       # skip if the Ollama app is already running
ollama pull qwen3:8b               # ~5 GB, one time
```

Then:

```bash
# process the sample meetings (the second one picks up the first one's open actions)
python -m actiongraph.cli ingest samples/*.txt --series platform-weekly

streamlit run dashboard/app.py     # dashboard on http://localhost:8501
uvicorn actiongraph.api:app        # REST API on http://localhost:8000/docs
```

## Choosing an extractor

I wrote three interchangeable extractors so the project runs at no cost and so I can compare them in the eval.

| Extractor | Cost | Setup | Notes |
|---|---|---|---|
| `ollama` | Free | Ollama + a pulled model | Runs on your machine, nothing leaves it. Output is constrained to the same JSON schema via Ollama's `format` field. |
| `claude` | Pay per use (Anthropic API) | `ant auth login` or `ANTHROPIC_API_KEY` | Strongest extraction quality. |
| `baseline` | Free | none | Regex rules; a floor for the eval and a fallback. |

By default, ActionGraph uses Claude if Anthropic credentials exist, otherwise Ollama if it is running on `localhost:11434`, otherwise the baseline. Force a choice with `--extractor claude|ollama|baseline` or `ACTIONGRAPH_EXTRACTOR`.

**Local model tips.** I made `qwen3:8b` the default because it is good at following JSON schemas and fits on a 16 GB Mac. On 8 GB of memory try `qwen3:4b`; with 32 GB or more, `qwen3:14b` or `gemma3:12b` extract noticeably better. Set the model with `ACTIONGRAPH_OLLAMA_MODEL`. Small models are weaker at picking the right owner for "can you…? / sure" exchanges and at resolving relative dates; the evidence-grounding and review-queue checks catch many of those mistakes, so expect more items in review than with Claude.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ACTIONGRAPH_MODEL` | `claude-opus-5-5` | Claude model for extraction |
| `ACTIONGRAPH_EFFORT` | `high` | `low` / `medium` / `high` / `xhigh` / `max` |
| `ACTIONGRAPH_REVIEW_THRESHOLD` | `0.7` | Final confidence below this goes to review |
| `ACTIONGRAPH_FALLBACKS` | `1` | Server-side refusal fallback (re-runs on a fallback model if a safety classifier declines) |
| `ACTIONGRAPH_OLLAMA_MODEL` | `qwen3:8b` | Ollama model name |
| `ACTIONGRAPH_OLLAMA_NUM_CTX` | `16384` | Context window for Ollama; raise it for meetings over ~45 minutes |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server |
| `ACTIONGRAPH_DB` | `actiongraph.db` | SQLite path |
| `ACTIONGRAPH_WHISPER_MODEL` | `small` | faster-whisper model size |

## How I made it reliable

A missed commitment and an invented one are both costly in a task tracker, so I did not want to just trust the model's output. These are the safeguards I put in place:

1. **Numbered transcript.** Every utterance gets a line id (`[L12] Priya: ...`). The model must cite line ids and copy quotes verbatim.
2. **Schema-constrained output.** The response is constrained to the `MeetingExtraction` JSON schema, so there is no regex or "find the JSON in the reply" step.
3. **Grounding check.** Each quote is normalised (case, punctuation, curly quotes) and must be a substring of the cited line; a wrong line number is corrected rather than rejected, but a quote that appears nowhere marks the item as a hallucination, caps its confidence at 0.2 and forces review.
4. **Confidence is not just the model's opinion.** Final confidence = model confidence, then reduced for: no owner, owner who is not a speaker, an unresolved deadline phrase, an implicit commitment, or ambiguity notes from the model. Every reason is stored and shown in the review queue.
5. **Carry-over is guarded.** A status change for an earlier action is applied only if the model references an id it was actually given and its evidence is grounded.

## Evaluation

```bash
python eval/run_eval.py --extractor ollama -v --out eval/results/ollama-qwen3-8b.json
python eval/run_eval.py --extractor claude -v --out eval/results/claude.json
python eval/run_eval.py --extractor baseline -v
```

I put together a labelled set (`eval/data/*.gold.json`) of 8 transcripts with 37 gold action items (25 explicit, 12 implicit, plus one optional). I wrote them to include the cases I expected to be hard: requests accepted by someone else ("can you…?" / "consider it done"), commitments with no "I'll" ("That's on me", "Leave it with me", "On it"), reassignments mid-meeting, things already done, hedged non-commitments ("maybe after"), and first-person statements that are not tasks ("I'll be out next week", "I'll say this up front").

**Matching.** I pair predicted and gold items one-to-one when their evidence lines overlap, ranked by line overlap plus action-text word overlap. `--strict-owner` also requires the owner to match.

**Metrics I track.**
- Precision, recall and F1 overall and separately for explicit and implicit items (recall by gold type, precision by predicted type).
- **Hallucination rate**: share of predicted items whose evidence isn't in the transcript or whose owner isn't a participant.
- Owner, deadline and type accuracy on matched pairs.
- Review routing: share of false positives the confidence gate sent to review, and share of true positives auto-accepted.

**Results so far.** I started with a rule-based baseline (`eval/results/baseline.json`):

| slice | P | R | F1 |
|---|---|---|---|
| overall | 0.767 | 0.892 | 0.825 |
| explicit | 0.743 | 0.840 | 0.788 |
| implicit | 0.875 | 1.000 | 0.933 |

Hallucination rate 0.000 (the baseline only quotes sentences verbatim), deadline accuracy 0.61, type accuracy 0.79, and only 10% of its false positives reach review. I haven't scored the LLM extractors yet; the commands above produce those numbers. Because the set is small, I treat differences of a few points as noise. Next, I plan to grow it (for example with excerpts from the AMI or ICSI meeting corpora) before tuning prompts against it.

## Project layout

```
actiongraph/
  schema.py      Pydantic schema sent as the structured-output format
  prompts.py     system prompt (versioned) and user prompt builder
  extractor.py   ClaudeExtractor, OllamaExtractor, BaselineExtractor, confidence scoring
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
tests/           unit tests (no API key or Ollama needed; LLM clients are faked)
```

## Known limits and what I'd do next

- Whisper does not label speakers, so audio-only meetings produce `Unknown` speakers and owner resolution relies on names said aloud; those items mostly land in review. Upload a diarized JSON (`[{"speaker", "text", "start"}]`) for best results.
- Very long meetings are sent in one request (1M-token context); output is capped at 32k tokens and an `ExtractionError` is raised if that is hit.
