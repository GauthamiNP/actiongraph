# ActionGraph

**Live demo:** [actiongraph-demo.streamlit.app](https://actiongraph-demo.streamlit.app)

I built ActionGraph to turn messy meeting transcripts (or audio) into a reliable record of **decisions, action items, owners, deadlines, blockers and follow-ups**. Every action item it extracts is backed by verbatim transcript evidence and gets a confidence score, and anything ambiguous goes to a human review queue instead of straight into the tracker. Unresolved actions carry over into the next meeting of the same series, and a dashboard shows meetings, decisions, owners and overdue tasks.

My goal with this project was to practise LLM application engineering end to end: structured outputs, prompt engineering, and, most of all, measuring whether the system is actually right.

## How it works

```
 transcript / audio ──► parse & number lines ──► LLM: Ollama / Groq / Gemini (JSON schema)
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

**The dashboard running on my Mac** with a free local model (Ollama, `qwen3:8b`) after ingesting the two sample platform meetings. The LLM writes clean action titles, resolves deadlines, flags overdue items and extracts decisions:

![ActionGraph dashboard with Ollama](docs/screenshots/dashboard-ollama.png)

The tabs below were captured with the rule-based baseline extractor on the labelled meetings, so action text there is the raw sentence.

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
| Structured LLM outputs, no free-form parsing | Every extractor sends the Pydantic schema as the model's structured-output format (Ollama `format`, OpenAI-style `json_schema`, Claude `output_config.format`) and validates the reply against it |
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

I built this as a prototype that runs entirely on free resources, so the extractors are interchangeable and I can compare them in the eval. Every one of them uses schema-constrained structured output and goes through the same evidence and confidence checks.

| Extractor | Cost | Setup | Notes |
|---|---|---|---|
| `ollama` | Free | Ollama + a pulled model | Runs on my Mac; nothing leaves the machine. Schema goes in Ollama's `format` field. |
| `groq` | Free tier | `GROQ_API_KEY` from [console.groq.com](https://console.groq.com/keys) | Fast hosted open models. My pick for the live demo. |
| `gemini` | Free tier | `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey) | Gemini through its OpenAI-compatible endpoint. |
| `openrouter` | Free models | `OPENROUTER_API_KEY` | Any `:free` model on OpenRouter. |
| `baseline` | Free | none | Regex rules; a floor for the eval and the fallback when nothing else is set up. |
| `claude` | Paid (optional) | `ANTHROPIC_API_KEY` | Supported, but not needed for anything in this project. |

The hosted ones (`groq`, `gemini`, `openrouter`) send the schema as a strict `json_schema` response format, fall back to JSON mode if the provider doesn't support it, and validate and retry either way. Free tiers have rate limits, so a burst of uploads can hit a "wait a minute" error.

By default ActionGraph picks the first free option available: Ollama if it is running, then any free API key that is set, then the baseline. Force a choice with `--extractor <name>` or `ACTIONGRAPH_EXTRACTOR`; change hosted models with `ACTIONGRAPH_API_MODEL`.

**Local model tips.** I made `qwen3:8b` the default because it is good at following JSON schemas and fits on a 16 GB Mac. On 8 GB of memory try `qwen3:4b`; with 32 GB or more, `qwen3:14b` or `gemma3:12b` extract noticeably better. Set the model with `ACTIONGRAPH_OLLAMA_MODEL`. Small models are weaker at picking the right owner for "can you…? / sure" exchanges and at resolving relative dates; the evidence-grounding and review-queue checks catch many of those mistakes, so expect more items in review than with a larger model.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ACTIONGRAPH_MODEL` | `claude-opus-5-5` | Claude model for extraction |
| `ACTIONGRAPH_EFFORT` | `high` | `low` / `medium` / `high` / `xhigh` / `max` |
| `ACTIONGRAPH_REVIEW_THRESHOLD` | `0.7` | Final confidence below this goes to review |
| `ACTIONGRAPH_FALLBACKS` | `1` | Server-side refusal fallback (re-runs on a fallback model if a safety classifier declines) |
| `ACTIONGRAPH_OLLAMA_MODEL` | `qwen3:8b` | Ollama model name |
| `ACTIONGRAPH_OLLAMA_NUM_CTX` | `16384` | Context window for Ollama; raise it for meetings over ~45 minutes |
| `ACTIONGRAPH_API_MODEL` | per provider | Model for `groq` / `gemini` / `openrouter` |
| `HF_TOKEN` | unset | Free Hugging Face token; turns on speaker diarization for audio |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server |
| `ACTIONGRAPH_DB` | `actiongraph.db` | SQLite path |
| `ACTIONGRAPH_WHISPER_MODEL` | `small` | faster-whisper model size |

## Speaker identification

Owners come from who said "I'll do it", so speakers matter. For audio I do it in two free steps (`actiongraph/speakers.py`):

1. **Who spoke when.** With `pip install -e ".[audio,diarize]"` and a free `HF_TOKEN` (after accepting the terms of [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)), audio is diarized locally and each Whisper segment gets the speaker it overlaps most: "Speaker 1", "Speaker 2"...
2. **Which speaker is who.** `identify_speakers()` turns those labels into names in two passes:
   - **Rules** (`name_speakers()`), which are precise: self-introductions ("I'm Ravi"), being addressed ("Priya, can you…?" or "Hugo, the product update?" followed by the next speaker's reply), being thanked right after speaking ("Thanks, Pat"), and elimination (if everyone else talked to or about a person, the one remaining speaker is probably them).
   - **The free LLM** (`llm_name_speakers()`), for labels the rules left open. Its answers are checked before use: the quote it gives must really be in the transcript and contain the name, a name can't go to two speakers, and a speaker who says a name is not assumed to be that person.

   This runs on audio and also on uploaded transcripts that only have "Speaker N" labels, such as exports from meeting tools.

Anything it can't name stays "Speaker N", and the Meetings tab lets me rename it by hand, which updates owners and evidence for that meeting. I measure this with `python eval/speaker_eval.py` (add `--extractor ollama` for the LLM pass), which anonymises my 20 labelled transcripts and checks how many names come back. With rules alone it names **29.6%** of utterances correctly and **0%** wrongly. I chose to leave a speaker unnamed rather than guess, since a wrong owner is worse than an obvious gap. The LLM pass is there for larger models. With the tiny `qwen3:1.7b` it added no names, because its guesses failed the verification checks, and that is the intended behaviour.

## How I made it reliable

A missed commitment and an invented one are both costly in a task tracker, so I did not want to just trust the model's output. These are the safeguards I put in place:

1. **Numbered transcript.** Every utterance gets a line id (`[L12] Priya: ...`). The model must cite line ids and copy quotes verbatim.
2. **Schema-constrained output.** The response is constrained to the `MeetingExtraction` JSON schema, so there is no regex or "find the JSON in the reply" step.
3. **Grounding check.** Each quote is normalised (case, punctuation, curly quotes) and must be a substring of the cited line; a wrong line number is corrected rather than rejected. Copied line prefixes (`[L6] Priya:`) are stripped, fragments joined with "..." are checked piece by piece, and a near-verbatim quote (a word or two changed) is accepted but marked for review. A quote that appears nowhere marks the item as a hallucination, caps its confidence at 0.2 and forces review.
4. **Confidence is not just the model's opinion.** Final confidence = model confidence, then reduced for: no owner, owner who is not a speaker, an unresolved deadline phrase, an implicit commitment, or ambiguity notes from the model. Every reason is stored and shown in the review queue.
5. **Carry-over is guarded.** A status change for an earlier action is applied only if the model references an id it was actually given and its evidence is grounded.

## Evaluation

```bash
python eval/benchmark.py --quick ollama               # first number in ~5 minutes on a laptop (5 meetings)
python eval/benchmark.py baseline ollama groq gemini  # full comparison, writes eval/RESULTS.md
python eval/run_eval.py --extractor ollama -v         # one extractor, with every error listed
```

Benchmarks are built to be cheap to run on free resources:
- `--quick` scores a 5-meeting subset chosen to cover the hard cases.
- Every meeting's extraction is cached in `eval/cache/`, so an interrupted run picks up where it stopped and re-scoring is instant (`--no-cache` to redo).
- Hosted free APIs run 4 meetings in parallel (`--workers`).
- For Ollama I turn off the "thinking" step of reasoning models like qwen3 (`ACTIONGRAPH_OLLAMA_THINK=1` turns it back on). In my test this cut one meeting from 195 s to 111 s on a CPU.

I put together a labelled set (`eval/data/*.gold.json`) of **20 meetings with 81 gold action items** (58 explicit, 23 implicit, plus two optional ones that are neither rewarded nor penalised). The meetings are synthetic but varied: sprint planning, a 1:1, an incident review, a customer call, a board prep, a stand-up and more, with fillers and false starts. I wrote them to include the cases I expected to be hard: requests accepted by someone else ("can you…?" / "consider it done"), commitments with no "I'll" ("That's on me", "Leave it with me", "On it"), reassignments and declined requests ("I'd rather not… Maybe Mei?"), conditional offers ("if I get a free hour"), things already done, hedged non-commitments ("maybe after"), and first-person statements that are not tasks ("I'll be out next week", "I'll say this up front").

**Matching.** I pair predicted and gold items one-to-one when their evidence lines overlap, ranked by line overlap plus action-text word overlap. `--strict-owner` also requires the owner to match.

**Metrics I track.**
- Precision, recall and F1 overall and separately for explicit and implicit items (recall by gold type, precision by predicted type).
- **Hallucination rate**: share of predicted items whose evidence isn't in the transcript or whose owner isn't a participant.
- Owner, deadline and type accuracy on matched pairs.
- Review routing: share of false positives the confidence gate sent to review, and share of true positives auto-accepted.

**Results so far.** Full numbers are in [`eval/RESULTS.md`](eval/RESULTS.md) (full set) and [`eval/RESULTS-quick.md`](eval/RESULTS-quick.md) (quick subset), which `eval/benchmark.py` regenerates.

| extractor | set | F1 | P | R | explicit F1 | implicit F1 | hallucination | owner acc | deadline acc |
|---|---|---|---|---|---|---|---|---|---|
| rule-based baseline | full (20) | 0.881 | 0.851 | 0.914 | 0.883 | 0.892 | 0.000 | 1.00 | 0.58 |
| rule-based baseline | quick (5) | 0.851 | 0.833 | 0.870 | 0.903 | 0.787 | 0.000 | 1.00 | 0.65 |
| **Ollama `qwen3:8b`** (free, local, MacBook Air) | quick (5) | **0.958** | 0.920 | **1.000** | 1.000 | 0.500 | 0.000 | 1.00 | 0.65 |
| Ollama `qwen3:1.7b` (tiny model, CPU smoke test) | quick (5) | 0.739 | 0.739 | 0.739 | 0.750 | 0.727 | 0.043 | 0.94 | 0.53 |

What `qwen3:8b` did on the 5-meeting quick set (23 gold action items, 25 predicted), about 2.5 minutes per meeting on my MacBook Air:
- **It found every action item** (recall 1.000), explicit and implicit, and every owner was right.
- **The 2 false positives were both unowned "someone should" ideas** ("write a postmortem", "look at the build time"). It left their owner empty, and the confidence gate sent both to the review queue; 96% of the correct items were auto-accepted.
- **No hallucinated evidence.** My first run reported 44%, but that was mostly my checker being too strict rather than the model making things up. I changed it to accept a copied `[L6] Priya:` prefix, fragments joined with "...", near-verbatim quotes (flagged for review) and an owner written as the text "null". After that, the only remaining flag was the "null" owner, which now counts as unassigned, so the rate is 0 of 25.
- **The weak spot is the explicit/implicit label.** It labelled most implicit commitments ("I can take a look") as explicit, so the type is right only 57% of the time. Implicit precision is 0.33 for that reason, and implicit F1 is 0.50, even though it found all 11 implicit items. Deadlines are right 65% of the time.

I haven't run `qwen3:8b` on the full 20-meeting set yet, so treat these as early numbers from 5 meetings.

What I take from these so far: on this quick set the LLM beats the baseline at finding commitments and writing clean action items, and the evidence check keeps it honest. The baseline's F1 looks high partly because my matching is lenient (any overlap with the gold evidence lines counts) and because it copies sentences, so it can't hallucinate; it gets deadlines wrong more often and produces no summaries, decisions or blockers. Because the set is small and synthetic, I treat differences of a few points as noise. Next I'd fix the implicit/explicit labelling in the prompt, run the full set, and add real meetings, for example excerpts from the AMI meeting corpus (CC BY 4.0).

## Docker

```bash
cp .env.example .env              # add a free key if you want, or leave it empty
docker compose up --build         # dashboard on :8501, API on :8000
```

The containers use Ollama running natively on the host (`host.docker.internal:11434`), because Docker on a Mac can't use the GPU. `docker compose --profile ollama up` runs Ollama in a container too, which works anywhere but is slower.

## CI

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request: unit tests, the baseline eval (failing the build if F1 drops below 0.80), the speaker-naming eval, and a Docker build with a health-check smoke test. Results show up in the run's summary. It needs no secrets, and the free GitHub Actions minutes cover it.

## Live demo

**Try it: [actiongraph-demo.streamlit.app](https://actiongraph-demo.streamlit.app)**

I host the demo for free on Streamlit Community Cloud. It uses the free rule-based extractor, so it needs no API key and costs nothing, but action items are the raw sentences and there are no summaries or decisions. For the LLM version, run it locally with Ollama (see [Quick start](#quick-start)). The demo starts empty; click **Load sample meetings** to load the 20 labelled meetings, or paste your own transcript in the sidebar. Its storage is temporary, so data resets when the app restarts.

To deploy your own copy:

1. Sign in at share.streamlit.io with GitHub and click **Create app**.
2. Pick this repo, branch `main`, main file `dashboard/app.py`.
3. Optionally, under **Advanced settings → Secrets**, add a free `GROQ_API_KEY = "..."` to use an LLM. Without it the demo uses the rule-based extractor.
4. Deploy, then click **Load sample meetings**.

For a persistent free alternative, the Dockerfile also runs as-is on a Hugging Face Docker Space (set the `PORT` variable to `7860`).

## Project layout

```
actiongraph/
  schema.py      Pydantic schema sent as the structured-output format
  prompts.py     system prompt (versioned) and user prompt builder
  extractor.py   Ollama / free hosted API / Claude / baseline extractors, confidence scoring
  speakers.py    diarization alignment and automatic speaker naming
  evidence.py    quote grounding
  transcript.py  parsers for text / VTT / SRT / JSON segments
  stt.py         faster-whisper transcription
  dates.py       relative deadline resolution (baseline + checks)
  store.py       SQLite storage, carry-over and overdue queries
  pipeline.py    one meeting end to end
  api.py         FastAPI
  cli.py         ingest / extract / overdue
dashboard/app.py Streamlit dashboard
eval/            labelled data, eval runner, benchmark, speaker-naming eval
tests/           unit tests (no API key or Ollama needed; LLM clients are faked)
```

## Known limits and what I'd do next

- Speaker naming only uses cues inside the meeting, so about two thirds of utterances stay "Speaker N" and need a manual rename. Next I'd add voice enrollment (a short sample per person) to match voices across meetings.
- Very long meetings are sent in one request (1M-token context); output is capped at 32k tokens and an `ExtractionError` is raised if that is hit.
