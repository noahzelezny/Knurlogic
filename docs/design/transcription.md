# Transcription: speech to text with aligned word times

Status: design approved (Noah, 2026-11-17): ships in 0.1.11, models' code
vendored, Scout's model builds reused, ffmpeg as the decoder.
Asked for by Emery (captions with a word-by-word karaoke highlight); Noah,
2026-11-17: "It can go into the next tag. I like the OpenAI endpoints", and
Scout's word-timing work is to be improved on, not copied.

## What a client sees

`POST /v1/audio/transcriptions`, OpenAI's shape, multipart:

| field | |
|---|---|
| `file` | the audio (or a video with an audio track) |
| `model` | a speech model's id from `/v1/models` |
| `language` | ISO code; omitted, Whisper detects it |
| `prompt` | Whisper's initial prompt (names, spellings) |
| `temperature` | 0 by default |
| `response_format` | `json` (default), `text`, `srt`, `vtt`, `verbose_json` |
| `timestamp_granularities[]` | `segment`, `word` (verbose_json only, as OpenAI) |

`verbose_json` is OpenAI's: `task`, `language`, `duration`, `text`,
`segments[]` (`id`, `start`, `end`, `text`, ...), and with `word`,
`words[]` `{word, start, end}`. Knurlogic adds one object, `knurlogic`,
which a client may ignore: per window, whether alignment held, and the
words it could not time (below). Emery reads `words[]` only.

A speech model is listed in `/v1/models` with capability `"audio"` and is
loaded, unloaded and supervised by the page like any model: its own
`serve` process on its own port. The chat routes on that port answer 400
("a speech model"), as a chat model's port answers 400 on the audio route.

## Word times: aligned, not Whisper's

Scout measured it (`scout/apps/editor/forced_align.py`, 6 clips, 1,954
words): Whisper's word times are DTW over cross-attention, quantised to
20 ms, each word's end the next one's start, onsets a median 70 ms early,
26.4 % of highlights on the wrong word. A forced aligner given the known
text and scored against the frames: 4.5 %. So `word` granularity always
means: transcribe, then align. There is no Whisper-DTW mode to choose.

The pipeline, one request:

1. **Decode** the upload to 16 kHz mono float with `ffmpeg`, found on
   `PATH` (Scout's decoder, already on both Macs; Noah, 2026-11-17: prefer
   what is installed). Video in, audio track out; no track is a 400
   naming it. No `ffmpeg`: the speech model still loads, and the route
   answers 503 saying ffmpeg is needed, so the cause is never a stack
   trace.
2. **Transcribe** with Whisper at segment granularity. No word DTW: the
   aligner replaces it, so its decode cost is not paid (Scout paid it and
   then threw the times away).
3. **Align** windows of segments, up to 120 s each (Scout's measured best:
   4.6 % at 120 s against 7.9 % at 30 s for 0.16 GB more), cut on segment
   boundaries rather than on a word's time, padded 0.25 s. The aligner is
   `mlx-community/Qwen3-ForcedAligner-0.6B-4bit` (4-bit measured equal to
   8-bit), the build Scout ran. Each window's
   items map back to Whisper's words by order, LCS where the aligner split
   or merged a token; under half matched, that window keeps Whisper's
   segment and its words are reported untimed rather than DTW-timed.
4. **Repair**, as Scout learnt it had to, in this order: re-anchor a short
   function word glued to a breath across two 2 s gaps; make onsets
   strictly increasing (10 ms) with a 40 ms floor; clamp a word longer
   than its plausible duration (0.35 s + 0.45 s a syllable, at least 1 s)
   and mark it. Each repair keeps the measurement that set it as a
   constant beside it.

What is better than Scout, and why:

- **One place.** Scout's alignment lived in the editor, the voice route
  and the whisper sidecar, with a remote/local fallback ladder and a
  60 s cooldown between them. Here the server owns it end to end and a
  client gets aligned times or a named reason, nothing in between.
- **No DTW pass** (step 2): the time it cost is saved.
- **Windows on segment boundaries**: a window never cuts a sentence.
  Scout tried cutting at the widest pause and it did not help; segment
  boundaries are a different cut and are a guess until measured on the
  same bar (CH0). If they do not beat a plain time slice, the plain
  slice stays.
- **Honest misses.** Scout fell back to Whisper's times silently. Here a
  word the aligner could not time, or whose time a repair invented, is
  listed in `knurlogic.untimed` by index; `words[]` keeps OpenAI's three
  fields so a client that ignores the list still works.
- **Memory.** The aligner (~1.7 GB peak RSS at 120 s, measured) loads on
  the first `word` request and stays with the speech model; the page's
  ledger counts both as the model's footprint, so a load that does not
  fit is refused up front rather than squeezing a chat model.

## Where it lives

- `engine/audio/`: the Whisper model and decode loop, the aligner, the
  window/map/repair passes. Only `engine/` imports mlx, so all of it is
  here. Families-style folders for the two models (`whisper`,
  `qwen3_aligner`) with vendored code under `architecture/` and a
  PROVENANCE.md, as the chat families do.
- `interfaces/http/audio.py`: the multipart route (the stdlib's MIME
  parser), response formats (srt/vtt written from segments).
  `interfaces/http/model_server.py` holds what it shares with the
  embedding server (the app's guards, the GET routes, the serve loop).
- `machine/discover.py`: `whisper` leaves `NON_CHAT_MODEL_TYPES` and
  becomes a speech kind; the picker shows it as speech, not chat.

## Conformance

Emery's model picker mirrors the page's `/models.json` and `/loaded.json`.
Their shapes get pinned in `tests/interfaces/` (fields, types, a speech
model's entry) in the same change, so a field Emery reads cannot move
without a red test.

## Decided (Noah, 2026-11-17)

1. **Tag:** 0.1.11; 0.1.10 is not held for it.
2. **Vendor:** both models' code goes into `engine/audio/` families, as
   the chat families are ("that's kind of what we've been doing so far").
3. **No downloads:** Scout's builds are reused. `whisper-large-v3-turbo`
   is in both Macs' HF caches; `Qwen3-ForcedAligner-0.6B-4bit` (931 MB) is
   in the M4's. The speech model is found where discovery already looks
   (the HF cache is a store); the aligner is found by its repo id in the
   same stores, and a speech model on a Mac without it serves `segment`
   and answers `word` with 400 naming the missing aligner.
4. **Decoder:** ffmpeg on `PATH`, no new dependency.

## As built (2026-11-17)

What the design did not say, decided while building it:

- **Words are Whisper's text split on whitespace.** With no DTW there are
  no Whisper word tokens; a segment's text split on spaces is the word
  list `words[]` reports and the aligner is given. A language written
  without spaces is one "word" per run, and the map joins the aligner's
  per-character items back into it (in order first; LCS when the order
  breaks). Matching keeps letters, digits and apostrophes in any script
  (the aligner's own rule), where Scout's kept ASCII only.
- **Where an untimed word sits.** A word the aligner did not time keeps
  a place spread over its segment by length; inside a window that held,
  a run of them is spread between the timed words either side. Then the
  sanitiser and the plausibility clamp run over every word, so `words[]`
  always has strictly increasing, non-overlapping times. Untimed: not
  matched, in a window that did not hold, re-anchored, or clamped.
- **A language the aligner does not know** (it has 11) leaves its words
  untimed with that reason on each window, rather than refusing the
  request or aligning as English (Scout's default).
- **One worker thread** runs every mlx call of a speech server: an array
  made on one thread's stream cannot be evaluated on another's (the
  first in-process test failed with "There is no Stream(gpu, 1) in
  current thread"). It also makes requests one at a time.
- **ffmpeg reads a temporary file**, not a pipe: an MP4/MOV with its
  index at the end needs a seekable input.
- **The footprint**: `/v1/models`' and `/status.json`'s `size_bytes` for
  a speech model are Whisper's weights plus the aligner's when it is on
  the Mac, so a fit counts both before the first `word` request loads it;
  `/v1/residency` reports the process's active bytes.
- **The page's router** does not forward a multipart request by `model`
  yet; clients send transcriptions to the speech model's port.
- `/loaded.json` rows carry `kind` (from `/status.json`'s artifact).
