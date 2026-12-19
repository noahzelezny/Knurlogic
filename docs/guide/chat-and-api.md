# Chat and the HTTP API

Every loaded model is an HTTP server (port 8080 by default) that speaks the
OpenAI, Anthropic Messages, OpenAI Responses and Ollama shapes. The page
(port 8899) also forwards chat requests to whichever running model they
name.

## Two addresses

| address | use it when |
|---|---|
| the model's own port, e.g. `http://127.0.0.1:8080` | one model; everything below is served here |
| the page, `http://127.0.0.1:8899` | several models, here or on other Macs: it forwards `POST /v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens` and `/v1/embeddings` to the server whose model id the request's `model` names. Its `GET /v1/models` lists every model it can reach, with the machine each runs on. |

`GET /v1/models` on a model server returns the one model it serves. Use its
`id`, or on the page, the id you want routed to.

The same model can run on two Macs. The page's `GET /v1/models` lists each
model once, with every copy under `instances`. A request goes to this
Mac's copy unless it names another:

- `"model": "<id>@<machine id>"` (as each instance's `model` says; a
  machine's name works too), or
- the header `X-Knurlogic-Machine: <machine id or name>`.

A request with `X-Client-Session` stays on the copy that served its
session last, where its prompt cache is.

## Connect a client

The page's **Connect** panel shows these for the models running now, and
`knurlogic connect --port 8080` prints them for one server.

**Claude Code** (or any Anthropic Messages client):

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=x \
ANTHROPIC_DEFAULT_OPUS_MODEL=local \
ANTHROPIC_DEFAULT_SONNET_MODEL=local \
ANTHROPIC_DEFAULT_HAIKU_MODEL=local \
API_TIMEOUT_MS=3000000 \
claude
```

The API key is not checked but must be set. The long timeout is there
because a local model is slower than the hosted one. Pointed at the page
(`:8899`), each tier can name a different running model.

**OpenAI-compatible clients** (Zed, Cline, Continue, Open WebUI): base URL
`http://127.0.0.1:8080/v1`, any API key, model `local`.

**Ollama clients**: `OLLAMA_HOST=http://127.0.0.1:8080`.

**MCP**, for an agent that manages models: see [mcp.md](mcp.md).

## Endpoints on a model server

| endpoint | |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat (also `/chat/completions`) |
| `POST /v1/completions` | OpenAI text completion |
| `POST /v1/messages` | Anthropic Messages, including tool use and streaming |
| `POST /v1/messages/count_tokens` | Anthropic token count |
| `POST /v1/responses` | OpenAI Responses: function tools, streaming, reasoning summaries |
| `POST /api/chat`, `/api/generate`, `/api/show`; `GET /api/tags`, `/api/version` | Ollama (streaming NDJSON by default) |
| `GET /v1/models` | the model: `id`, `status` (`loading`, `ready`, `failed`, or why memory is short), `capabilities` (text, vision, thinking; embeddings for an embedding model; audio for a speech model), `size_bytes`, `context_length`, `sampling_defaults`, `thinking` levels |
| `GET /health` | `{"status": "ok", ...}` |
| `GET /v1/residency` | the model, its memory, state, requests waiting and running, recovery |
| `POST /v1/ensure` | load or switch to a model ([loading-models.md](loading-models.md)) |
| `GET /v1/usage` | request rollups, loopback only ([usage-and-telemetry.md](usage-and-telemetry.md)) |
| `/v1/prompt-cache...` | the prompt cache, loopback only ([prompt-cache.md](prompt-cache.md)) |

## Embeddings

An embedding model (Qwen3-Embedding: a folder or Hugging Face entry whose
name says `Embedding`, or one with sentence-transformers' `modules.json`)
loads like any other model, on either Mac, from the page or `POST
/loaded.json`, and is listed in `GET /v1/models` with `capabilities:
["embeddings"]`. Its server answers one thing:

| endpoint | |
|---|---|
| `POST /v1/embeddings` | OpenAI embeddings: `{"input": "text" or ["text", ...], "model": ...}` -> `{"object": "list", "data": [{"object": "embedding", "index", "embedding": [...]}], "model", "usage"}` |

plus `GET /v1/models`, `/health`, `/v1/residency` and `/status.json`.
Each vector is the last token's final hidden state, L2-normalized,
from one forward pass per text (no padding), the text cut to 512 tokens.
`encoding_format: "base64"` returns little-endian float32; token-array
inputs and `dimensions` are refused with a 400. The weights are dropped
after 10 minutes with no request and loaded again by the next one (a
second or two), so the ~320 MiB model stays out of a big model's way;
the server itself stays up until it is unloaded. A model from the Hugging Face
cache is named by its repo id (`mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ`),
as in `/models.json`. Through the page (`http://127.0.0.1:8899/v1/embeddings`)
the request reaches the embedder on whichever Mac holds it.

## Transcription

A speech model (a Whisper conversion such as
`mlx-community/whisper-large-v3-turbo`: `model_type` `whisper`) is listed
in `/models.json` with `kind: "speech"`, tagged SPEECH in the picker, and
loads like any model on its own port; `GET /v1/models` lists it with
`capabilities: ["audio"]`. Its server answers one thing:

| endpoint | |
|---|---|
| `POST /v1/audio/transcriptions` | OpenAI transcription, `multipart/form-data`: `file` (audio, or a video with an audio track), `model`, `language` (ISO code; omitted, Whisper detects it), `prompt` (names, spellings), `temperature` (0 by default: Whisper's fallback ladder), `response_format` (`json`, `text`, `srt`, `vtt`, `verbose_json`), `timestamp_granularities[]` (`segment`, `word`; `verbose_json` only) |

plus `GET /v1/models`, `/health`, `/v1/residency` and `/status.json`.
`json` is `{"text"}`; `srt` and `vtt` are cues from Whisper's segments;
`verbose_json` is OpenAI's `task`, `language`, `duration`, `text`,
`segments[]` and, with `word`, `words[]` of exactly `{word, start, end}`.

```bash
curl http://127.0.0.1:PORT/v1/audio/transcriptions \
  -F file=@clip.m4a -F model=mlx-community/whisper-large-v3-turbo \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

Word times are not Whisper's own: the transcript is aligned against the
audio by `mlx-community/Qwen3-ForcedAligner-0.6B-4bit`, which must be in
a model store on the same Mac (the Hugging Face cache is one; nothing is
downloaded). It loads with the first `word` request and stays beside the
speech model. Without it `segment` still works and `word` answers 400
(`code: "aligner_missing"`). A word the aligner could not time keeps a
place inside its segment and is listed by index in
`knurlogic.alignment.untimed`, beside each window's report
(`knurlogic.alignment.windows`: `start`, `end`, `words`, `matched`,
`aligned`, and `reason` when it did not hold); a client that reads only
`words[]` still works. The aligner knows 11 languages (en, zh, yue, fr,
de, it, ja, ko, pt, ru, es); in another the words come back untimed.

Audio is decoded by the `ffmpeg` on `PATH`. Without it the route answers
503 (`code: "ffmpeg_missing"`); a file with no audio track is a 400 on
`file`. The chat routes on a speech model's port answer 400, as a chat
model's port does on `/v1/audio/transcriptions`. The page's router does
not forward transcriptions yet: send them to the speech model's own port.

The Responses API keeps no conversation: `previous_response_id` and
`store: true` are refused, so resend the input.

A request from a browser is answered only for the server's own page or an
origin allowed with `--allow-origin`.

## Sampling

A parameter you leave out takes the model's own recommendation (from its
`generation_config.json`), listed in `/v1/models` as `sampling_defaults`; a
model that recommends nothing is greedy. What was used is reported in
`usage.knurlogic.sampling`.

Accepted: `temperature`, `top_p`, `top_k`, `min_p`, `xtc_probability`,
`xtc_threshold`, `seed`, `repetition_penalty`, `presence_penalty`,
`frequency_penalty` (and their `*_context_size`), `logit_bias`, `stop`,
`logprobs`, `top_logprobs` (0-20), `prompt_logprobs` (see below),
`max_tokens` or `max_completion_tokens`.
Without `max_tokens` the answer may use the rest of the context window.
`n` above 1 is refused: send the request n times (they are batched).

## Thinking

One control for every model: OpenAI's `reasoning_effort` (or
`reasoning: {"effort": ...}`), on the ladder
`none < minimal < low < medium < high < xhigh`. Knurlogic translates it to
the model's own chat-template controls. A level the template does not have
goes to the nearest one **at or above** it; `none` on a template with no off
switch goes to its lowest level. A word not on the ladder is refused (400).
There is no token budget.

- What was applied is in `usage.knurlogic.thinking`: `requested`,
  `applied`, `native`, and a `note` when it differs.
- `GET /v1/models` lists the model's levels under `thinking`; the MCP
  `models` tool says what each ladder level maps to.
- Reasoning is streamed by default. `reasoning: {"exclude": true}` leaves
  it out. Its count is `usage.completion_tokens_details.reasoning_tokens`.
- Your own `chat_template_kwargs` win, key by key.
- A request that names no level gets the model's **Thinking default**
  (Settings -> Models), or the template's own default.

On `/v1/messages`: `thinking: {"type": "disabled"}` asks for none;
`{"type": "enabled"}` keeps the model's default and returns thinking
blocks. `budget_tokens` is ignored. `reasoning_effort` and `reasoning_loop`
fields are passed on.

### Thinking loops

`reasoning_loop: true` (or `{"nudge": "...", "halt_after": 2}`) watches the
thinking for a block of lines repeated verbatim three times back to back,
however long, or a piece of a line repeated three times over 200 characters
or more in a line that never ends.
On a loop the server writes the nudge into the thinking, where it streams
as reasoning and stays in what the client keeps; after `halt_after` nudges
the next loop ends the thinking instead. On with Thinking auto (say
`reasoning_loop: false` to turn it off there); otherwise off unless asked.
What it did is
in `usage.knurlogic.thinking.loop`: `nudges`, `halted`, and each loop's
`at_token`, `repeats` and `period_lines`.

### Continuing a reply

`continue_final_message: true` makes the model carry on the last message,
which must be the assistant's and have no tool calls, instead of answering
it. With `content`, the reply continues that text. With no `content` and a
`reasoning_content`, the think block stays open: the model keeps thinking
from the given thought as its own, then answers, and its output streams as
reasoning first. The returned text is only what the model added. The
history before that message is a prompt-cache checkpoint, so branches that
share it and differ only in the continued text reuse it.
On the Messages API a last assistant message is continued
this way without the flag, as Anthropic's prefill. A template that leaves
the final turn's text out of its render answers 400.

### Scoring the prompt's tail

`prompt_logprobs: N` (an integer, at least 1) returns the log-probability
of the prompt's own last N tokens, each scored by the model given
everything before it (teacher-forced), from the same prefill that serves
the request. With `continue_final_message` they are the continued text or
thought. With `top_logprobs` each also lists its best alternatives. They
are at `choices[0].prompt_logprobs`, oldest first, entries shaped like
`logprobs.content`'s (`token`, `id`, `logprob`, `top_logprobs`); a stream
sends them in their own chunk, on the choice, before the reply. The
prompt cache still serves the history before them; those N tokens are
always recomputed. A 400 for N not shorter than the prompt, a request with
images, or a model split over a cluster.

## Tools

Send OpenAI `tools` or Anthropic `tools`; calls come back as `tool_calls`
or `tool_use` blocks, streaming or not. Whether a model emits good calls is
the model's; `knurlogic doctor <model>` says which tool-call dialect its
template uses.

`tool_choice`: `"auto"`, `"none"`, `"required"` or
`{"type": "function", "function": {"name": ...}}`. On `/v1/messages`:
`auto`, `any` (= required), `none`, or `{"type": "tool", "name": ...}`.
Anything else is a 400.

## Images

Send `image_url` parts with `data:` URLs (or Anthropic base64 image
blocks) to a vision model. URLs are not fetched. See [vision.md](vision.md).

## Long conversations

- `usage.knurlogic.context = {tokens, window}` in every chat response says
  how full the window is.
- A prompt past the context length is refused (400), and `max_tokens` is
  trimmed to fit.
- The server can compact the conversation for you: [compaction.md](compaction.md).
- The prompt cache makes the next turn read only what is new:
  [prompt-cache.md](prompt-cache.md).

## Headers

Request headers, all optional:

| header | |
|---|---|
| `X-Request-Id` | your id for this request (1-128 printable ASCII); echoed back and used as its ledger row id. Otherwise the server makes one. |
| `X-Client` | `<name>/<version>` of your client |
| `X-Client-Session` | your conversation or job id; also owns its prompt-cache entries |
| `X-Client-Run` | a sub-unit (a worker, a sub-task) |
| `X-Client-Role` | a short label (`pm`, `worker`, ...) |
| `X-Cache-Keep`, `X-Cache-Retain` | prompt-cache policy ([prompt-cache.md](prompt-cache.md)) |

Response headers:

| header | |
|---|---|
| `X-Request-Id` | this request's id |
| `X-Knurlogic-Concurrency` | `rows=N, more=?1\|?0`: how many requests decode together now, and whether one more is measured to help (`more` left out when not measured) |

## Streaming

Server-sent events in each API's own shape. While a long prompt is read,
knurlogic sends progress:

```
event: knurlogic.progress
data: {"request_id": "...", "phase": "prefill", "done": 1840, "total": 3200, "tps": 410.2, "queue": {"ahead": 0}}
```

`phase` is `queue` while waiting to start (every second) and `prefill`
while reading the prompt. `/v1/messages` streams always carry it; on the
OpenAI shapes it is sent only to a client that names itself with
`X-Client` (the OpenAI SDK does not skip unknown events). Ollama streams
have no events.

A client that disconnects cancels its request, streaming or not.

## Errors

OpenAI-shaped: `{"error": {"message", "type", "param", "code"}}`.

| status | meaning |
|---|---|
| 400 | a bad request: invalid JSON, `n > 1`, an unknown `reasoning_effort`, a bad `tool_choice`, images sent to a model without vision, a prompt past the context length |
| 413 | the body is over `--max-request-mib`, or an image is too large |
| 503 + `Retry-After: 5` | no model loaded |
| 503 + `Retry-After: 10` | not enough memory now (`insufficient_memory`) |
| 503 + `Retry-After: 30` | a cluster job failed (`cluster_failed`) |

Nothing is refused for queue length: requests wait.
