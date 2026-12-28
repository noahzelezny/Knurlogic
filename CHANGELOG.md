# Changelog

## Unreleased

### Mistral 5 (NemoChonk Nano and Flash)

* New family `mistral5`: text, images, tool calls, the low / high / max
  thinking levels, the maker's drafting head, saved prompt caches and the
  pipeline split. Nano runs from the maker's own files, unconverted; Flash
  is served from a VQ build. The tensor split is refused by name.
* Drafting changes no token of a reply: checked on Nano's and Flash's real
  weights. It drafts three tokens a step (`KNURLOGIC_MTP_CHAIN` changes it).
* A drafting head's experts may be VQ, read by the head file's own
  `vq_modules` record and run on the model's own `model.py`.

### Speed and memory

* Every family's decode step starts on the GPU while Python still builds it.
  Qwen3.6-35B-A3B 4-bit on an M4 Max: 76 to 89 tok/s, three requests at once
  168 to 190, the same text. One Mac and pipeline splits; tensor splits run
  as before.
* A model near the size of a Mac's memory loads without swapping: its files
  are dropped from macOS's file cache as they are read, where the two copies
  used to meet and macOS compressed and swapped the model. Loading 104 GiB on
  a 128 GiB M4 Max: 75 GiB compressed and 2 GB swapped before, neither now.

### Page

* The room a model leaves for context counts what reading a prompt really
  takes (it said 8k tokens for a model that had read 30k), and follows what a
  running model has measured since.
* A model that failed or is being relaunched on another Mac is listed.
* `/v1/prompt-cache` calls take `<id>@<machine>` or `X-Knurlogic-Machine`,
  as chats do, when a model runs on two Macs.

### Prompt cache

* Two requests of one keep-latest session running at the same time (a
  harness's side question asked mid-step, and the next step asked while
  it runs) no longer delete each other's conversation checkpoint:
  whichever finished last deleted the other line's, and the next step
  re-read the conversation from the system prompt (146k tokens, 49
  minutes, DeepSeek-V4).
* When the prompt cache must shrink, each session's newest conversation
  checkpoint and the shared system-prompt checkpoints go last. mlx-lm took
  the oldest checkpoint whenever checkpoints outnumbered full entries, so
  other agents' requests could evict a session's own checkpoint, the only
  point DeepSeek-V4 and hybrid models resume from, while its outdated
  full entry stayed. Every eviction is now logged.
* A split model's following ranks restore nothing at load, as rank 0
  has not since 0.1.10: each still read up to 80 saved entries into memory,
  uncapped, only for the ranks' vote to discard them. Loading a 35B split
  beside DeepSeek-V4 read 58 on the Mac Studio, swapped both models' memory
  out and stalled them.
* A saved prompt-cache entry (borrowed ones too) is read back only when a
  request continues it and it fits in the memory free at that moment;
  otherwise the request prefills, and the skip is logged.
* A model folder with no drafting head uses the head beside another quant
  of the same model in the same folder (same architecture and tokenizer),
  and logs it: GLM-5.3-Flash's sk4 requant shipped none, while its 2.7bpw
  and 3.1bpw siblings carry the same one.
* A pipeline split keeps the layers Thinking auto reads (its probe's and
  its runaway gate's) on the leading machine when it has the room: a
  23/22 GLM-5.3-Flash split had put the gate's layer 20 on the follower,
  which switched the gate off. Where there is no room, the placement says
  auto's stop or runaway gate is off.
* Thinking auto turns the thinking-loop breaker (`reasoning_loop`) on
  unless the request says `false`: GLM-5.3-Flash looped for 33k tokens of
  thinking under auto while the breaker, shipped since 0.1.10, waited to
  be asked for.
* The loop breaker catches a loop of any length at its third copy: it
  keeps every line of the thinking, not an 8,000-character window, and
  compares only the periods that end on an earlier copy of the newest
  line. GLM-5.3-Flash had looped on a 24-line block for 59 copies, then on
  a 113-line, 23,000-character block for 5 hours, without a nudge. A
  loop inside one line that never ends trips too (a unit repeated three
  times over at least 200 characters): a reviewer had looped for 4 hours
  on a sentence, then on " already", with no newline after one nudge.
* The server logs one line per finished request that ran Thinking auto or
  the loop breaker: whether auto stopped and where, its highest confidence
  over how many breaks, deferrals, and loop nudges.

## 0.1.11

### Prompt cache

* An agent's step resumes from the previous step's conversation checkpoint
  again on DeepSeek-V4: where a generation prompt's first characters merge
  into the conversation's last token (a tool result's `>` and the effort
  text's blank line are one token), the checkpoint ended before `<think>`,
  past text the next step does not have, and every step re-read everything
  after the system prompt (about 20 minutes a step at 109k tokens). It now
  ends where the two renders' tokens part.
* The hit a request is admitted with counts a longer entry only when its
  cache can be cut back: on DeepSeek-V4 and hybrid models the over-count
  hid a shorter entry on disk from being read back.
* On a split model, a park keeps in memory what its commit has not shipped
  yet, so the session's next step finds its checkpoint.

### Templates

* Qwen3.8: the reasoning-effort text is a system turn just before the
  reply, not the start of the last user message: a new user message no
  longer drops the conversation's cache.
* Qwen4-35B has its own thinking dialect: off, low, high (default), xhigh.
  `medium` was refused and `high` not offered.
* Gemma 4, thinking on: `<|think|>` is written before each model turn, so a
  step ending in a tool result keeps thinking on (it was silently off
  mid-loop); earlier turns' reasoning a client sends back is kept, as for
  Qwen3.5, so a new user message keeps the cache. Switching thinking on or
  off mid-conversation re-reads from the first answer.
* DeepSeek-V4: `latest_reminder` goes before the first user turn (where
  DeepSeek's goldens put it), not the last, so it no longer moves each turn.

### Models

- Qwen4 (`qwen4_moe`, Qwen4-35B-A3B) loads through the Qwen 3.8
  (`qwen4_exp`) code: the same architecture under a new name. Checked
  against the real weights: the maker's chat encoder byte for byte, tool
  calls, every thinking level, images, and a bf16 reference golden.
- Qwen4's bf16 release loads: its tokenizer runs the maker's own code,
  which transformers refuses, so the maker's `tokenizer-compat/` (a plain
  tokenizer and Jinja template) is read instead.
- Qwen 3.5 to 3.8 and Qwen4, bf16: the delta-net's q/k, the stream mean and
  the PLE gate's sum are kept in float32 as the reference does (bf16 error
  against it down to 0.16 of its spread).
- Qwen 3.8 and Qwen4, tensor split: the same request at temperature 0 gave
  a different answer each time (the n-gram lookup summed differently run
  to run under the ranks' fast GPU sync). It is now the same every time.
- A client's own thinking kwargs replace the server's as a set:
  `reasoning_effort="off"` in `chat_template_kwargs` (Qwen4's README) is
  refused no longer.

### Transcription

* `POST /v1/audio/transcriptions`, OpenAI's shape: a Whisper model
  (`model_type` `whisper`) is a speech model, listed with `kind: "speech"`
  in `/models.json` and `capabilities: ["audio"]` in `/v1/models`, served
  on its own port. `json`, `text`, `srt`, `vtt` and `verbose_json`;
  `timestamp_granularities[]` `segment` and `word`.
* Word times come from a forced aligner
  (`mlx-community/Qwen3-ForcedAligner-0.6B-4bit`, found in the model
  stores), never from Whisper's DTW: windows of up to 120 s on segment
  boundaries, then Scout's repairs. Words the aligner could not time are
  listed in `verbose_json`'s `knurlogic.alignment.untimed`.
* Whisper (mlx-whisper 0.4.3) and the aligner (mlx-audio 0.5.4) are
  vendored; no new dependency. Audio is decoded by `ffmpeg` on `PATH`.
* `/loaded.json`'s rows carry `kind`; the shapes of `/models.json` and
  `/loaded.json` are pinned by tests.

### Drafting

* The draft-or-plain controller and the verify-width picker choose the
  faster option at one row: a step is timed start to start (the serving
  loop's per-step work included), costs per token are a window's seconds
  over its tokens with stalls left out, the step after an admission or
  a row's last step is not timed, and a flip between rechecks is checked
  before it stands.
* `KNURLOGIC_MTP_HEAD_TEMP` (developer, 0 to 2, 0 excluded; unset is 1)
  divides the MTP head's draft logits before a sampled, unseeded row draws
  its draft; the rejection is against that same draft distribution, so
  output is still the target's. Greedy and seeded rows are unchanged.
* A drafting step is lighter: the head projects only its last position to
  the vocabulary (same logits).
* A block drafting step waits less: the chained head's drafts and the
  head's pass over the committed tokens run on the GPU while the next work
  is built, and greedy verdicts are read in one argmax (same tokens).
* The Qwen3.5 / 3.6 MTP head (`mtp-head-q6.safetensors`) can draft a block
  of 2 to 4 tokens a step by chaining itself, each further draft from its
  own previous output and token, verified in one forward like a DSpark
  block. Set `KNURLOGIC_MTP_CHAIN=k` (a developer setting, read at serve
  start; above 4 the server refuses to start). Unset or 1 is the one-token
  loop, unchanged. Prompt cache entries are the one-token head's: the
  chained drafts are never kept in the head's cache, and a chained run
  reads and writes the same saved entries as the unchained head. A head
  that cannot chain logs a warning and drafts one token a step.
* Qwen3.5 / 3.6 MoE trunks (`qwen3_5`, `qwen3_5_moe`) serve a DSpark block
  drafter: with `dspark_block_size` in the config and
  `mtp-head-dspark.safetensors` beside the weights, a step drafts a block
  and verifies it in one forward. The sidecar is trained by VQ Lab; a
  sidecar that disagrees with the config is refused with both sides named.
* A prompt-cache entry stored before the drafting head was loaded keeps its
  trunk hit and that row runs without drafting, instead of prefilling the
  whole prompt again (a 95k-token session re-prefilled for 132 s).

### Prompt cache

* A saved session records which drafting head file made its head cache
  (name and size). After the head file is swapped for another of the same
  kind, a saved session keeps its trunk hit and runs without drafting
  instead of reusing the old head's cache. Entries saved before this
  update are read that way once.
* A model's identity, which keys its saved prompt caches, covers its own
  weight files only: adding, swapping or renaming a drafting head beside
  them no longer orphans every saved session. Saved prompt caches of
  models with a drafting head are rebuilt once after this update.
* A folder with a block drafter's sidecar its config does not arm drafts
  with the one-token head beside it, and the launch banner, resolver, fit
  and binding all name that head; the fit counts only its bytes.
* A rejected draft no longer runs the trunk a second time on Qwen3.5 /
  3.6 trunks (`qwen3_5`, `qwen3_5_moe`): the caches roll back to the
  committed token (the recurrent layers rebuild their state from the
  verify's own tensors) and the corrected token leads the next step.
  DeepSeek-V4, whose caches already rolled back, drops its extra forward the
  same way.
* The GDN recurrence reads a mask broadcast across rows correctly (no
  serving path passed one).

### Chat

* `continue_final_message` continues the last assistant message instead of
  answering it: its content, or with none its reasoning, left open. The
  Messages API continues a final assistant message.
* `prompt_logprobs` returns the log-probability of the prompt's own last N
  tokens, from the prefill that serves the request. Refused (400) on a split
  model, with images, or for N not shorter than the prompt.

### Thinking

* Thinking: auto stops on a pipeline split when its probe's layer is on
  rank 0. A tensor split still serves it unstopped and says why.
* GLM-5.3-Flash's auto stop has a runaway gate: a stop that reads as one
  whose answer would keep deliberating waits for the next break, at most
  twice. Every check is in `usage.knurlogic.thinking.auto`.

### Memory

* The context window a server reports follows its launch: `/v1/models`,
  Ollama's show and the page's model list say the cap
  (`KNURLOGIC_CONTEXT_LENGTH`) or, with `KNURLOGIC_LONG_CONTEXT=yarn`, the
  trained window times the YaRN factor; and the room a fit or a preview
  reports is counted at the launch's KV precision in that window.
* The memory guard's measured step transients are saved per model (its
  weights, KV precision and rank) and read back at the next load, so a
  long prompt right after a reload is sized from what was measured instead
  of one warm-up sample carried in proportion (which halved the prefill
  chunk of a 153k-token re-read); the room a fit reports counts the
  prefill transient once one is saved.

### Page

* Load Model shows no Vision switch for a conversion without vision
  weights (it was shown greyed out, with the reason as its label).
* Clicking "Update available" now says "Command copied", so it is clear
  that the upgrade command went to the clipboard.
* A machine that stopped answering -- silent for longer than its peers wait
  before calling it gone, or one that was only ever discovered and never
  answered a status probe -- no longer shows a card on the memory page or
  appears as a machine you can launch on. A machine that only looks asleep
  (answered recently, now quiet) is still shown and offered, with a hint that
  it has not been heard from lately.
* The page's prompt-cache routes (list, save, drop, pin, park) accept the
  callers its load routes accept: loopback, Thunderbolt or a --peer
  address, and never a web page (Origin).

## 0.1.10

### Thinking

* `reasoning_effort: "auto"` (and "auto" as a model's Thinking setting)
  thinks at the template's top level and stops when a probe on the hidden
  state reads the answer as ready: at each paragraph break inside the
  thinking, the think block is closed once the probe's score reaches the
  model's threshold. Seven probes ship fitted (Qwen 27B, 35B, 397B and
  Qwen3.8 Flash, Gemma 26B, GLM-5.3, DeepSeek V4 Flash); any other base
  model fits its own on the server's idle time once its Thinking is set to
  auto.
* `reasoning_loop` (off unless asked): a block of lines repeated verbatim
  three times in the thinking gets a nudge written into it, streamed as
  reasoning; after `halt_after` nudges the next loop ends the thinking.
  `usage.knurlogic.thinking.loop` says what it did.

### Embeddings

* `POST /v1/embeddings` for Qwen3-Embedding. The embedder's buffer pool is
  bounded at 256 MiB (it grew from 0.64 to 3.21 GiB over 7,151 texts), and
  an idle embedder no longer blocks other loads on its Mac.

### Prompt cache

* A load restores nothing. A saved entry comes back when a request
  continues it, or when a client asks: `POST /v1/prompt-cache/restore
  {session}` reads back that session's longest entry. A 35B had sat at
  loaded for 36 s restoring 40 entries for a request that used none.
* `X-Cache-Keep: none`: a request leaves nothing behind but its system
  prompt's checkpoint, for batches of one-off prompts that would evict
  what is reused.

### Temperature

* An optional temperature limit (`KNURLOGIC_TEMP_LIMIT_C`, off unless set;
  Settings -> Knurlogic -> Temperature) pauses generation between steps
  while a machine's hottest sensor is at or over it, until it is 10 C
  cooler or 2 min pass. On a split each machine reads its own sensors.
* A machine at 80 C or more with no limit set shows a note under its
  thermal row.

### Streaming and tool calls

* While decoding writes no visible bytes (reasoning the client excludes, a
  tool call still being parsed), the stream sends a keepalive every 5 s,
  so a client's idle-read timeout no longer fires on a healthy request.
* When the request sent tools: a tool call whose tags reach the answer as
  text is parsed as a tool call, and so is one made inside a think block
  the model never closed, when the reply made neither an answer nor a
  call.

### Training through the model files

* A backward pass runs through Qwen3.8-Flash-Next (`qwen4_exp`), Gemma 4
  and DeepSeek-V4, for fitting and distilling quantized weights against
  the code that serves them: top-k expert indices (and Flash-Next's
  attention-indexer indices) carry no gradient, and DeepSeek's
  `ops_only()` runs its Metal kernels' plain mlx fallbacks, which can be
  differentiated. Serving is unchanged.

### Page

* An unload's `nodes` names its machine; an unload on this Mac takes the
  port as well as the target.
* A port's status rows belong to the process that answered: a model
  loading on a port an unloaded one used no longer shows as the old model.
* A Hugging Face snapshot is served by its repo id (a client naming the
  repo got a 404).

## 0.1.9

### Clusters: stopping and unloading

* Unloading an idle split job takes about 1 s (was 25.5 s: the follower
  waited out its grace and was killed). An unload begun from any Mac's
  page stops the whole job in order, followers first.
* A rank mid-step is never killed: it stays, shows Stuck and names the
  machine to restart, on its card and in `running.json`. A model server
  that does not leave by its stop ceiling is reported the same way.

### Clusters: liveness

* A job stops on evidence, never on a page's silence: a keepalive on the
  bell (30 s), and a watcher that closes the ring when a peer machine goes
  silent.
* A machine that dies while its job is still joining stops the job after
  30 s of silence (rank 0 waited 240 s).
* A peer page's error reply is no answer, never "no rank here" (a process
  exiting mid-read once stopped a healthy job).
* A redeployed page keeps the job its rank still runs.
* A stalled rank is its own kind: failed, naming the rank seen, never
  relaunched. A relaunch keeps its first placement and refuses, naming
  what a machine still holds, rather than placing smaller.

### Clusters: loading

* A rank's share counts what other ranks hold once (an 11 GiB share beside
  a 79 GiB rank was refused on a Mac with 29 GiB free).
* An unknown architecture, or a split that does not fit, is refused in one
  line and greys Launch. The Load panel starts blank.
* Pipeline: a race between a prefill's sends and the ring's per-chunk stop
  word, which wedged both ranks, is gone, and with it
  `KNURLOGIC_PIPELINE_OVERLAP`.

### Thinking levels keep the prompt cache

* Changing the thinking level between turns no longer re-reads the whole
  conversation. DeepSeek-V4, Qwen3.8, GLM-5.3 and Gemma 4 wrote their
  level before the system prompt, so a changed level was a full prefill
  (a 42k-token DeepSeek conversation: 0 cached, about 5 minutes); knurlogic
  now renders it after the conversation, measured not to change thinking
  or accuracy on each family (each family's templates/PROVENANCE.md).
* DeepSeek-V4-Flash-Vision-Exp lists its real levels in `/v1/models`
  (off / low / high / max); it listed none.

### Memory

* A finished request's prompt-cache entry holds only its own state. Each
  one held the whole batch's (a Qwen3.8-27B with 24 rows running: ~4.5 GiB
  an entry, its own share 0.2): a 13 GiB model reached 110 GiB, and a
  request finishing at the memory limit crashed the server's step.
* The memory guard counts mlx's buffer cache, which refills during a step:
  a server at its limit no longer runs past the working set.

### Prompt cache: forks

* A conversation forked from a worker keeps the worker's state at the fork:
  a request served from a keep-latest session's checkpoint takes it over,
  and a session's save writes its conversation checkpoint beside its
  newest entry. A reviewer sending a worker's first messages plus one is
  served them from cache, also after a reload (4565 of 5481 tokens; was
  only the system prompt, 3643).
* `/v1/messages` passes `chat_template_kwargs` to the template, as
  `/v1/chat/completions` does.

### Routing

* A model running on two Macs is two instances. The page's `/v1/models`
  lists each under `instances`; a request names one as `<id>@<machine>` or
  with `X-Knurlogic-Machine`; otherwise this Mac's copy, and a session
  stays on the copy that served it. Before, the page kept whichever server
  answered first, re-picked every 5 s, so a session's requests and its
  prompt cache flipped between Macs.

### Reliability

* Registries, folders, settings and prompt-cache pins and locations change
  their files in one locked step (without it, a test kept 307 of 1200
  concurrent updates). On a filesystem without locks (SMB) they write
  unlocked.

### Toward Linux and Windows (0.2.0)

* Groundwork, not yet supported: processes through psutil on every OS,
  machine readouts on Linux and Windows, peer discovery through Avahi on
  Linux, and one gated-delta home with a CUDA port (untested) and a
  bounded CPU path. The suite passed in a Linux container before this
  release's cluster changes (was 130 failures).

### Code

* mypy is clean (was 302 errors); quality ratchets for ruff hit counts and
  duplicate code; one home per concept across the package.
* The cluster's job code is split by what it does (preparing, starting,
  watching, stopping, the coordinator), and every package's docstring
  names each of its modules and its one job (a test holds it).

## 0.1.8

### Split loads: weight streaming

* A split rank whose copy of the model is on a network mount fetches its
  share from the page of a Mac that holds the files, over the cluster
  link, instead of reading the mount: 64 MiB pieces, 8 in flight, at most
  4 GiB waiting. Nothing is copied to the receiving Mac's disk. Measured
  from an M4 over Thunderbolt: 1.1-2.0 GiB/s, against 0.18-0.33 GiB/s
  reading the same shares over SMB (a 397B VQ-3.5bpw share: 84.4 GiB in
  78 s, was 451 s). A failed fetch falls back to the mount.
* Ranks reading remotely load first and the Mac holding the files reads
  its own share after, so the two never compete for its drive. The Load
  panel says "waiting its turn" and "loading from".
* The drafting head and the vision tower come over the link too (the
  397B's 5.4 GiB head and 0.85 GiB tower: about 5 s, were 129 s and
  149 s).
* What a model's own loader builds from file tensors (DeepSeek-V4's fused
  `wqkv_a` and `wkv_gate`) is built again on the rank from fetched
  inputs, with the model's own code: a DeepSeek-V4-Flash pipeline rank
  reads nothing from the mount (was 0.34 GiB of scattered reads, about
  19 s cold).
* Every model file is opened in one place (`engine/model/weight_files`),
  the trunk through knurlogic's copy of mlx-lm's `load_model`, pinned to
  the installed mlx-lm by a test. A new model family opens its files
  there (docs/design/new-model.md).
* The rank's log gives what came over the link, what was read from the
  files (bytes, largest arrays), and how long each took.

### Clusters

* A request for a model whose split job is still loading waits for it
  and queues, instead of a 404 in the seconds before rank 0 has a port.
* Unloading a split no longer crashes its follower rank: a follower whose
  rank 0 is gone logs one error and exits; rank 0 finishes an exchange in
  progress and logs its stop.

### Chat

* The page's reminder for DeepSeek-V4 gives the language first and no
  weekday ("en-US,2026-10-13"): a date, and above all a weekday, pulled
  its reasoning toward Chinese. "hello!", Chinese reasoning: Vision-Exp
  1% (0.1.7's "2026-10-12,Monday,en-US": 25-35%), the text build 5% (3%;
  71% with no reminder).
* A finished reply's last text and usage go out before its prompt cache
  is stored.

### Development

* The pre-push hook checks only what the remote does not have yet, so
  pushing a tag on a pushed commit no longer rechecks all of history.

## 0.1.7

### Prompt cache

* A model loaded at another quant of the same model (same architecture
  and tokenizer) continues from the sessions the other quant saved, when
  it has none of its own: after its own entries and its own converted KV
  widths, it borrows the other quant's, converting the KV width when it
  differs. The other quant's files are only read, never moved or
  deleted. Measured on Qwen3.6-35B quants, the next token's distribution
  differs from re-reading the prompt by mean KL 0.015-0.042, about half
  the gap between the quants. `usage.knurlogic.cache.borrowed_from` and
  the prompt-cache listing name the source. Setting
  `KNURLOGIC_PROMPT_CACHE_ANY_QUANT` (on by default; Settings ->
  Knurlogic -> Prompt cache).

### Presets

* A `benchmark` launch preset, beside default and lean, for reproducible
  runs: per-chip rounding off (the same rounding on every chip), MTP as
  set but drafting every step when on, a 2048-token prompt chunk
  whatever the room free at launch, and no prompt-cache reuse. KV bits
  stay as set. Any setting changed beside it still wins.
* `KNURLOGIC_PROMPT_CACHE_REUSE` (on by default; a launch setting): off,
  no request is served from a cached prefix and nothing saved is
  restored at load or read back. Saving is unchanged. The benchmark
  preset turns it off.

### Settings

* Per-chip rounding is the launch setting `KNURLOGIC_PER_CHIP_ROUNDING`,
  named as the page shows it. `on` (the default) lets each chip run its
  own fastest kernel; `off` rounds the same way on every chip, so a split
  across M3 and M4 Macs gives the same tokens as one across a single chip
  generation (+2-6% time on the 9-31-row quantized matmuls). Saved
  prompt-cache sessions still match.

### License

* knurlogic is now licensed under the GNU Affero General Public License,
  version 3 only (AGPL-3.0-only), with a commercial license available.
  0.1.6 and earlier stay Apache-2.0. Vendored third-party code keeps its
  own license (NOTICE).

### Page

* Load model says how much room a split leaves for context, as it does
  for one Mac: placed as Launch would place it, each Mac's free memory
  less its share and step margin, and the tokens the first Mac to fill
  allows. It follows the split and the MTP and vision switches; hover
  for each Mac's numbers.
* A load is called stalled only when its log is quiet and its memory has
  stopped growing for 3 minutes. A rank reading weights from a network
  share is silent for minutes while its memory climbs.
* A Mac whose part of a split is loaded reads "waiting" while the other
  Macs still load theirs, then "ready" when the model serves. It read
  "stalled" after 3 quiet minutes, and "loading" after the model served.
* The header's "2/2 nodes" badge shows only when the page or a Mac stops
  answering.

## 0.1.6

### Prompt cache

* Saved prompts no longer depend on how a model is split
  (docs/design/prompt-cache-shards.md, phase 1). An entry is a folder with
  one file per layer and an `entry.json` written last; any split reads the
  layers it holds, so a session saved on one Mac restores when the model
  runs as a pipeline over two, and the other way round, or with the layers
  cut differently. The key keeps what changes the numbers (artifact
  identity, KV bits, long-context rope, per-chip rounding, a cache format
  version) and drops the layout and knurlogic's version. On a pipeline each
  rank writes its own layers and rank 0 the drafting head's cache;
  `entry.json` appears only once every rank has written its part (a vote
  over the ranks' link), and a load restores only entries every rank can
  read whole.
* The cache now lives beside the models, in a visible `Prompt cache`
  folder with a README.txt (regenerable, safe to delete); on a shared drive
  every Mac uses the same folder. When that folder cannot be written, it
  falls back to `~/.cache/knurlogic/prompt-cache/`. The log says which;
  `GET /v1/prompt-cache` rows carry a `location`.
* Machines that do not share model storage each keep their own cache
  folder; a rank that lacks some files of a saved entry (saved under
  another split, or loaded on one machine) fetches them from the peer's
  page before the load's vote and before a read-back
  (prompt-cache-shards.md, phase 2). Pages serve
  `GET /v1/prompt-cache/entries` and `/v1/prompt-cache/piece` to peers
  only (the peer gate; names checked against their formats, files inside
  the cache folder only). Each piece is checked (size, header, arrays)
  before it is kept; a refused piece makes the entry a miss. A fetch
  slower than recomputing, at the measured rates, is skipped. Fetched
  files are ordinary cache files.
* Tensor splits save per head range (prompt-cache-shards.md, phase 3):
  each rank writes its share of each layer's cache as
  `L{layer}.h{a}-{b}.safetensors` (K/V by kv heads, deltanet state by key
  heads), a cache every rank holds whole once (rank 0). A reader takes
  whatever files cover its range (the whole layer cut, one slice, or
  slices joined), so an entry moves between one machine, a pipeline and
  a tensor split either way; a range nothing covers is a miss on every
  rank. Covered: qwen3_5, qwen3_5_moe, qwen4_exp, deepseek_v4. The cut
  per family is a table beside the tensor rules; a family without one
  keeps saving per split under tensor.
* Entries saved by 0.1.5, and earlier tensor entries, are still read
  under their own split; new saves use the new layout only.
* Saved sessions survive a change of KV bits. When a load or read-back
  finds fewer entries under its key than it wants, entries saved at
  another KV width (the key differing in `kv_bits` only) are converted:
  attention K/V quantized with the same call the 8-bit cache makes, or
  dequantized; recurrent state, windows, indexer keys and the drafting
  head's cache are carried as read. The converted entry is written under
  the loaded key and the old one deleted, so a session is on disk once;
  on a split every rank converts its own part and a vote commits it.
  New knurlogic-wide setting `KNURLOGIC_PROMPT_CACHE_CONVERT`: `down`
  (default, 16-bit to quantized), `both`, `off`, shown with the other
  prompt-cache settings in a new Settings -> Knurlogic -> Prompt cache
  section. `usage.knurlogic.cache.converted` = `{from_bits, to_bits}`;
  registry rows carry `kv_bits` (docs/design/prompt-cache-shards.md,
  "Conversion between KV widths").

### Engine

* Qwen's GatedDeltaNet layers (qwen3_5, qwen3_5_moe, qwen4_exp) run the
  elementwise work around the recurrent scan under `mx.compile`: the conv +
  silu + q/k/v split + q/k norm before it and the gated output norm after
  it (vendored edit 9). The logits are bit-for-bit the uncompiled path's on
  the tiny test models, single machine and tensor / pipeline splits.
  Measured on a VQ Qwen3.6-35B-A3B: decode +5.4% (70.3 -> 74.2 tok/s). On
  qwen4_exp it measured ~9% slower, so that architecture keeps the plain
  path unless `KNURLOGIC_GDN_COMPILE=on`; `off` turns it off everywhere.

### Page

* A launch card whose server is gone -- unloaded or exited before it was
  ready -- no longer reads STARTING forever: a card the page picked up from
  another client's load leaves, and one launched from the page says why.

## 0.1.5

Prompt cache management, a reorganized library with user and builder
documentation, role-based placement for agents, and fixes.

### Prompt cache

* The prompt cache can be kept on disk (docs/design/prompt-cache-disk.md,
  docs/guide/prompt-cache.md). Nothing is saved unless a client asks: an
  unload, a model switch or a stop saves nothing. Saved entries live in
  `~/.cache/knurlogic/prompt-cache/<key>/` (XDG_CACHE_HOME honoured), one
  safetensors file per entry, written atomically, and are read back into the
  in-memory cache when the same model loads again, before the warm-up. The
  key is the artifact's identity (weights, quant, shipped model.py) plus the
  KV bits, the drafting head, long-context rope, per-chip rounding and, on a
  split, the rank, world and layer runs; another key is a miss, never a load.
  On a split model every rank saves and restores its own part, and restores
  only when every rank holds the same entries. Kept until a total budget
  (least recently used first) or an idle TTL removes them:
  `KNURLOGIC_PROMPT_CACHE_DISK` (on), `KNURLOGIC_PROMPT_CACHE_DISK_GB`
  (default 20% of the disk's free space plus what the cache holds, at most
  64 GiB), `KNURLOGIC_PROMPT_CACHE_TTL_H` (24). A corrupt or mismatched file
  is deleted and is a miss.
* Entries belong to the client's session (`X-Client-Session`). Loopback-only
  endpoints, also forwarded by the page to the Mac that runs the model:
  `POST /v1/prompt-cache/save` (one session's newest entry, or every owned
  entry), `/park` (save, then free the session's memory; its next request
  reads it back from disk), `/pin` (never deleted by the budget or TTL),
  `/drop` (a session, or the entries no session owns, optionally only those
  older than `older_than_s`), and `GET /v1/prompt-cache` (every entry, in
  memory and on disk). `X-Cache-Retain: pin` pins from a request;
  `X-Cache-Keep: latest` keeps only a session's newest step, with one shared
  copy of each system-prompt checkpoint. A save skips an entry that is
  quicker to recompute than to read back. All of this works on split models.
* `usage.knurlogic.cache.diverged` {entry_tokens, at, hit, prompt_text,
  entry_text}: where a session's prompt left its own cached entry, so a
  client can see what it rendered differently.
* `usage.knurlogic.cache.disk` {tokens, read_ms}: the cached tokens that
  came from an entry restored from disk, and its read time -- so a client
  tells a disk hit (disk.tokens > 0), a memory hit (used > 0, disk 0) and
  a cold prefill (used 0) apart. The ledger records it as `disk_tokens`
  (a column added to an existing ledger).
### Telemetry, API and models

* The telemetry contract (docs/design/telemetry.md, `telemetry: 1`),
  server side. Every inference request -- chat/completions, completions,
  /v1/messages, /v1/responses, Ollama -- gets a ULID, answered as
  `X-Request-Id` (on errors too) and as `usage.knurlogic.request_id` in
  the final usage of every API, streamed or not, beside
  `usage.knurlogic.timing` {queue_ms, prefill_ms, decode_ms, prefill_tps,
  decode_tps}. The `X-Client`, `X-Client-Session`, `X-Client-Run` and
  `X-Client-Role` headers are stored opaquely with the request, cut to
  128 bytes (Role: 32), never refused. A client's own X-Request-Id
  (1..128 printable ASCII) is echoed exactly and is the request's id
  (ledger row, `usage.knurlogic.request_id`); only without one does the
  server mint the ULID. The page's router passes it through.
* `tool_choice` is honoured on chat/completions, /v1/messages ({type:
  auto|any|tool|none}) and /v1/responses (Ollama has none): `"none"`
  returns no tool calls, streamed or not -- the tools stay in the prompt,
  so its prefix and the prompt cache match the turns that offer them, and
  a call the model makes anyway is dropped. `"required"`/`any` and a named
  tool are passed to a chat template that reads `tool_choice`; they are
  not enforced. A malformed `tool_choice` is a 400. /v1/responses echoes
  the request's `tool_choice`.
* The request ledger (docs/design/fleet.md): one row per request -- labels,
  model, api, token counts, timing, outcome (stop / length / tool_calls /
  error / cancelled), HTTP status; never text -- in
  `KNURLOGIC_HOME/ledger.db` (~/.knurlogic), kept 30 days or 256 MiB,
  whichever first (`KNURLOGIC_LEDGER_DAYS`, `KNURLOGIC_LEDGER_MIB`).
  `GET /v1/usage?group=session|run|client|role|model|api|key&since=&until=`
  sums it, from this machine (loopback) only.
* Streams carry `event: knurlogic.progress` ({request_id, phase
  queue|prefill, done, total, tps, queue.ahead}) beside the keepalive
  comment: always on /v1/messages (the Anthropic SDK skips event names it
  does not know), on OpenAI chat/completions and /v1/responses only for a
  client that sends `X-Client` (the OpenAI SDK would hand the event on as
  a chunk). A queued stream gets a `queue` event every second.
* `GET /v1/models` advertises `knurlogic.telemetry: 1`.
* `usage.knurlogic.timing.spans_s`: each request's wall time, partitioned
  -- HTTP build, queue, tokenize, memory admission, prompt-cache lookup,
  and the gap / forward / host time of its prefill and decode steps -- with
  `spans_whole_s` and `spans_unaccounted_s` beside it. The buckets sum to
  the whole by construction, so a served prefill slower than a plain
  forward of the same model now names where the time went. Host clocks
  only; `KNURLOGIC_TIMING_SPANS=off` turns it off (docs/design/server.md).
* A split model (pipeline or tensor) stops a prefill when its client goes
  away, at the next chunk on every Mac together, instead of running the
  whole prompt to its end: a 339k-token prompt kept two Macs busy for half
  an hour after its client stopped.
* A per-model "Thinking default" setting: the thinking level a request
  that names none is served at, offered as the model's own level names
  (GLM: off, low, high, max); unset keeps the template's own default. For a
  client that sends no reasoning_effort, or whose control is broken --
  GLM-5.3's own default is max, and long conversations thought for hours
  without answering. A request that names a level still wins; live, so a
  change applies to the next request.
* GLM-5.3: a long prompt's prefill attends in the MLA latent over only the
  tokens the sparse indexer picked, instead of expanding every cached token
  into per-head K/V and masking it away: prefill memory no longer grows
  with the context (a 334k-token prompt had shrunk the chunk to 256 and was
  still killed at 98% on a 96 GB M3 Ultra). Same logits as before to
  rounding. Measured on one layer at GLM-5.3-Flash's shapes (M3 Ultra,
  chunk 2048): 131k tokens 0.47 s and 8.1 GiB against 2.72 s and 42 GiB;
  32k 0.30 s / 7.4 GiB against 0.67 s / 11.4 GiB.
  tools/bench_glm5_sparse_prefill.py measures your Mac. The memory guard
  reads a GLM prefill chunk as spanning what it reads (min(context, 2048)
  + context / 72), not the whole context: one warm-up sample no longer
  refuses a 339k-token prompt "even prefilled 128 tokens at a time".

### Placement, tools and fixes

* MCP `load` takes role words in `machines`, so an agent needs no machine
  names: `"here"` (this Mac), `"peers"` (every other Mac answering this
  page), `"all"`, and `"fit"` (this Mac if the model fits, else the
  smallest set of answering Macs it fits on, placed as the page's Launch
  places it). Several machines default to a pipeline split.
* Tool calls: when a model's call omits a `</parameter>`, writes its
  arguments as JSON, or writes a bare value with no `<parameter=...>`
  opener, the arguments are read back from the call's text instead of
  arriving empty (mlx-lm's qwen3_coder parser drops them silently). A call
  that still has none while its tool requires some is logged with the text.
* Unload stops a knurlogic server the page did not start (from a shell or
  another agent), found by its port, so a failed card can be cleared.
* A folded request header no longer puts a line break into a session label.
* The page: the free-memory line reflects the picked machine and the MTP
  and vision switches; a stopping server shows as "stopping"; pipeline is
  the default split.

### Library and documentation

* The library is reorganized so each feature has one home: the prompt cache
  (`engine/prompt_cache/`), settings (`tuning/`), memory
  (`engine/runtime/memory_guard.py`, `machine/memory/`), model splitting
  (`engine/split/`), the MCP server (`interfaces/mcp/`) and the page server
  (`interfaces/page/`, one module per concern). `engine/serve/` is now
  `engine/model/`. Every package's `__init__` maps its files.
* A user guide (`docs/guide/`) and a builder guide (`docs/builders/`).
* A test, the pre-push hook and the release workflow refuse home
  directories, non-example volume paths and private-network addresses in
  tracked files; tests and docs use placeholders and environment variables
  (real-model tests name the variable they need when they skip).
* The `dev` extra installs pytest-xdist; `pytest -n 8 tests` runs the suite.

## 0.1.4

Long generations hold up; `knurlogic` starts the page.
* A long prefill says how far it is: rank 0 logs `prefill <uid>: <done>/<total> tokens, chunk <c>, <tok/s>` every 8 chunks or 10 s, and every chunk's progress goes to the client as a keepalive, so a client that hung up mid-prefill is noticed. On a single Mac the prefill then stops at the next chunk; on a ring (tensor or pipeline) it runs to the end of that step, where the row is dropped -- every rank must run the same forwards.
* When macOS has compressed or swapped more than 1 GiB of the server's own memory (pressure from other processes: 2026-10-05 a 98 s prefill ran 17+ min), rank 0 logs one warning, its instance card and /v1/residency say so, and new requests get the insufficient_memory 503 until it is paged back in; running requests go on.
* A long prompt no longer leaves a reserve behind it: the memory margin is the transient predicted for the step about to run (that prompt's context and prefill chunk, read off the measured line), not the largest ever seen -- after one 59k-token GLM-5.3-Flash prefill every request was refused with 30-60 GiB unused; and a prompt whose step would not fit at the launch chunk is prefilled at a smaller one (halving to 128, the same chunk on every rank of a ring) instead of refused.
* A prompt refused for memory logs, and returns in its 503 (`error.memory`), every term of the limit per rank (working set, others and their readings, margin and the transients behind it, active, cache, peers' over-limit, room, need); a loaded server that could not admit a 1k-token prompt says why in /v1/models `status` and on its instance card instead of "ready".
* A peer page that is slow to answer no longer stops a cluster job whose ranks run: a job stops only when a rank dies, the ring fails, or the peer machine stops accepting connections at all; the liveness status, /loaded.json and /models.json refresh off the request (a stalling SMB model share or a busy rank 0 held them past the peers' timeouts), and a peer that gives up mid-answer prints no traceback.
* The page reads model folders only when you act -- opening the model picker (this Mac's and the picked peers'), launching, a download finishing, or a CLI/MCP call -- never on a timer: /models.json answers from its last read unless asked with `rescan=1`, a load rescans once only for a model the last read lacked, and the load indicator and server phases take a model's size from its launch record instead of reading its shards on every poll.
- Load panel: switching MTP off hides Dynamic MTP (and an artifact without a drafting head or vision tower hides those rows): the rows' flex display kept every one of them on screen.
- Chat: scrolling up while a reply streams keeps the view where you are; it follows the reply again once you scroll back to the bottom.
Starting knurlogic is one word: `knurlogic` on each Mac.

* `knurlogic` with no command starts the page and says where to open it;
  `--open` opens it in the browser (never over SSH). `knurlogic help` lists
  the commands.
* GLM no longer fails after ~40 minutes of one generation with
  `[metal::malloc] Resource limit (499000) exceeded`: two cache fields no
  forward reads (the MLA latent's zero-width V and its offset) grew a lazy
  graph every step, each link holding a GPU buffer, until Metal's cap on
  live buffers. They are evaluated every step now, drafting or not, on
  every rank.
* DeepSeek-V4's compressed pools grow in place, 256 rows at a time, instead
  of being copied whole every few tokens: long generations no longer slow
  down as the context grows or fill mlx's buffer cache until the machine
  stutters and the job is torn down.
* The page answers on the Thunderbolt link(s) and 127.0.0.1 by default
  (what `--host cluster` did), and never on Wi-Fi or Ethernet. A Mac with no
  Thunderbolt link starts the same way and answers on 127.0.0.1.
  `--host 127.0.0.1` keeps it to this Mac.
* Model folders are remembered per Mac: `knurlogic models add <folder>`,
  `knurlogic models remove <folder>`, `knurlogic models folders`, and the
  MCP tool `model_folders`. A folder on a drive that is not mounted is
  skipped until it is back.
* A Mac started with `EXO_MODELS_DIRS`, `EXO_MODELS_READ_ONLY_DIRS` or
  `KNURLOGIC_MODELS` remembers those folders on its first start (while none
  are saved), so the variable is not needed after that.
* The chat takes PDF attachments: the text of every page, and with a vision
  model the first 8 pages as images too (pdf.js 5.7.284 ships with the page).

## 0.1.3

DeepSeek-V4-Flash-Vision-Exp with images, its thinking levels and DSpark
drafting; every model held to its maker's reference; GLM-5.3 images.

* A model that ends its thinking with `</thinking>` instead of `</think>`
  (seen on Qwen3.6) now has the block closed the same way: the text after it
  is the reply and its tool calls are parsed, streamed or not; before,
  everything came back as reasoning with no content and no tool calls.
* DeepSeek-V4-Flash-Vision-Exp: images (one or several per message, kept
  in the prompt cache), its four thinking levels (off, low, high, max), tool
  calls, and DSpark drafting (5 tokens per step), on one Mac or a split,
  pipeline or tensor; images work on both splits (a request with an image
  runs undrafted).
  Needs an artifact that carries its tower; a conversion without its
  vision weights loads as the text model (the page grays its Vision switch:
  "this conversion has no vision weights", and images are refused), and
  one with only part of them is refused.
* A drafting request that ends partway through a step stores only the
  tokens it returned, so the next turn reuses its cache exactly.
* Runs on mlx 0.32.3 and mlx-lm 0.32.0 (was 0.31.2 / 0.31.3), so it
  computes what current mlx computes. Logits move by float rounding
  (mlx 0.32's kernels); greedy tokens on the test models are unchanged.
* Python 3.11 or newer (mlx-lm 0.32 needs it).
* The page shows "Update available" beside Settings when PyPI has a newer
  knurlogic (the version in its tooltip); clicking it copies `pip install -U knurlogic`. Asked once per
  page start; `--offline` skips it.

Models compute what their makers' references compute

Every vendored architecture was checked against its maker's reference
code on small test models; each now matches it to about 1e-5. Outputs of
every model below change, for the better.
* DeepSeek-V4 (Flash and Vision-Exp): the shared expert's SwiGLU clamp at
  10; the FP8 / FP4 rounding DeepSeek's inference applies to the attention
  cache, the compressor, the indexer and every quantized linear's input;
  the MoE's routing weights and sums in float32. And in bf16, the dtype
  it serves in: the router's scores, the logits (also the drafting
  heads') and the compressor's pooling in float32, every norm rounded
  once, the per-head query norm in bf16 as DeepSeek's.
* Qwen3.8-Flash-Next: its n-gram embedding hashes with seed 1234, the
  reference's (it used 0, so every token read the wrong rows; about 3%
  lower perplexity now), and it now takes the multipliers the checkpoint
  stores rather than rebuilding them.
* Qwen3.5 / 3.6 / 3.8: the linear-attention q/k normalization epsilon
  (it was 128 times too large).
* GLM-5.3: the SwiGLU clamp at 10 in every MLP, router logits in float32,
  two norm epsilons, and the indexer's scores in float32.
* Gemma 4: an image's bidirectional attention applies on the sliding
  layers only, and only for the models that use it (26B-A4B, 31B).

GLM-5.3
* Images work: they were silently ignored (the image rows never reached
  the model, one Mac or split), their patches are laid out as the model
  expects (one circle read as two ovals before), and an image is sized as
  GLM's own processor sizes it (aspect kept, 16 to 8000 tokens), framed
  by <|begin_of_image|> / <|end_of_image|> as its template frames it.
* The MTP draft head computes its layer as the model does (the SwiGLU
  clamp and float32 router): drafts closer to the model's own tokens.
* Its attention cache stores the compressed latent once (it was kept
  twice): 16918 bytes a token instead of 28182 in bf16, so a longer
  context fits.

Qwen3.8-Flash-Next
* With thinking off it samples with the set Qwen publishes for that mode
  (temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5), as
  Qwen3.5 / 3.6 already did.

DeepSeek-V4
* DSpark drafting is faster: no second forward to roll back a step, and it
  verifies only as many drafts as are likely to stand (from the head's own
  confidence). About a third faster than plain decoding (about 25 against
  18.6 tok/s, sampled, on one two-Mac split).
* A short prompt (under the 128-token window) beside other requests no
  longer fails its admission.
* A tensor split that would cut one of the model's 128-wide rounding
  blocks is refused, with the reason.

Clusters
* A tool call (any request ending partway through a drafting step) on a
  tensor split no longer desynchronizes the machines.
* A split's own per-request seed no longer forces drafting on, or the
  widest verify, whatever the measured cost.
* A job that failed after relaunching shows as one card, not one per
  attempt; its x (and the MCP's unload, by the id its load answered)
  clears it on every Mac.
* When the link between the machines fails mid-request (an RDMA send or
  receive error, the ranks out of step), the first Mac answers what is in
  flight and restarts the job instead of staying up answering errors.
* The Macs of a split line up over the network before the steps where one
  can lag behind (joining, after the load, waking from idle), so a slower
  Mac no longer loses the faster one's first RDMA message.

Drafting
* KNURLOGIC_MTP_VERIFY set to anything but a whole number is refused when
  the server starts, instead of being ignored.

MCP
* fit, settings and drafting take a model name as load does; an unknown
  name is a refusal, not an error.

Known issue
* On an RDMA (jaccl) split, a rank that dies in the middle of a step can
  leave the other Mac's GPU waiting in that step until it restarts: mlx
  0.32.3's jaccl has no timeout. A normal unload is unaffected.

## 0.1.2

DeepSeek-V4-Flash in full, MTP on a tensor split, and a cluster that stops
cleanly.

DeepSeek-V4-Flash
* Tool calls work: a release that ships a copy of knurlogic's DeepSeek
  template now gets the DSML tool-call parser (on 0.1.1 the calls came back
  as text, so agent harnesses could not use it). A reply that is only a
  tool call carries no blank text part. A DeepSeek-V4 shipped with no chat
  template at all gets knurlogic's instead of refusing chat.
* MTP drafting with its head beside the weights, exact (mxfp4) or VQ
  experts: about 1.4x faster decode on one Mac at ~0.95 acceptance.
* Tensor split across machines (2 or 4), with or without MTP.
* Thinking levels are DeepSeek's own: off, high, max (the official Think
  Max prompt).
* It reasons in the user's language: the chat page sends the date and
  browser language as DeepSeek's own reminder message.

Clusters
* Stopping a cluster job no longer leaves the GPUs reading 100% until a
  reboot -- while it generated, holding the job's memory too: rank 0 stops
  the ring between steps, and a load cancelled mid-read stops between
  batches, so every machine exits cleanly (unload, cancel and warm-up,
  tensor and pipeline).
* MTP drafting on a tensor split (the 397B VQ-2.4 runs ~37-40 tok/s on two
  Macs over RDMA). Flash-Next (qwen4_exp) splits tensor too.
* Tensor is offered from the model's own weight shapes, one rule table for
  the picker and the loader, and greys out (with the reason) when a
  machine cannot hold its share.
* The MTP head counts toward rank 0's share only when MTP is on.
* A cluster load's % measures each machine against its own share; the
  card shows warming up and stalled (naming the machine).
* `load(draft=false)` works on a cluster.
* A rank whose prompt processing fails ends the job with the reason
  instead of leaving the other machines waiting.

Requests
* A seeded request reproduces with MTP on.
* Thinking off uses the maker's thinking-off sampling (Qwen3.5).

Page
* The page fills the window however wide (zoomed out too): chats on the
  left edge, the model panel on the right, the chat bar at the bottom, and
  the machines across the middle.
* Split and link choices grey out while a launch is in flight.
* Instance cards show MTP when drafting, the load % in teal, one card per
  exo instance, and the GiB of every machine in a cluster job.
* The picker remembers each model's split answers across restarts and
  re-reads the other machines' model lists when it opens.

For tools
* `knurlogic.engine.register.register()` / `unregister()` are public API.

## 0.1.1

Bug fixes from the first day of real use, and simpler launch decisions.

Launching
* A launch either fits or is refused with the numbers (weights, MTP head,
  vision, margin, budget). When turning MTP off would make it fit, the page
  offers "Turn MTP off and launch"; an agent is told to retry with
  `draft=false`.
* Vision can be turned off at launch, like MTP, and the page shows what
  each costs (e.g. "MTP 6.1 GiB", "Vision 1.5 GiB"). Off frees that memory
  for headroom and a wider prompt chunk; an image sent to it is refused
  with a clear message.
* A model is found by its own folder in each store instead of a scan of
  every store: launching on a Mac whose models are on a network share went
  from about a minute to seconds.
* The model picker lists models in under a second after the page starts
  (was up to 40 s): each model's identity is remembered on disk and only
  recomputed when its files change.
* Unloading waits for the server to exit, and a launch re-reads every
  machine's memory first, so a load right after an unload is no longer
  refused for memory still being freed.
* A model reads "ready" only once its weights are in memory, and
  `/v1/models` carries `status: "loading"` until then, so a client timing
  its first request no longer times the load.

Speed
* Prompts are processed in the widest chunk the model's memory reserve
  allows (was often 512): prefill up to ~2x faster on large models, on one
  Mac and across a cluster (a cluster uses the smallest rank's chunk).
* Responses report the prompt chunk and how many prompt tokens came from
  the cache versus were computed (`usage.knurlogic.timing`).

Clusters
* A pipeline follower that sat idle no longer reads as over its memory
  limit and refuses every prompt.
* With one Thunderbolt cable, a cluster launch with no link chosen uses
  TCP over it; with several, it names them and asks.
* A cluster launch shows one card, even when the Macs hold the model under
  different folder names, and every Mac loads the folder that was picked.
* Each rank prints which runtime it runs (stock mlx-lm and its version, or
  the model's own `model.py`).

Memory display
* "Used" counts what macOS really cannot hand out (inactive anonymous
  pages are not free); swap is shown when present.
* The legend's catch-all row is "other".
* The memory map refreshes every 3 s around loads and requests.

Page
* A model answering a request shows a turning gear on its card.
* The memory diagram fits narrow windows and browser zoom without
  crushing; the context counter resets on a new chat.

## 0.1.0

First public release (alpha).

* `knurlogic ui` shows a gear in the macOS menu bar (models loaded, Open,
  Quit); `--no-menubar` opts out, and it is skipped without a GUI session.
* `knurlogic serve`: an OpenAI-compatible server (`/v1/chat/completions`,
  `/v1/completions`, `/v1/models`) with an Anthropic Messages endpoint
  (`/v1/messages`) for Claude Code and similar harnesses, the OpenAI
  Responses API (`/v1/responses`), and the Ollama API (`/api/chat`,
  `/api/generate`, `/api/tags`, `/api/show`, `/api/version`; set
  `OLLAMA_HOST=http://127.0.0.1:8080`).
* Settings resolved from each model's `config.json` and the memory
  available, with launch bundles (`--tune`) and per-setting overrides.
* `doctor`, `models`, `loaded`, `deps`, `smoke`: whether a model fits and
  will run, what is on disk, what is in memory in every runtime, and which
  build of the stack is installed.
* The page (`knurlogic ui`): models, memory, chat with images, settings,
  launch and stop.
* An MCP server (`knurlogic mcp`) for agents: `models`, `fit`, `settings`,
  `drafting`, `ready`, `load`, `state`, `unload`, `deps`.
* Model families: Qwen 3.5/3.6/3.8, Gemma 4, GLM-5, DeepSeek-V4, with
  vendored, pinned architectures; VQ-quantized models, each running the
  `model.py` it ships (knurlogic carries no VQ runtime of its own; a VQ
  model without one is refused and should be re-downloaded).
* An "update" tag in the model picker when the Hugging Face copy of a
  downloaded model has a newer revision; clicking it opens the download
  dialog. Checked once per page start; `knurlogic ui --offline` or
  `HF_HUB_OFFLINE=1` skips it.
* Multi-token-prediction drafting for models that ship a head; images for
  Qwen, Gemma 4 and GLM-5; 8-bit KV cache; YaRN long context for Qwen;
  context compaction.
* Clusters of 2 to 16 Macs: one model split by tensor or pipeline over
  Thunderbolt (TCP, or RDMA; RDMA beyond two Macs is experimental), with
  Bonjour discovery and `--host cluster`. Macs on Ethernet or Wi-Fi join
  only when named with `--peer` on each side. A versioned control protocol
  between machines: a Mac on an older knurlogic is named and refused, a
  restarted or lost machine stops the job, and launches are refused before
  loading when any Mac lacks the free memory for its share.
* Launch presets are `default` and `lean` (`--tune`, the page, the MCP);
  `fast` and `stable` name `default`, `safe` names `lean`. The Knurlogic
  settings tab has a row for each thing a preset sets, so a custom set is
  the preset plus the rows that differ; per-chip rounding is its own
  setting.
* A load that would be refused is refused before anything starts, from the
  page, the MCP and a cluster job, in the page's words. `serve` exits 78
  with a `REFUSING:` line and is never relaunched; a missing module is a
  refusal too.
* A context past a model's native window turns on YaRN where the family
  has it, and is lowered to what the model reaches otherwise.
* One cache limit, `KNURLOGIC_CACHE_LIMIT_GB`, mirrored to the VQ runtime's
  names. The page offers KV bf16 and 8-bit; 6 and 4 are `--set`.
* An omitted `max_tokens` on `/v1/chat/completions` and `/v1/completions`
  is the rest of the context window (it was 512); the page's chat sends no
  sampling settings.
* Hugging Face in the picker: search MLX models, see whether one runs here,
  download it, and manage downloads in the Downloads overlay (stop, resume,
  delete).
* A model's identity includes the `*.py` files it ships: identical copies
  are one model, and a local copy that differs from a shared one yields to
  the shared one, with an alert.
* The settings page is redesigned; models that are loading, preparing or
  failed have their own cards.

### Renamed settings

* `VQLAB_CACHE_LIMIT_GB` is now `VQ_CACHE_LIMIT_GB`, matching the VQ
  runtime. The old name is still accepted from saved settings and `--set`,
  and is still set for models whose bundled runtime reads only it; it will
  be removed in a later release.
* `VQLAB_PREFILL_CHUNK` is now `KNURLOGIC_PREFILL_CHUNK`. The old name is
  still accepted from saved settings and `--set`; it will be removed in a
  later release.
