# families/mistral5/templates provenance

## mistral5.jinja

- source: `CHAT_TEMPLATE` in `mlx_vlm/models/mistral5/processing_mistral5.py`,
  [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) at
  07500b6f9e8e92fd72880dcedec1ddaf5d2a2d92 (MIT, Copyright (c) 2025 Prince
  Canuma). The maker ships no template: its own encoder is mistral-common.
- **not proven against the maker's encoder.** No golden from mistral-common
  exists yet; the format below is upstream's reading of it.
- what the release itself says (`tekken.json`): the control tokens exist
  under these names; version v15; `model_settings_builder.reasoning_effort`
  takes low, high, max and defaults to high. It also lists a `json_schema`
  setting, which nothing here writes.

The format, in order: `<s>`, `[SYSTEM_PROMPT]..[/SYSTEM_PROMPT]`,
`[AVAILABLE_TOOLS]..[/AVAILABLE_TOOLS]`,
`[MODEL_SETTINGS]{"reasoning_effort": ".."}[/MODEL_SETTINGS]`, then the turns:
`[INST]..[/INST]`; `[THINK]..[/THINK]`, the answer and
`[TOOL_CALLS]name[ARGS]{..}` per call, then `</s>`;
`[TOOL_RESULTS]..[/TOOL_RESULTS]`. There is no generation prompt: the model
opens `[THINK]` itself.

### Changes from upstream

- `reasoning_content` (what clients send back) is written as the turn's
  `[THINK]..[/THINK]`, and so is reasoning kept inline at the start of the
  content. Upstream reads only `thinking` content parts.
- A system message later in the conversation is written in place. Upstream
  refuses it. A guess at the maker's encoder.
- A content part of an unknown type is refused, not dropped.
- `literal` also marks a `[` that ends a text, so two text parts cannot make
  a control token together. In a message's text `[IMG]` is left alone: it
  is what vision puts there for an image (a client's own `[IMG]` is spelled
  apart before the template sees it: engine/runtime/prompt.neutralize).

### Where the level is written

The settings come before the first turn, the maker's place. knurlogic moves
other makers' level text after the conversation to keep the prompt cache;
this one is not moved: `[MODEL_SETTINGS]` is a control token and no other
position has been tried on the weights. The cost: a changed level re-reads
the whole prompt (the system checkpoint ends after the settings).

## parse_mistral (`../chat_template.py`)

knurlogic's own reader of `name[ARGS]{json}`. mlx-lm's
`tool_parsers/mistral.py` drops every call when the last is cut short, and
reads a dotted name (`srv.tool`) as its last part.
