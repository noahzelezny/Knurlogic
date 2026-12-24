"""Mistral 5's tool-call dialect: `[TOOL_CALLS]name[ARGS]{json}`, once per
call, with no end marker (the turn's end closes the last one). The manifest's
`chat_templates` names PARSER.

The reader is not mlx-lm's (`tool_parsers/mistral.py`): that one drops every
call of a reply when the last is cut short, and reads `srv.tool` as `tool`.
"""
from __future__ import annotations

import json
import logging
import re

logger = logging.getLogger(__name__)

#: `name[ARGS]`, ending where the arguments start. A name is whatever stands
#: between the call before it (or its marker) and [ARGS].
_HEADER = re.compile(r"([^\s\[\]{}\"]+)\s*\[ARGS\]\s*")


def parse_mistral(text: str, _tools=None):
    """The call or calls in `text` (what follows the first [TOOL_CALLS]).
    Reading stops at arguments that are not whole JSON, and the calls before
    them are kept: past that point an `[ARGS]` may be text inside the broken
    call's own arguments. ValueError when no call is whole."""
    decoder = json.JSONDecoder()
    calls: list[dict] = []
    pos = 0
    while header := _HEADER.search(text, pos):
        try:
            arguments, pos = decoder.raw_decode(text, header.end())
        except json.JSONDecodeError:
            if calls:
                logger.warning("tool call %r was cut short; the %d before it "
                               "kept", header[1], len(calls))
            break
        calls.append({"name": header[1], "arguments": arguments})
    if not calls:
        raise ValueError(f"no whole tool call in: {text}")
    return calls[0] if len(calls) == 1 else calls


#: (tool block start, end, parser(text, tools)), as engine/templates
#: installs it on a tokenizer
PARSER = ("[TOOL_CALLS]", "", parse_mistral)
