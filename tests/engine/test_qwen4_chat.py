"""Qwen4-35B-A3B's chat as knurlogic serves it, held to the maker's own
encoder -- encoding_qwen4.py, vendored unchanged in
tests/support/fixtures_qwen4/ (Apache-2.0). The release ships its Jinja
template "for backward compatibility only"; the encoder is the reference.

Chat: the maker's template (tests/support/qwen4_template), as
templates.override serves it, rendered through prompt.tokenize behind
mlx-lm's enable_thinking injection, is byte-equal to the encoder on system,
multi-turn, reasoning, tools, parallel calls with out-of-order results,
text parts and an image, at every ladder level (each level's native name
handed to the encoder as its reasoning_effort). Tool calls: the encoder's
call markup parses back through mlx-lm's qwen3_coder parser (the one the
template infers) to the arguments the encoder's own parser reads, and
reaches the OpenAI, Anthropic and Ollama shapes. No model."""
import copy
import json
import sys
from pathlib import Path

import pytest

SUPPORT = Path(__file__).resolve().parents[1] / "support"
sys.path.insert(0, str(SUPPORT / "fixtures_qwen4"))
sys.path.insert(0, str(SUPPORT))
pytest.importorskip("transformers.utils.chat_template_utils")

import encoding_qwen4 as maker
from agent_conversation import render

from knurlogic.engine import families, templates
from knurlogic.engine.model import thinking as T
from knurlogic.engine.runtime import prompt as P
from knurlogic.engine.runtime import tool_calls
from knurlogic.engine.vision import request as vreq

MAKER = (SUPPORT / "qwen4_template" / "chat_template.jinja").read_text(
    encoding="utf-8")
SPEC = families.build_maps()["thinking"]["qwen4_effort"]
IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
ENCODER = maker.Qwen4ChatEncoder(None)   # strings only: no tokenizer needed

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a city.",
    "parameters": {"type": "object", "required": ["city"], "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"},
        "units": {"type": "object"}}}}}]


def _call(cid, **args):
    return {"id": cid, "type": "function", "function": {
        "name": "get_weather", "arguments": json.dumps(args)}}


CONVERSATIONS = {
    "user": ([{"role": "user", "content": "Hi"}], None),
    "system": ([{"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi"}], None),
    "multi_turn_reasoning": ([
        {"role": "system", "content": "S"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": " b \n", "reasoning_content": " r "},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "d"},
        {"role": "user", "content": "e"}], None),
    "tools_no_system": ([{"role": "user", "content": "weather?"}], TOOLS),
    "parallel_calls_results_out_of_order": ([
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Paris and Tokyo?"},
        {"role": "assistant", "content": "Checking.",
         "reasoning_content": "two calls",
         "tool_calls": [_call("c1", city="Paris", days=2,
                              units={"t": "C"}),
                        _call("c2", city="東京")]},
        {"role": "tool", "tool_call_id": "c2", "content": "rain"},
        {"role": "tool", "tool_call_id": "c1", "content": "sun"}], TOOLS),
    "call_without_content": ([
        {"role": "user", "content": "Paris?"},
        {"role": "assistant", "content": None,
         "tool_calls": [_call("c1", city="Paris")]},
        {"role": "tool", "tool_call_id": "c1", "content": "sun"},
        {"role": "assistant", "content": "Sunny."},
        {"role": "user", "content": "thanks"}], TOOLS),
    "text_parts": ([{"role": "user", "content": [
        {"type": "text", "text": "a "}, {"type": "text", "text": "b"}]}],
        None),
    "image": ([{"role": "user", "content": [
        {"type": "text", "text": "What is"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}},
        {"type": "text", "text": " this?"}]}], None),
}


class _Wrapped:
    """What prompt.tokenize renders through: mlx-lm's TokenizerWrapper,
    which sets enable_thinking=True on a render without it (Qwen4's
    tokenizer has <think>). One character a token, so the prompt decodes
    to the rendered text."""
    has_thinking = False      # no think-state bookkeeping in _segment

    def __init__(self, template):
        self.chat_template = template

    def apply_chat_template(self, msgs, add_generation_prompt=True,
                            tokenize=True, tools=None, **kw):
        kw.setdefault("enable_thinking", True)
        out = render(self.chat_template, msgs, tools, add_generation_prompt,
                     **kw)
        return list(out) if tokenize else out

    def encode(self, text, add_special_tokens=False):
        return list(text)


def _served(msgs, tools, level):
    """The prompt knurlogic renders for `msgs` at ladder `level`, and the
    maker's name for the level it applied."""
    served = templates.override(MAKER) or MAKER
    kw, rep = T.resolve(level, "qwen4_effort", SPEC)
    parts = sum(isinstance(m.get("content"), list) and any(
        p.get("type") == "image_url" for p in m["content"]) for m in msgs)
    msgs = vreq.with_placeholders(copy.deepcopy(msgs), [IMAGE] * parts)
    ids, *_ = P.tokenize(None, _Wrapped(served),
                         P.ChatRequest("chat", "", msgs,
                                       copy.deepcopy(tools)),
                         P.PromptArgs(kw or None))
    return "".join(ids), rep["applied"]


@pytest.mark.parametrize("level", [None, *T.LADDER])
@pytest.mark.parametrize("name", sorted(CONVERSATIONS))
def test_the_served_prompt_is_the_makers_encoding(name, level):
    msgs, tools = CONVERSATIONS[name]
    ours, applied = _served(msgs, tools, level)
    effort = {} if level is None else {"reasoning_effort": applied}
    want = ENCODER.render_string(copy.deepcopy(msgs), copy.deepcopy(tools),
                                 add_generation_prompt=True, **effort)
    at = next((i for i, (a, b) in enumerate(zip(ours, want)) if a != b),
              min(len(ours), len(want)))
    assert ours == want, (ours[at - 60:at + 60], want[at - 60:at + 60])


def test_the_levels_are_the_makers_with_its_default():
    """xhigh, high, low and off, high by default (README: Thinking
    Control); the ladder's none is the maker's off."""
    names = {n[1] for n in SPEC["native"]}
    assert names == set(maker.Qwen4ChatEncoder.SUPPORTED_REASONING_EFFORTS)
    assert SPEC["default"] == maker.Qwen4ChatEncoder.normalize_thinking_controls(
        None, None)
    assert {n[0]: n[1] for n in SPEC["native"]}["none"] == "off"


def _encoded_call(args):
    """The text between <tool_call> and </tool_call> the encoder writes for
    a call, and what its own parser reads back from it."""
    segs = ENCODER._tool_call_segments(
        {"function": {"name": "get_weather", "arguments": args}},
        trainable=True)
    body = "".join(s.text for s in segs)
    want = maker._TOOLCALL_RE.fullmatch(body)
    return body[len("<tool_call>"):-len("</tool_call>")], \
        maker._parse_parameters(want.group("body"))


def test_a_call_in_the_makers_format_parses_to_the_makers_arguments():
    from mlx_lm.tokenizer_utils import _infer_tool_parser
    from mlx_lm.tool_parsers import qwen3_coder

    from knurlogic.engine.model import loading
    assert _infer_tool_parser(loading._TemplateOnly(MAKER)) == "qwen3_coder"
    args = {"city": "東京", "days": 2, "units": {"t": "C"}}
    text, want = _encoded_call(args)
    got = tool_calls.recover(text, dict(qwen3_coder.parse_tool_call(
        text, TOOLS)), TOOLS)
    assert got == {"name": "get_weather", "arguments": want} \
        and want == args


def test_the_parsed_call_reaches_every_endpoint_shape():
    from mlx_lm.tool_parsers import qwen3_coder

    from knurlogic.interfaces.http import messages as M
    from knurlogic.interfaces.http import ollama as O
    args = {"city": "Paris", "days": 3}
    text, _ = _encoded_call(args)
    tc = qwen3_coder.parse_tool_call(text, TOOLS)
    call = {"id": "c1", "type": "function", "function": {
        "name": tc["name"], "arguments": json.dumps(tc["arguments"])}}
    anthropic = M.from_openai({"choices": [{"message": {"tool_calls": [call]},
                                            "finish_reason": "tool_calls"}]},
                              "m")
    block = anthropic["content"][0]
    assert block["type"] == "tool_use" and block["input"] == args
    assert O._ollama_calls([call]) == [{"function": {
        "name": "get_weather", "arguments": args}}]
