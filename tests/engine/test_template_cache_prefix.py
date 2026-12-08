"""Every chat template knurlogic ships or serves keeps prompt-cache reuse
possible across an agent's steps: a step's conversation checkpoint (its
messages rendered without the generation prompt, engine/runtime/prompt.py)
is an exact prefix of the next step's prompt. A model whose cache cannot be
trimmed (hybrid/recurrent, DeepSeek-V4) resumes only from that checkpoint,
so a template that moves text inside it re-prefills every step.

Covered: each `chat_templates` entry of the family manifests, each
maker's template in tests/support (and in $KNURLOGIC_TEST_TEMPLATES's
model folders) as served -- through `templates.cache_safe` when it moves
anything;
each at every native thinking level of the dialect `thinking.detect`
finds, rendered as the server renders it (prompt.tokenize's
preserve_thinking switch). The agent asks after every tool round and at a
fresh user message after its answer -- a user turn moves a template's
"last user turn", which tool rounds never do. No model."""
import itertools
import os
import sys
from pathlib import Path

import pytest

SUPPORT = Path(__file__).resolve().parents[1] / "support"
sys.path.insert(0, str(SUPPORT))
pytest.importorskip("transformers.utils.chat_template_utils")

from agent_conversation import TOOLS, agent, render

from knurlogic.engine import templates
from knurlogic.engine.model import thinking
from knurlogic.engine.runtime import prompt as P

#: a folder of model folders whose maker templates are checked too: models
#: whose templates are not ours to vendor (Qwen3.8, Gemma 4)
MORE = "KNURLOGIC_TEST_TEMPLATES"

#: (bars: FULLWIDTH VERTICAL LINE; the blank: LOWER ONE EIGHTH BLOCK)
BOS = {"deepseek_v4": "<\uff5cbegin\u2581of\u2581sentence\uff5c>"}


class _Tok:
    """What prompt.tokenize reads off a tokenizer: its template."""
    def __init__(self, text):
        self.chat_template = text


def _shipped():
    """(name, template text) for every template knurlogic serves."""
    for name in templates.SPECS:
        yield name, templates.text(name)
    makers = sorted(SUPPORT.glob("*_template/chat_template.jinja"))
    if os.environ.get(MORE):
        makers += sorted(Path(os.environ[MORE]).glob("*/chat_template.jinja"))
    for f in makers:
        text = f.read_text(encoding="utf-8")
        moved = templates.cache_safe(text)
        yield (f"{f.parent.name} (cache_safe)", moved) if moved is not None \
            else (f.parent.name, text)


def _cases():
    for name, shipped in _shipped():
        base = templates.SPECS.get(name, {}).get("base", name)
        text = P._preserving_template(_Tok(shipped)) or shipped
        keep = {P.PRESERVE: True} if P.PRESERVE in text else {}
        _dialect, spec = thinking.detect(text)
        for level, label, kw in (spec or {}).get("native") or [("", "", {})]:
            # CLOSE only appends the think end to the generation prompt
            # (thinking.Closing), past the checkpoint; it is no template kwarg
            kwargs = {**keep, **{k: v for k, v in kw.items()
                                 if k != thinking.CLOSE}}
            yield pytest.param(text, kwargs, BOS.get(base, ""),
                               id=f"{name}-{level or 'default'}-{label}")


@pytest.mark.parametrize("template,kwargs,bos", list(_cases()))
@pytest.mark.parametrize("reasoning", [True, False])
def test_each_steps_checkpoint_is_a_prefix_of_the_next_prompt(
        template, kwargs, bos, reasoning):
    h = agent(rounds=3, reasoning=reasoning)      # ends on its answer
    h.append({"role": "user", "content": "Now fix f1."})
    h += agent(rounds=2, reasoning=reasoning)[2:-1]  # two more tool rounds
    asks = [i + 1 for i, m in enumerate(h) if m["role"] == "user"
            or (m["role"] == "tool" and (i + 1 == len(h)
                                         or h[i + 1]["role"] != "tool"))]
    for a, b in itertools.pairwise(asks):
        mine = render(template, h[:a], TOOLS, False, bos, **kwargs)
        nxt = render(template, h[:b], TOOLS, True, bos, **kwargs)
        at = next((i for i, (x, y) in enumerate(zip(mine, nxt)) if x != y),
                  len(nxt))
        assert nxt.startswith(mine), (a, mine[at - 40:at + 40],
                                      nxt[at - 40:at + 40])
