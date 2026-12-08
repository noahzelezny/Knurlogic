"""What the released gemma 4 artifacts' own configs give knurlogic: the
stop tokens, the tool-call parser and the sampling defaults are read from
the files, not assumed. The small json/jinja files of two released
artifacts (no weights, no tokenizer.json) are copied under
tests/support/artifacts/:

  gemma-4-e4b-it-8bit             mlx-community/gemma-4-e4b-it-8bit
  gemma-4-26b-a4b-it-VQ-6.2bpw    TheDrainFlorist/gemma-4-26b-a4b-it-VQ-6.2bpw
"""
import importlib
import itertools
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

ARTIFACTS = sorted((ROOT / "tests/support/artifacts").glob("gemma-4-*"))


def test_both_artifacts_are_here():
    assert [a.name for a in ARTIFACTS] == [
        "gemma-4-26b-a4b-it-VQ-6.2bpw", "gemma-4-e4b-it-8bit"]


@pytest.mark.parametrize("art", ARTIFACTS, ids=lambda a: a.name)
def test_stop_tokens_are_the_generation_configs(art):
    """<eos> (1), <turn|> (106) and 50: mlx-lm's load_config reads
    generation_config.json's eos_token_id over config.json's, and load()
    hands it to the TokenizerWrapper as eos_token_ids -- the set
    engine/runtime/request.py stops on."""
    pytest.importorskip("mlx_lm")
    from mlx_lm.utils import load_config
    gen = json.loads((art / "generation_config.json").read_text())
    assert gen["eos_token_id"] == [1, 106, 50]
    assert load_config(art)["eos_token_id"] == [1, 106, 50]


@pytest.mark.parametrize("art", ARTIFACTS, ids=lambda a: a.name)
def test_the_tool_parser_is_inferred_as_gemma4(art):
    """The template's <|tool_call> ... <tool_call|> names mlx-lm's gemma4
    parser (mlx_lm.tokenizer_utils._infer_tool_parser, through
    engine/model/loading.tool_support); a tokenizer_config.json
    tool_parser_type, which mlx-lm reads before inferring (the 26B VQ
    artifact sets one), names the same parser."""
    pytest.importorskip("mlx_lm")
    from knurlogic.engine.model.loading import tool_support
    tc = json.loads((art / "tokenizer_config.json").read_text())
    assert tc.get("tool_parser_type", "gemma4") == "gemma4"
    template = (art / "chat_template.jinja").read_text()
    assert tool_support(template)["parser"] == "gemma4"
    parser = importlib.import_module("mlx_lm.tool_parsers.gemma4")
    assert parser.tool_call_start in template
    assert parser.tool_call_end in template


@pytest.mark.parametrize("art", ARTIFACTS, ids=lambda a: a.name)
def test_sampling_defaults_are_the_generation_configs(art):
    """temperature 1.0, top_k 64, top_p 0.95 (Google's published set), and
    no non-thinking set for gemma4."""
    from knurlogic.engine.families import sampling_defaults
    assert sampling_defaults(art) == {"temp": 1.0, "top_k": 64,
                                      "top_p": 0.95}


@pytest.mark.parametrize("art", ARTIFACTS, ids=lambda a: a.name)
def test_thinking_on_reaches_every_step_of_an_agent_loop(art):
    """Thinking on, served (the `<|think|>` move): the model turn a user
    message opens is preceded by `<|think|>`, in the history too -- the
    move once wrote it only beside the generation prompt's new model turn,
    and a step ending in a tool result continues inside the model turn, so
    every such step lost it: thinking silently off mid-loop. Each step's
    checkpoint (no generation prompt) stays a prefix of the next prompt,
    at tool steps and at a fresh user turn."""
    pytest.importorskip("transformers.utils.chat_template_utils")
    sys.path.insert(0, str(ROOT / "tests/support"))
    from agent_conversation import TOOLS, agent, render

    from knurlogic.engine import templates
    maker = (art / "chat_template.jinja").read_text(encoding="utf-8")
    served = templates.override(maker, art.name)
    assert served is not None
    h = agent(rounds=2, reasoning=False)
    h.append({"role": "user", "content": "Now fix f1."})
    on = {"enable_thinking": True}
    think = "<|turn>system\n<|think|><turn|>\n<|turn>model\n"
    asks = [i + 1 for i, m in enumerate(h) if m["role"] in ("user", "tool")]
    for a in asks:
        assert think in render(served, h[:a], TOOLS, **on), a
    for a, b in itertools.pairwise(asks):
        assert render(served, h[:b], TOOLS, **on).startswith(
            render(served, h[:a], TOOLS, False, **on))
