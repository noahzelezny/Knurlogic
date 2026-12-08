"""machine/artifact.py: where an artifact's tokenizer and chat template are
read from. No model."""
import json

from knurlogic.machine import artifact as A


def _release(tmp_path, custom: bool, compat: bool):
    """A model folder as Qwen4-35B's maker ships it: a tokenizer that runs
    the maker's code (`auto_map`), and a Jinja-template one beside it."""
    cfg = {"tokenizer_class": "Qwen4Tokenizer"}
    if custom:
        cfg["auto_map"] = {"AutoTokenizer": [
            "tokenization_qwen4.Qwen4Tokenizer", None]}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(cfg))
    if compat:
        c = tmp_path / A.COMPAT_TOKENIZER
        c.mkdir()
        (c / "tokenizer.json").write_text("{}")
        (c / "chat_template.jinja").write_text("COMPAT TEMPLATE")
    return tmp_path


def test_a_custom_code_tokenizer_is_read_from_the_makers_compatible_one(
        tmp_path):
    """transformers refuses a tokenizer whose code must run (no
    trust_remote_code): Qwen4-35B's bf16 release failed to load on a split
    rank. Its maker's tokenizer-compat/ is read instead, template too."""
    p = _release(tmp_path, custom=True, compat=True)
    assert A.tokenizer_dir(p) == p / A.COMPAT_TOKENIZER
    assert A.chat_template_at(p) == "COMPAT TEMPLATE"


def test_an_ordinary_tokenizer_is_read_where_it_is(tmp_path):
    p = _release(tmp_path, custom=False, compat=True)
    assert A.tokenizer_dir(p) == p
    (tmp_path / "x").mkdir()
    q = _release(tmp_path / "x", custom=True, compat=False)
    assert A.tokenizer_dir(q) == q          # nothing compatible beside it
