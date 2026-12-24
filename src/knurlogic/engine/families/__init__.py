"""engine/families/ -- one folder per model family: everything knurlogic
knows about that family, in one place.

  FAMILIES   the explicit list below. A family folder that is not listed is
             a test failure, not a silent skip (tests/test_families.py).
  <family>/__init__.py   MANIFEST, plain data: dicts, strings, numbers.
             Anything that runs is named by a "module:attr" string and
             imported only when used, so asking what a family supports
             imports no mlx.

  qwen/      Qwen3.5 / 3.8, the MoE wrapper, Qwen3.8-Flash-Next.
  deepseek/  DeepSeek-V4 and its Vision-Exp.
  glm5/      GLM-5.3-Flash.
  gemma4/    Gemma 4 text and multimodal.
  mistral5/  Mistral 5 (NemoChonk Nano and Flash).

Adding a family is one folder and one line here. Manifest shape and the
full checklist: docs/design/families.md.

Stdlib only.
"""
from __future__ import annotations

import functools
import importlib
from pathlib import Path

HERE = Path(__file__).parent

#: Every family, by package name under engine/families/.
FAMILIES = ("qwen", "gemma4", "glm5", "deepseek", "mistral5")


def resolve(target: str, *, optional: bool = False):
    """"module:attr" -> the object it names. With `optional`, None when the
    module itself (or a parent package) is not installed; any other import
    failure propagates."""
    mod_name, _, attr = target.partition(":")
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError as e:
        missing = e.name or ""
        if optional and missing and (mod_name == missing
                                     or mod_name.startswith(missing + ".")):
            return None
        raise
    return getattr(mod, attr)


def manifests() -> list:
    return [importlib.import_module(f"{__name__}.{f}").MANIFEST
            for f in FAMILIES]


def build_maps() -> dict:
    """The tables the generic engine reads, built from the manifests."""
    arch_for_type, host, depends, prefill, aliases = {}, {}, {}, {}, {}
    vision, heads, thinking, kvq = {}, {}, {}, {}
    templates, signatures, stages, blocks = {}, [], {}, {}
    sampling: dict = {"default": {}, "non_thinking": {}}
    tensor: dict = {}
    for m in manifests():
        for mod, a in m["architectures"].items():
            for t in a["model_types"]:
                if t in arch_for_type:
                    raise ValueError(f"model_type {t!r} claimed twice")
                arch_for_type[t] = mod
                if a.get("tensor_split"):
                    blocks[t] = a["tensor_split"]
                if "tensor" in a:
                    tensor[t] = a["tensor"]
            p = a.get("pipeline")
            if p:
                if p["core"] in stages:
                    raise ValueError(f"trunk core {p['core']!r} claimed twice")
                stages[p["core"]] = {"name": mod, "restage": p.get("restage")}
            if a.get("host", "mlx_lm") != "mlx_lm":
                host[mod] = a["host"]
            if a.get("depends_on"):
                depends[mod] = list(a["depends_on"])
            if a.get("aliases"):
                aliases[mod] = list(a["aliases"])
            if a.get("prefill_chunk"):
                prefill[mod] = a["prefill_chunk"]
            if a.get("kv_quant"):
                kvq[mod] = a["kv_quant"]
            h = a.get("head")
            if h:
                spec = {k: v for k, v in h.items() if k != "names"}
                for n in h["names"]:
                    if n in heads:
                        raise ValueError(f"drafting head {n!r} claimed twice")
                    heads[n] = spec
        for d, spec in (m.get("thinking") or {}).items():
            if d in thinking:
                raise ValueError(f"thinking dialect {d!r} claimed twice")
            thinking[d] = spec
        v = m.get("vision")
        if v:
            for mod in v["architectures"]:
                vision[mod] = v["build"]
            if v.get("signature"):
                signatures.append(dict(v["signature"], family=m["name"],
                                       architectures=v["architectures"]))
        for name, spec in (m.get("chat_templates") or {}).items():
            if name in templates:
                raise ValueError(f"chat template {name!r} claimed twice")
            templates[name] = dict(spec, family=m["name"])
        for mode, sets in (m.get("sampling") or {}).items():
            sampling[mode].update(sets)
    return {"arch_for_model_type": arch_for_type, "arch_host": host,
            "arch_depends_on": depends, "arch_aliases": aliases,
            "prefill_chunk": prefill,
            "vision": vision, "heads": heads, "thinking": thinking,
            "kv_quant": kvq, "chat_templates": templates,
            "vision_signatures": signatures,
            "vision_tower_prefixes": tuple(
                p for s in signatures for p in s.get("tower_prefixes", ())),
            "default_sampling": sampling["default"],
            "non_thinking_sampling": sampling["non_thinking"],
            "pipeline": stages,
            "tensor_split": blocks, "tensor": tensor}


def architecture_dir(family: str) -> Path:
    """Where a family's vendored architecture modules live."""
    return HERE / family / "architecture"


def family_of_module(module: str):
    """The family whose manifest lists this architecture module, or None."""
    for f in FAMILIES:
        m = importlib.import_module(f"{__name__}.{f}").MANIFEST
        if module in m["architectures"]:
            return f
    return None


def architecture_dirs() -> list:
    return [architecture_dir(f) for f in FAMILIES]


@functools.cache
def _sampling() -> tuple[dict, dict]:
    maps = build_maps()
    return maps["default_sampling"], maps["non_thinking_sampling"]


def sampling_defaults(path) -> dict:
    """machine.artifact.sampling_defaults, with the families' sampling for
    thinking off, or a model card's set (`default`) for a release with no
    generation_config.json: what a server reports and samples with."""
    from knurlogic.machine import artifact
    default, non_thinking = _sampling()
    if (Path(path) / "generation_config.json").is_file():
        return artifact.sampling_defaults(path, non_thinking)
    try:
        model_type = artifact.read_config(path).get("model_type")
    except (OSError, ValueError):
        return {}
    return dict(default.get(model_type) or {})
