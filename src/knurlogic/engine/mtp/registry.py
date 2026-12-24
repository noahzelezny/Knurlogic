"""Per-family registration for MTP speculative decoding.

Adding a family's head is a `head` entry in its manifest
(engine/families/<family>/__init__.py) plus the head module in its heads/.
Nothing in this package names an architecture. A `FamilySpec` says:

  head             "module:Class"; exposes `from_sidecar(model, arch, path)`
                   and `draft_logits(h_row, next_ids, cache, last_only)`.
  capture          dotted path of the submodule whose INPUT is the
                   pre-lm_head activation (wrapped for the generation's
                   duration, capture.py).
  draft_cache      the attribute that builds the head's own KV cache.
  cache_semantics  "reassign", "copy" or "record" (caches.py); new families
                   start at "copy" until `caches.check_snapshot_semantics`
                   passes. "record" is "reassign" whose recurrent layers
                   also leave how to rebuild their state at a prefix of a
                   speculative forward, so a rejection needs no replay.
  block            a block drafter the family also ships (DSpark:
                   deepseek_v4's, qwen3_5's): {"head", "sidecar_name",
                   "config"}. Chosen
                   when the model's config field `config` is > 0 and the
                   sidecar is `sidecar_name`; the head names its own
                   capture points and cache (block_loop.BlockBatch).
  bundled          the name prefixes of a head the maker ships in the trunk's
                   own shards (mistral5's `mtp_`): with no sidecar it is
                   read from there, through the head's `load_weights`.

A head that can chain itself (`chain_hidden`: qwen3_5's) is bound as a
head_base.ChainHead drafting KNURLOGIC_MTP_CHAIN tokens a step when that
is above 1 (`chained`); at 1 it is the one-token head. Unset, it is the
family's `chain`: 1 unless its manifest names a measured depth (mistral5: 3).

A family without a measured acceptance number is not registered.
Design: docs/design/drafting.md (registry).
"""
from __future__ import annotations

import dataclasses
import importlib
import logging
from dataclasses import dataclass

from knurlogic.engine import families
from knurlogic.engine.model import weight_files
from knurlogic.engine.model.trunk import text_model
from knurlogic.engine.mtp._artifacts import block_armed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FamilySpec:
    name: str
    head: str
    capture: str
    draft_cache: str
    sidecar_name: str = "mtp-head-q6.safetensors"
    cache_semantics: str = "copy"
    #: the sidecar's top-level tensor prefixes (engine/mtp/_artifacts)
    layout: tuple = ()
    #: name prefixes of a head inside the trunk's shards (see above)
    bundled: tuple = ()
    #: drafts a step when KNURLOGIC_MTP_CHAIN is unset (`chained`)
    chain: int = 1
    #: a block drafter beside the one-token head, or None (see above)
    block: dict | None = None

    def head_cls(self):
        return families.resolve(self.head)

    def arch_module(self, model):
        """The module the trunk's classes were defined in. Artifacts ship a
        `model.py` that subclasses the registry arch, so walk to the core.

        Vision-capable artifacts (the 397B's `custom_model.Model`, the GLM
        VLM wrapper) have no `.model` of their own -- the core hangs off
        `.language_model` -- so walk that first when it is there. The bound
        text model is what every head class binds to anyway."""
        core = getattr(text_model(model), "model", None)
        if core is None:
            raise RuntimeError(
                f"family {self.name}: {type(model).__name__} exposes neither "
                f"`.model` nor `.language_model.model`; cannot resolve the "
                f"architecture module")
        return importlib.import_module(type(core).__module__)

    def make_draft_cache(self, arch):
        try:
            return getattr(arch, self.draft_cache)()
        except AttributeError as e:
            raise RuntimeError(
                f"family {self.name}: architecture module {arch.__name__} has "
                f"no {self.draft_cache!r}; the registry entry is stale against "
                f"the installed mlx-lm") from e


FAMILIES: dict[str, FamilySpec] = {}


def load_head(model, sidecar=None, family: str | None = None,
              model_path=None):
    """Load a drafting head for `model` -> (head, spec).

    `sidecar` may be a file, or the model's own folder for a head bundled in
    its shards; if omitted, the family's sidecar name is looked for in
    `model_path`, then a bundled head. The head is optional by construction:
    sidecars are named outside mlx-lm's `model*.safetensors` glob, so a model
    directory carrying one still loads normally through the stock loader.
    """
    import pathlib

    spec = resolve(model, family)
    blk = spec.block if spec.block and _block_on(model, spec.block) else None
    if sidecar is None:
        if model_path is None:
            raise ValueError("pass either sidecar= or model_path=")
        name = spec.sidecar_name
        if blk and (pathlib.Path(model_path) / blk["sidecar_name"]).exists():
            name = blk["sidecar_name"]
        sidecar = pathlib.Path(model_path) / name
        if spec.bundled and not sidecar.exists():
            sidecar = pathlib.Path(model_path)
    sidecar = pathlib.Path(sidecar)
    if spec.block and sidecar.name == spec.block["sidecar_name"]:
        if blk is None:
            raise ValueError(
                f"{sidecar.name} is a block drafter's sidecar, and this "
                f"model's config has no {spec.block['config']}")
        spec = dataclasses.replace(spec, head=blk["head"],
                                   sidecar_name=blk["sidecar_name"])
    if not sidecar.exists():
        raise FileNotFoundError(
            f"no MTP sidecar at {sidecar}; build one with `vqlab mtp-pack`. "
            f"The head is optional -- without it the model decodes normally.")
    arch, cls = spec.arch_module(model), spec.head_cls()
    if sidecar.is_dir():
        if not spec.bundled:
            raise ValueError(f"{sidecar.name} is a folder, and family "
                             f"{spec.name} ships no head in its shards")
        head = cls(model, arch).load_weights(
            weight_files.tensors_under(sidecar, spec.bundled))
    else:
        head = cls.from_sidecar(model, arch, sidecar)
    return chained(head, default=spec.chain), spec


def chained(head, size: int | None = None, default: int = 1):
    """`head` drafting `size` tokens a step (default KNURLOGIC_MTP_CHAIN,
    else `default`: block_loop.chain_size) by chaining itself
    (head_base.ChainHead), when it can (`chain_hidden`). Size 1,
    or a head that cannot chain, is `head` itself: the one-token loop, or
    its own block drafter."""
    from .block_loop import chain_size
    from .head_base import ChainHead
    size = chain_size(size, default)
    if size == 1:
        return head
    if not hasattr(head, "chain_hidden"):
        logger.warning("KNURLOGIC_MTP_CHAIN=%d: %s does not chain; drafting "
                    "with it as it is", size, type(head).__name__)
        return head
    return ChainHead(head, size)


def _block_on(model, block: dict) -> bool:
    """Does the model's config switch the family's block drafter on?"""
    text = text_model(model)
    args = getattr(getattr(text, "model", None), "args", None) \
        or getattr(text, "args", None)
    return block_armed(args, block)


def register(spec: FamilySpec, *, replace: bool = False) -> FamilySpec:
    if spec.name in FAMILIES and not replace:
        raise ValueError(f"family already registered: {spec.name}")
    if spec.cache_semantics not in ("reassign", "copy", "record"):
        raise ValueError(f"cache_semantics must be 'reassign', 'copy' or 'record', "
                         f"got {spec.cache_semantics!r}")
    FAMILIES[spec.name] = spec
    return spec


def unregister(name: str) -> None:
    FAMILIES.pop(name, None)


def model_type_of(model) -> str | None:
    """mlx-lm keeps the resolved config on `model.args`; multimodal configs
    nest the text half, and the top-level type is the one that names the
    architecture module."""
    for obj in (getattr(model, "args", None), model):
        mt = getattr(obj, "model_type", None)
        if isinstance(mt, str):
            return mt
    return None


def resolve(model, family: str | None = None) -> FamilySpec:
    if family is not None:
        if family not in FAMILIES:
            raise KeyError(f"unknown MTP family {family!r}; registered: "
                           f"{sorted(FAMILIES)}")
        return FAMILIES[family]
    mt = model_type_of(model)
    if mt in FAMILIES:
        return FAMILIES[mt]
    raise KeyError(
        f"no MTP family registered for model_type {mt!r}; registered: "
        f"{sorted(FAMILIES)}. Adding one is a head entry in "
        f"its family's manifest (knurlogic/engine/families/) plus a head "
        f"module.")


def records(model) -> bool:
    """Does the model's family leave its caches at a prefix of a
    speculative forward without a replay (cache_semantics "record")? A
    family fact, so a split's follower, which holds no head, answers as
    rank 0 does; False for a family with no head registered."""
    try:
        return resolve(model).cache_semantics == "record"
    except KeyError:
        return False


# ------------------------------------------------------------------ builtins
# Every family's heads, from its manifest (engine/families/<family>/): the
# capture point, draft cache and cache semantics are per-architecture facts
# and live there, each beside the measurement that set it.
def _register_builtins() -> None:
    for name, h in families.build_maps()["heads"].items():
        register(FamilySpec(name=name, **h))


_register_builtins()
