"""Multi-token prediction: what an artifact declares, and what it actually has.

Two independent channels -- config.json for the declaration, the
safetensors HEADERS for the tensors. They disagree: the MLX converters drop
`mtp.*` at CONVERSION, so most rungs declare MTP in config yet ship no head
weights. MTP here is therefore "the head is a separate artifact": grafted
once from the one checkpoint that carries it, quantized, and written beside
each rung as a sidecar (`mtp-head-q6.safetensors`).

The sidecar is deliberately outside `model*.safetensors`, so a loader's
glob and an index-only scan never see it: read the FILES, not the index.
Nothing here imports an engine; the recipe is in the sidecar's metadata.
Design: docs/design/drafting.md (artifacts).
"""

from __future__ import annotations

import json
import logging
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from knurlogic.engine.model import weight_files
from knurlogic.machine.artifact import (
    MODEL_WEIGHTS_GLOB,
    MTP_HEAD_GLOB,
    Artifact,
    safetensors_header,
)
from knurlogic.machine.units import GIB

log = logging.getLogger(__name__)

#: What `vqlab mtp-pack` names its sidecar. Other names are read too -- the
#: glob is the contract, this is only the default.
SIDECAR_GLOB = MTP_HEAD_GLOB
#: the top-level prefixes of a sidecar whose every key is under `mtp.`: more
#: than one family's heads (deepseek_v4's two, qwen3_5's DSpark)
BLOCK_LAYOUT = frozenset({"mtp"})

def head_layouts() -> list:
    """(top-level tensor prefixes, head name) per head the family manifests
    declare (engine/families/<family>, head `layout`), most specific first
    so a superset layout is matched before its subset. The layout
    identifies the family when a sidecar's metadata does not say."""
    from knurlogic.engine import families
    seen, out = set(), []
    for name, h in families.build_maps()["heads"].items():
        lay = frozenset(h.get("layout") or ())
        if lay and lay not in seen:
            seen.add(lay)
            out.append((lay, name))
    return sorted(out, key=lambda x: -len(x[0]))


@dataclass
class Head:
    """A drafting head an artifact has: a sidecar file beside its weights,
    or (`bundled`) tensors inside its own shards, `path` then its folder."""
    path: Path
    bytes_on_disk: int
    tensors: int
    prefixes: list = field(default_factory=list)
    recipe: dict = field(default_factory=dict, repr=False)
    bundled: bool = False

    @property
    def name(self) -> str:
        """The sidecar's file name; a bundled head's does not follow its
        folder's (a saved head cache is keyed by it)."""
        return "the model's own shards" if self.bundled else self.path.name

    @property
    def gib(self) -> float:
        return self.bytes_on_disk / GIB

    @property
    def family(self) -> str:
        """From the metadata when it says, else from the module tree.

        The layout is the stronger channel of the two: metadata is a string
        someone wrote, the tree is what the head IS. It is the fallback only
        because the metadata is cheaper to trust when present and matching.
        One layout is shared: every key under `mtp.` (BLOCK_LAYOUT) is
        deepseek_v4's heads AND qwen3_5's DSpark, so there the metadata
        decides when it names a family (VQ Lab's trainer and dspark_pack
        both write one); a sidecar that names none reads as the layout's
        first owner, deepseek_v4, whose one-token head predates the field.
        """
        declared = self.recipe.get("family")
        if declared and set(self.prefixes) == BLOCK_LAYOUT:
            return declared
        for keys, fam in head_layouts():
            if keys <= set(self.prefixes):
                return fam
        return declared or ""

    @property
    def bits(self):
        return self.recipe.get("bits")

    def describe(self) -> str:
        b = self.bits
        rec = (f"{b}-bit" if b else
               "as shipped" if self.bundled else "unquantized")
        eb = self.recipe.get("expert_bits")
        if eb:
            rec += f" ({eb}-bit experts)"
        fam = self.family or "unknown family"
        return f"{self.name}  {self.gib:.2f} GiB, {rec}, {fam}"


def _header(f: Path) -> dict:
    """The JSON header of a safetensors file. No tensor data is read."""
    try:
        return safetensors_header(f)
    except ValueError:      # too short, or kilobytes it is not
        return {}


def block_armed(source, block: dict) -> bool:
    """Does `source` switch the family's block drafter on? Its manifest
    `config` key (dspark_block_size) > 0, read from a text config mapping
    or from a loaded model's args object alike: the one rule
    registry.load_head and find_head both apply."""
    key = block["config"]
    v = (source.get(key) if isinstance(source, Mapping)
         else getattr(source, key, None))
    try:
        return int(v or 0) > 0
    except (TypeError, ValueError):
        return False


def _declared(path) -> tuple[dict, dict]:
    """(the artifact's config, the head its family's manifest declares), {}
    for one it does not have."""
    from knurlogic.engine import families
    try:
        cfg = Artifact.load(path).raw_config
    except (OSError, ValueError):
        return {}, {}
    return cfg, families.build_maps()["heads"].get(cfg.get("model_type")) or {}


def unarmed_sidecars(path) -> dict:
    """{sidecar name: why it will not load} for the block drafter sidecar
    beside this artifact when its config does not arm it (block_armed,
    on text_config for a VL config). registry.load_head refuses such a
    sidecar, so a head beside it is the one that can draft. Empty for a
    family with no block drafter or no head registered."""
    cfg, head = _declared(path)
    blk = head.get("block")
    if (not blk or not (Path(path) / blk["sidecar_name"]).is_file()
            or block_armed(cfg.get("text_config") or cfg, blk)):
        return {}
    return {blk["sidecar_name"]: f"{blk['sidecar_name']} is a block "
            f"drafter's sidecar, and this model's config has no "
            f"{blk['config']}"}


def find_head(path) -> Head | None:
    """The drafting head that will really load for this artifact.

    The one place a head is chosen: binding, the launch banner, the
    resolver and the fit all ask here. Sidecars are tried by name; a block
    drafter's sidecar its config does not arm is skipped (logged), so the
    one-token head beside it is taken. With none beside it, the head beside
    another quant of the same model in the same folder (_sibling_head). A
    sidecar goes before a head bundled in the shards: someone put it there."""
    d = Path(path)
    return _head_in(d) or _bundled_head(d) or _sibling_head(d)


def _bundled_head(d: Path) -> Head | None:
    """The head inside the shards of `d`, for a family whose maker ships it
    there (its manifest's `bundled` prefixes). Read from the headers."""
    cfg, spec = _declared(d)
    prefixes = tuple(spec.get("bundled") or ())
    if not prefixes:
        return None
    try:
        files = weight_files.files_with(d, lambda k: k.startswith(prefixes))
        size = 0
        for f, keys in files.items():
            hdr = weight_files.header(f)
            size += sum(hdr[k][1] for k in keys)
    except (OSError, ValueError, KeyError, struct.error):
        return None
    names = [k for keys in files.values() for k in keys]
    if not names:
        return None
    return Head(d, size, len(names), sorted({k.split(".")[0] for k in names}),
                {"family": cfg["model_type"]}, bundled=True)


def _sibling_head(d: Path) -> Head | None:
    """The head beside another quant of the model at `d`: a folder next to
    it whose model is the same (prompt_cache.quants.fingerprint: text
    architecture and tokenizer, never the quantization). A head reads the
    trunk's hidden states, which every quant of one model shares; drafts
    are verified, so a weaker match costs speed, never output. Measured:
    GLM-5.3-Flash's 2.7bpw and 3.1bpw carry the same head file and its
    sk4 requant none (2026-12-13). Both folders need a tokenizer.json, so
    the match covers what the model reads and not a sparse config alone.
    Siblings in name order; logged."""
    from knurlogic.engine.prompt_cache.quants import fingerprint
    if not (d / "tokenizer.json").is_file():
        return None
    try:
        others = sorted(o for o in d.parent.iterdir()
                        if o != d and o.is_dir() and any(o.glob(SIDECAR_GLOB)))
    except OSError:
        return None
    if not others:
        return None
    mine = fingerprint(d)
    if mine is None:
        return None
    for o in others:
        if (o / "tokenizer.json").is_file() and fingerprint(o) == mine:
            head = _head_in(o)
            if head is not None:
                log.info("drafting head: %s has none; using %s's (the same "
                         "model)", d.name, o.name)
                return head
    return None


def _head_in(d: Path) -> Head | None:
    """The head among the sidecars in folder `d`, by find_head's rules."""
    skip = unarmed_sidecars(d)
    for f in sorted(d.glob(SIDECAR_GLOB)):
        if f.name in skip:
            log.info("drafting head: skipped %s", skip[f.name])
            continue
        try:
            hdr = _header(f)
        except (OSError, ValueError, struct.error):
            continue
        meta = hdr.pop("__metadata__", {}) or {}
        if not hdr:
            continue
        recipe = {}
        for key in ("vqlab_mtp", "knurlogic_mtp"):
            if key in meta:
                try:
                    recipe = json.loads(meta[key])
                except (ValueError, TypeError):
                    recipe = {}
                break
        return Head(f, f.stat().st_size, len(hdr),
                    sorted({k.split(".")[0] for k in hdr}), recipe)
    return None


def graft_weights(path) -> int:
    """How many upstream `mtp.*` tensors the TRUNK carries.

    These are what a head is built FROM -- bf16, unquantized, inside the
    model glob. One artifact on this disk has them.
    """
    try:
        keys = set(weight_files.weight_map(path, MODEL_WEIGHTS_GLOB))
    except (OSError, ValueError, struct.error):
        keys = set()
    keys.discard("__metadata__")
    return sum(1 for k in keys if k.startswith("mtp.") or ".mtp." in k)


#: The three states, and they are genuinely different situations for whoever
#: downloaded the thing.
BUILT = "built"          # a head is here; it can draft once a loop loads it
GRAFTABLE = "graftable"  # raw mtp.* in the trunk; a head can be built from it
DECLARED = "declared"    # config says MTP, nothing shipped. The common case.
NONE = "none"

#: A SIDECAR IS A VQLAB PRODUCT. Measured across every artifact here: 11 of
#: 11 built heads sit beside a VQ artifact and not one community rung has
#: one. That is not a coincidence to be reported neutrally -- vqlab builds
#: models, knurlogic runs them, and a head is something the build step made.
#:
#: So the absence of a head means two different things. On a community rung
#: it means nothing at all: the `mtp` key is inherited from the upstream
#: config and no publisher ships the weights, so there is no defect and
#: nothing anybody can do. On a VQ artifact it means the head was not packed,
#: which is a vqlab question and still not knurlogic's to answer.


@dataclass
class Status:
    state: str
    head: Head | None = None
    graft_tensors: int = 0
    #: Whether a head could ever have been packed for this artifact by the
    #: thing that builds them.
    is_vq: bool = False

    def render(self) -> str:
        if self.state == BUILT and self.head is not None and self.head.bundled:
            return ("multi-token-prediction head PRESENT, in the model's own "
                    f"files\n           {self.head.describe()}")
        if self.state == BUILT:
            return ("multi-token-prediction head PRESENT and built\n"
                    f"           {self.head.describe() if self.head else ''}\n"
                    "           It is outside the model glob, so nothing has "
                    "loaded it: it costs\n           no memory until a "
                    "drafting loop asks for it.")
        if self.state == GRAFTABLE:
            return (f"this artifact carries {self.graft_tensors} raw `mtp.*` "
                    "tensors -- the upstream\n           head, unquantized. A "
                    "drafting head can be BUILT from these; the\n           "
                    "architecture that loads the trunk discards them.")
        if self.state == DECLARED:
            if self.is_vq:
                return ("config declares a multi-token-prediction head and "
                        "none is packed beside\n           these weights. "
                        "Packing one is vqlab's job -- it built this "
                        "artifact.")
            return ("config declares a multi-token-prediction head, which is "
                    "inherited from\n           the upstream config. No "
                    "publisher ships those weights and MLX conversion\n"
                    "           drops them, so nothing is missing here and "
                    "there is nothing to do.")
        return ""


def status(artifact) -> Status:
    """Which of the three MTP situations this artifact is actually in."""
    vq = bool(getattr(artifact, "is_vq", False))
    head = find_head(artifact.path)
    if head is not None:
        return Status(BUILT, head=head, is_vq=vq)
    n = graft_weights(artifact.path)
    if n:
        return Status(GRAFTABLE, graft_tensors=n, is_vq=vq)
    if artifact.has_mtp:
        return Status(DECLARED, is_vq=vq)
    return Status(NONE, is_vq=vq)
