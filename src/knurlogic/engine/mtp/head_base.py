"""What every family's drafting head shares, so each head module holds only
its own wiring.

  DraftHead       `advance` (seed the head's cache, no vocabulary projection),
                  `draft_hidden` (the head's output, unprojected) and
                  `draft_logits` (every position or only the last) over
                  the head's `_trunk(h_row, nxt_id, cache)` and `project`
  GraftHead       a head built from an upstream `mtp.*` graft: `project`
                  through the shared lm_head / tied embedding, the graft's
                  fused expert split, the "every graft key has a slot" check,
                  and the `vqlab_mtp` sidecar (its recipe read and written)
  mixed_predicate one nn.quantize pass carrying two bit widths (experts and
                  the rest), some layers kept full precision
  PackedSidecar   a head whose sidecar's recipe is read off the packed tensors
                  (deepseek_v4's one-token head and DSpark): bind, load, save
  BlockHead       a PackedSidecar block drafter (DSpark: deepseek_v4's and
                  qwen3_5's): stages under `mtp.<i>.`, the last stage's
                  Markov term and confidence score, and the greedy draft
                  over the head's own `block(t, cache)`
  ChainHead       a one-token head drafting a block by chaining itself
                  (`chain_hidden`), its chained rows a branch of its cache
  window_block    whether a head is a block drafter over a window of the
                  trunk's own positions (DSpark) rather than a one-token
                  head, chained or not

The sidecar file formats and their metadata keys (`vqlab_mtp`, written by
`vqlab mtp-pack` too) are persisted data: nothing here changes them.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from knurlogic.engine.model import packed, weight_files
from knurlogic.engine.model.trunk import text_model
from knurlogic.engine.mtp import vq_experts
from knurlogic.engine.mtp.caches import restore, snapshot

#: the sidecar metadata key holding a graft head's recipe (VQ Lab's name)
RECIPE_KEY = "vqlab_mtp"
#: the routed expert stack's module, in mlx-lm's SwitchGLU layout
EXPERT_SUBSTR = "switch_mlp"


def mixed_predicate(bits, expert_bits, group_size, keep_fp=(),
                    expert_match=None):
    """An nn.quantize class_predicate: the expert stack at `expert_bits`,
    every other quantizable layer at `bits`, and layers whose path ends
    with one of `keep_fp` left full precision. A path is an expert's when
    `expert_match(path)` says so (default: it names `EXPERT_SUBSTR`).
    nn.quantize hands the predicate every submodule, norms included, so it
    gates on `to_quantized`, not on names."""
    keep_fp = tuple(keep_fp)
    if expert_match is None:
        def expert_match(path):
            return EXPERT_SUBSTR in path

    def predicate(path, mod):
        if not hasattr(mod, "to_quantized"):
            return False
        if keep_fp and path.endswith(keep_fp):
            return False
        b = expert_bits if expert_match(path) else bits
        return {"group_size": group_size, "bits": b}
    return predicate


def prefixed(w: dict, prefix: str) -> list:
    """[(key without `prefix`, value)] for the keys of `w` under it."""
    return [(k[len(prefix):], v) for k, v in w.items() if k.startswith(prefix)]


def fill(module, w: dict, prefix: str) -> None:
    """Fill `module` from the tensors of `w` under `prefix`."""
    module.update(tree_unflatten(prefixed(w, prefix)))


def read_recipe(path) -> dict:
    """The recipe a graft head's sidecar was saved with ({} without one)."""
    return json.loads(weight_files.metadata(path).get(RECIPE_KEY, "{}"))


def save_sidecar(path, flat: dict, recipe: dict, **meta) -> dict:
    """Write a graft head's sidecar: `flat` tensors, the recipe under
    RECIPE_KEY, and any further metadata."""
    mx.save_safetensors(str(path), flat, metadata={
        "format": "mlx", **meta, RECIPE_KEY: json.dumps(recipe)})
    return flat


class DraftHead:
    """A head that drafts through `_trunk(h_row, nxt_id, cache)` and
    projects to the vocabulary through `project(out)`."""

    def project(self, out):
        """The head's output activation -> logits."""
        raise NotImplementedError

    def draft_logits(self, h_row, nxt_id, cache=None, last_only=False):
        """(trunk hidden at t, token t+1) -> logits for token t+2.

        `last_only` advances the head over every position but projects only
        the last ([B, 1, V]): a step keeps only that row, and the lm_head
        matmul over the others was most of the head's draft time."""
        out = self._trunk(h_row, nxt_id, cache)
        return self.project(out[:, -1:] if last_only else out)

    def advance(self, h_row, nxt_id, cache):
        """Fill the head's cache for these positions without projecting to
        the vocabulary -- over a whole prompt the lm_head matmul would be
        the single largest cost of seeding."""
        self._trunk(h_row, nxt_id, cache)
        return cache

    def draft_hidden(self, h_row, nxt_id, cache=None):
        """`draft_logits` before the vocabulary projection: the head's
        output activation at each position."""
        return self._trunk(h_row, nxt_id, cache)


class GraftHead(DraftHead):
    """A head built from an upstream bf16 `mtp.*` graft and saved as a
    `vqlab_mtp` sidecar. Needs `core` (the trunk core), `tie` and
    `lm_head`, and names its sidecar-held modules in `_modules()` {sidecar
    prefix: module}. Hooks a head overrides: `KEEP_FP` and `expert_match`
    (the quantize recipe), `_quantized()` (the modules it quantizes),
    `_from_recipe` (construction from the recipe), `_sidecar_tensors`
    (tensors as read) and `_fill_rest` (what `_modules()` does not hold)."""

    #: path suffixes the quantize recipe keeps full precision
    KEEP_FP: tuple = ()
    #: path -> whether it is the expert stack's (None: `EXPERT_SUBSTR`)
    expert_match = None

    if TYPE_CHECKING:
        # every head is built from the trunk and its arch (`_from_recipe`)
        def __init__(self, model, arch) -> None: ...

    def _modules(self) -> dict:
        """{sidecar prefix: module} for the sidecar-held modules."""
        raise NotImplementedError

    def _quantized(self):
        """The modules the quantize recipe runs over, one pass each."""
        return self._modules().values()

    def _quantize(self, bits, group_size, expert_bits) -> None:
        """Apply the recipe (lazy: nothing evaluated)."""
        pred = mixed_predicate(bits, expert_bits, group_size, self.KEEP_FP,
                               type(self).expert_match)
        for m in self._quantized():
            nn.quantize(m, class_predicate=pred)

    def _params(self) -> list:
        """The arrays of the sidecar-held modules."""
        return [p for m in self._modules().values()
                for _, p in tree_flatten(m.parameters())]

    def quantize(self, bits=6, group_size=32, expert_bits=None):
        """Quantize the head: the expert stack at `expert_bits` (default
        `bits`), the rest at `bits`. This is the recipe `from_sidecar`
        replays, so changing it is a new head format."""
        self._quantize(bits, group_size,
                       bits if expert_bits is None else expert_bits)
        mx.eval(self._params())
        return self

    @classmethod
    def _from_recipe(cls, model, arch, _recipe: dict):
        """A fresh head for a sidecar saved with `recipe`."""
        return cls(model, arch)

    def _sidecar_tensors(self, w: dict) -> dict:
        """The sidecar's tensors as this head loads them."""
        return w

    def _fill_rest(self, w: dict) -> None:
        """Fill what `_modules()` does not hold."""

    @classmethod
    def from_sidecar(cls, model, arch, path):
        """Load a head from its sidecar: replay the saved quantize recipe
        so the packed shapes line up (a mixed-bit sidecar rebuilt as
        uniform gives every expert tensor the wrong shape), then fill."""
        recipe = read_recipe(path)
        head = cls._from_recipe(model, arch, recipe)
        w = head._sidecar_tensors(weight_files.load(path))
        bits, gs = recipe.get("bits"), recipe.get("group_size", 32)
        if bits:
            head._quantize(bits, gs, recipe.get("expert_bits") or bits)
        for name, mod in head._modules().items():
            fill(mod, w, name + ".")
        head._fill_rest(w)
        mx.eval(head._params())
        return head

    def project(self, out):
        """Through the trunk's lm_head (or its tied embedding)."""
        return (self.core.embed_tokens.as_linear(out) if self.tie
                else self.lm_head(out))

    @staticmethod
    def split_experts(k: str, v, out: dict) -> bool:
        """Put a fused expert tensor of the graft into `out` in the
        SwitchGLU layout -- the split the model's own sanitize applies to
        trunk layers. -> whether `k` was one."""
        if k.endswith("mlp.experts.gate_up_proj"):
            mid = v.shape[-2] // 2
            out[f"mlp.{EXPERT_SUBSTR}.gate_proj.weight"] = v[..., :mid, :]
            out[f"mlp.{EXPERT_SUBSTR}.up_proj.weight"] = v[..., mid:, :]
            return True
        if k.endswith("mlp.experts.down_proj"):
            out[f"mlp.{EXPERT_SUBSTR}.down_proj.weight"] = v
            return True
        return False

    @staticmethod
    def check_slots(slots: set, keys) -> list:
        """Refuse graft keys with no parameter slot. -> the slots the graft
        leaves unfilled, sorted."""
        keys = set(keys)
        unmatched = sorted(keys - slots)
        if unmatched:
            raise ValueError(f"{len(unmatched)} graft keys found no "
                             f"parameter slot, e.g. {unmatched[:4]}")
        return sorted(slots - keys)

    @staticmethod
    def slots(module, prefix: str = "") -> set:
        """The parameter paths of `module`, under `prefix`."""
        return {prefix + k for k, _ in tree_flatten(module.parameters())}


class PackedSidecar(ABC):
    """A head held as one module `m` whose sidecar is read off its packed
    tensors (no recipe metadata): `bind` shapes `m` to them and checks they
    match exactly. Subclasses name themselves (`LABEL`) and map keys between
    the sidecar and `m` (`to_module`, `to_sidecar`)."""

    LABEL = "head"
    #: the module the sidecar fills (set by the subclass)
    m: nn.Module
    #: the loaded trunk, as the loader returned it: its class leads to the
    #: runtime VQ experts run on (set by the subclass)
    model: nn.Module
    #: {sidecar path: geometry} of VQ experts, from the sidecar's metadata
    vq_modules: Mapping[str, dict] = MappingProxyType({})

    @staticmethod
    def own_names(own: dict, k: str, *, back: bool = False) -> str:
        """Rename `k` by `own` {sidecar name: module path} (or back)."""
        if back:
            return next((src for src, dst in own.items() if k == dst), k)
        return own.get(k, k)

    @abstractmethod
    def to_module(self, k: str) -> str:
        """The module parameter path of sidecar key `k`."""

    @abstractmethod
    def to_sidecar(self, k: str) -> str:
        """The sidecar key of module parameter path `k`."""

    def _check_keys(self, w: dict) -> None:
        """Refuse sidecar keys this head cannot hold (before renaming): none
        by default."""
        return

    def _prepare(self, mw: dict) -> None:
        """Swap modules the sidecar packs in a non-mlx format (before the
        quantize pass): VQ experts."""
        geometry = {self._vq_path(p): g for p, g in self.vq_modules.items()}
        vq_experts.swap(getattr(self, "model", None), self.m, mw, geometry,
                        self.LABEL)

    def _vq_path(self, path: str) -> str:
        """The module path of the VQ matrix the sidecar has at `path`."""
        return self.to_module(f"{path}.codes").removesuffix(".codes")

    def bind(self, w: dict) -> dict:
        """Shape this head to sidecar tensors and check it matches them
        exactly: every name, every shape. `w` maps sidecar keys to anything
        with a `.shape` -- arrays, or a header's shapes, so a file can be
        checked without loading it. Returns the same values under this
        module's parameter paths."""
        self._check_keys(w)
        mw = {self.to_module(k): v for k, v in w.items()}
        self._prepare(mw)

        def pred(path, mod):
            return packed.recipe(mw, path, mod) or False

        nn.quantize(self.m, class_predicate=pred)
        slots = dict(tree_flatten(self.m.parameters()))
        missing = sorted(set(slots) - set(mw))
        extra = sorted(set(mw) - set(slots))
        if missing or extra:
            raise ValueError(
                f"{self.LABEL} does not match the sidecar: missing "
                f"{missing[:4]} ({len(missing)}), unexpected {extra[:4]} "
                f"({len(extra)})")
        wrong = [(k, tuple(v.shape), tuple(slots[k].shape))
                 for k, v in mw.items()
                 if tuple(v.shape) != tuple(slots[k].shape)]
        if wrong:
            raise ValueError(f"{self.LABEL}: shape mismatch {wrong[:4]}")
        return mw

    def load_weights(self, w: dict):
        """Fill from sidecar tensors."""
        mw = self.bind(w)
        self.m.load_weights(list(mw.items()), strict=True)
        mx.eval(self.m.parameters())
        return self

    def tensors(self) -> dict:
        """This head's parameters under their sidecar names."""
        return {self.to_sidecar(k): v
                for k, v in tree_flatten(self.m.parameters())}

    def save(self, path) -> dict:
        """Write this head's sidecar (packed tensors; VQ experts' geometry
        in the metadata, no other recipe). -> them."""
        flat = self.tensors()
        meta = {"format": "mlx"}
        if self.vq_modules:
            meta["vq_modules"] = json.dumps({
                self.to_sidecar(f"{self._vq_path(p)}.codes")
                .removesuffix(".codes"): g
                for p, g in self.vq_modules.items()})
        mx.save_safetensors(str(path), flat, metadata=meta)
        return flat

    @classmethod
    def from_sidecar(cls, model, arch, path):
        """A head for `model` filled from the sidecar at `path`."""
        head = cls(model, arch)
        head.vq_modules = json.loads(
            weight_files.metadata(path).get("vq_modules") or "{}")
        return head.load_weights(weight_files.load(path))


class Markov(nn.Module):
    """A block drafter's Markov term: the previous id's rank-R embedding
    (`markov_w1`) projected back to the vocabulary (`markov_w2`)."""

    def __init__(self, V, R):
        super().__init__()
        self.markov_w1 = nn.Embedding(V, R)
        self.markov_w2 = nn.Linear(R, V, bias=False)


class Confidence(nn.Module):
    """A block drafter's confidence score: one logit per drafted position."""

    def __init__(self, n):
        super().__init__()
        self.proj = nn.Linear(n, 1, bias=False)


class BlockHead(PackedSidecar):
    """A block drafter (engine/mtp/block_loop.BlockBatch) held as stages
    `m.stages`, the last one carrying `markov_head` (Markov) and
    `confidence_head` (Confidence). The subclass gives `block_size` and
    `block(t, cache) -> (x [B, K, D], logits [B, K, V] before the Markov
    term)`; every sidecar key is under `mtp.`."""

    block_size: int

    def _bind_trunk(self, model, arch):
        """Bind to the loaded trunk and read the block its config names
        (`dspark_block_size`, `dspark_noise_token_id`,
        `dspark_target_layer_ids`) -> the trunk's args. A config without a
        block size has no block drafter."""
        text = text_model(model)
        core = text.model
        args = getattr(core, "args", None) or text.args
        if int(getattr(args, "dspark_block_size", 0) or 0) <= 0:
            raise ValueError(f"{self.LABEL}: the config has no "
                             "dspark_block_size; this trunk has no DSpark")
        self.model = text
        self.core = core
        self.arch = arch
        self.args = args
        self.block_size = int(args.dspark_block_size)
        self.noise_id = int(args.dspark_noise_token_id)
        self.targets = [int(i) for i in args.dspark_target_layer_ids or ()]
        return args

    def block_ids(self, t):
        """t [B], the token after the last committed position -> the
        block's input ids [B, K]: [t, noise, ..., noise]."""
        B = int(t.shape[0])
        return mx.concatenate(
            [t.reshape(B, 1).astype(mx.int32),
             mx.full((B, self.block_size - 1), self.noise_id,
                     dtype=mx.int32)], axis=1)

    def block(self, t, cache):
        raise NotImplementedError

    def _check_keys(self, w: dict) -> None:
        bad = [k for k in w if not k.startswith("mtp.")]
        if bad:
            raise ValueError(f"{self.LABEL}: {len(bad)} tensors "
                             f"outside 'mtp.', e.g. {bad[:3]}")

    def markov(self, prev):
        """prev [B] -> (logit bias [B, V] float32, embedding [B, R])."""
        mk = self.m.stages[-1].markov_head
        e = mk.markov_w1(prev.astype(mx.int32))
        w = mk.markov_w2
        if isinstance(w, nn.QuantizedLinear):
            return w(e).astype(mx.float32), e
        return e.astype(mx.float32) @ w.weight.astype(mx.float32).T, e

    def confidence(self, x, embeds):
        """x [B, K, D], embeds [B, K, R] -> [B, K] float32."""
        proj = self.m.stages[-1].confidence_head.proj
        z = mx.concatenate([x, embeds.astype(x.dtype)], axis=-1)
        if isinstance(proj, nn.QuantizedLinear):
            return proj(z).astype(mx.float32).squeeze(-1)
        return (z.astype(mx.float32)
                @ proj.weight.astype(mx.float32).T).squeeze(-1)

    def draft(self, t, cache, pick=None):
        """-> (ids [B, K + 1] with t first, logits [B, K, V] float32 with
        the Markov term, confidence [B, K]). `pick(k, logits_k) -> [B]`
        chooses each draft (argmax by default): the Markov term chains the
        block's drafts one by one."""
        x, base = self.block(t, cache)
        prev = t.astype(mx.int32)
        ids, rows, embeds = [prev], [], []
        for k in range(self.block_size):
            bias, e = self.markov(prev)
            row = base[:, k].astype(mx.float32) + bias
            prev = (mx.argmax(row, axis=-1) if pick is None
                    else pick(k, row)).astype(mx.int32)
            ids.append(prev)
            rows.append(row)
            embeds.append(e)
        return (mx.stack(ids, axis=1), mx.stack(rows, axis=1),
                self.confidence(x, mx.stack(embeds, axis=1)))


class ChainHead:
    """A one-token head (one with `chain_hidden`) drafting `block_size`
    tokens a step by chaining itself; block_loop.BlockBatch verifies them
    in one (k + 1)-wide forward.

    Its cache is the one-token head's, so its prompt cache entries are too:
    one row per committed position p, from (the trunk's hidden state at p,
    the token at p + 1), seeded and advanced from the trunk's real hidden
    states. The last row's output drafts the token after the next one; the
    batch carries it between steps (`hidden`, BlockBatch.draft_row). Each
    further draft runs the head's layer again on the previous draft's
    output and the token drafted from it, one position on (`chain_hidden`).
    Those rows are a branch: `draft` trims them off before it returns, so
    the cache never holds a position that was not committed."""

    def __init__(self, head, block_size: int):
        self.head = head
        self.block_size = int(block_size)
        #: the width of what the batch carries per row (BlockBatch.draft_row)
        self.carry_width = int(head.args.hidden_size)

    def advance(self, h_row, nxt_id, cache):
        """Commit rows without projecting: the one-token head's (seeding a
        prompt, a checkpoint's replay)."""
        return self.head.advance(h_row, nxt_id, cache)

    def hidden(self, h_row, nxt_id, cache):
        """Commit rows: (the trunk's hidden states [B, S, D], the token
        after each [B, S]) -> the head's output at each [B, S, D]."""
        return self.head.draft_hidden(h_row, nxt_id, cache)

    def draft(self, carried, cache, pick, n: int | None = None) -> None:
        """Draft n tokens (default `block_size`) after the committed ones.
        `carried` [B, D] is the head's output at the last committed row;
        `pick(k, logits [B, V] float32) -> [B]` chooses draft k (the batch's
        sampling). The chained rows are trimmed off `cache` however this
        ends."""
        n = self.block_size if n is None else n
        snap = snapshot([cache], copy=False)
        try:
            x = carried[:, None]
            prev = pick(0, self.head.project(x)[:, -1].astype(mx.float32))
            for k in range(1, n):
                x = self.head.chain_hidden(x, prev[:, None], cache)
                prev = pick(k, self.head.project(x)[:, -1].astype(mx.float32))
        finally:
            restore([cache], snap)


def window_block(head) -> bool:
    """A block drafter over a window of the trunk's own positions (DSpark,
    BlockHead): advanced over every prompt position from the layers it
    names, with no one-step lag. A one-token head, chained or not, is
    seeded one step behind (its row at p needs the token at p + 1)."""
    return bool(getattr(head, "block_size", 0)) \
        and not isinstance(head, ChainHead)
