"""A drafting head's VQ expert matrices: `<m>.codes` / `<m>.codebook` /
`<m>.vq_scales` in a sidecar in place of a packed weight, the format the
trunk's own VQ experts use. They run on the classes of the runtime the
artifact ships (its model.py), found through the loaded trunk; knurlogic
carries no VQ runtime of its own.

A module's geometry is the sidecar's `vq_modules` metadata where it has one
(config.json's record: experts, out, in, k, dim, group, pack_bits, by_input),
else read off the tensors' shapes, which only plain codes and packed
ceil(log2 K)-bit fields allow: a trellis code's fields are narrower.
"""
from __future__ import annotations

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_unflatten

FIELDS = ("codes", "codebook", "vq_scales")


def runtime_class(model, name: str, label: str):
    """`name` from the bundled runtime `model` was loaded with: the module
    globals its class's own methods run in (mlx-lm executes a model_file
    without registering it in sys.modules)."""
    for cls in type(model).__mro__:
        for v in vars(cls).values():
            g = getattr(v, "__globals__", None)
            if g is not None and name in g:
                return g[name]
    raise ValueError(
        f"{label}: its routed experts are VQ (.codes/.vq_scales) but the "
        f"trunk was not loaded through a bundled VQ runtime that has them "
        f"(no {name} beside its Model class)")


def _codes(width: int, geo: dict) -> tuple:
    """(entries, dtype) of a row of codes over `width` values: packed
    `pack_bits`-wide fields in uint32 words, or one code an entry."""
    n = width // geo["dim"]
    if bits := geo.get("pack_bits", 0):
        return (n + 31) // 32 * bits, mx.uint32
    return n, (mx.uint8 if geo["k"] <= 256 else mx.uint16)


def _module(model, geo: dict, label: str) -> nn.Module:
    """An empty module of `geo`, as the runtime builds the trunk's."""
    by_input = bool(geo.get("by_input"))
    cls = runtime_class(
        model, "VQSwitchByInput" if by_input else "VQSwitchLinear", label)
    # stored by input, a row of codes is an input's and spans the outputs
    rows, width = ((geo["in"], geo["out"]) if by_input
                   else (geo["out"], geo["in"]))
    n, dtype = _codes(width, geo)
    bits = geo.get("pack_bits", 0)
    return cls(mx.zeros((geo["experts"], rows, n), dtype=dtype),
               mx.zeros((geo["k"], geo["dim"]), dtype=mx.float16),
               mx.zeros((geo["experts"], rows, width // geo["group"]),
                        dtype=mx.float16),
               group_size=geo["group"], pack_bits=bits,
               in_features=geo["in"] if bits else None)


def _geometry(w: dict, path: str, mod) -> dict:
    """The geometry of the VQ tensors at `path`, from their shapes and those
    of the dense skeleton `mod` (experts, out, in) they replace."""
    codes, codebook, scales = (w.get(f"{path}.{f}") for f in FIELDS)
    if codes is None or codebook is None or scales is None:
        raise ValueError(f"{path}: VQ needs .codes, .codebook and "
                         f".vq_scales together")
    shape = getattr(getattr(mod, "weight", None), "shape", ())
    if len(shape) != 3:
        raise ValueError(f"{path}: VQ tensors on a module that is not a "
                         f"switch (expert) linear")
    E, OUT, IN = (int(n) for n in shape)
    K, dim = (int(n) for n in codebook.shape)
    groups = int(scales.shape[-1])
    if groups <= 0 or IN % groups or IN % dim:
        raise ValueError(f"{path}: in={IN} does not divide into "
                         f"{groups} scale groups of dim-{dim} codes")
    geo = {"experts": E, "out": OUT, "in": IN, "k": K, "dim": dim,
           "group": IN // groups}
    packed = {**geo, "pack_bits": (K - 1).bit_length()}
    width = int(codes.shape[-1])
    for g in (packed, geo):
        if width == _codes(IN, g)[0]:
            return g
    raise ValueError(f"{path}: codes rows are {width} wide; in={IN} at dim "
                     f"{dim} is {_codes(IN, packed)[0]} packed "
                     f"{packed['pack_bits']}-bit words or {IN // dim} codes")


def swap(model, module: nn.Module, w: dict, geometry: dict,
         label: str) -> None:
    """Put a runtime module at every path of `module` whose tensors in `w`
    are VQ, shaped by `geometry` {path: record} or, for a path it does not
    name, by the tensors. A tensor of another shape then fails bind's check."""
    vq = {path: mod for path, mod in module.named_modules()
          if any(f"{path}.{f}" in w for f in FIELDS)}
    if vq:
        module.update_modules(tree_unflatten([
            (path, _module(model, geometry.get(path)
                           or _geometry(w, path, mod), label))
            for path, mod in vq.items()]))
