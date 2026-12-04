"""The two speech models loaded from their folders: Whisper (the speech
model a `serve` process holds) and the Qwen3 forced aligner, found by its
repo id in the model stores discovery already reads. Nothing here
downloads: a model that is not on disk is not found."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: The aligner Scout ran: 4-bit measured equal to 8-bit at a 120 s window
#: (4.6 % against 4.5 % wrong-token, 0.070 s against 0.067 s mean error)
#: for 0.3 GB less.
ALIGNER_REPO = "mlx-community/Qwen3-ForcedAligner-0.6B-4bit"


def load_whisper(path: str) -> Any:
    """The Whisper model at `path` (config.json and weights.safetensors or
    weights.npz, mlx-community's layout), in float16 as mlx-whisper
    decodes by default."""
    import mlx.core as mx

    from .whisper.architecture.load_models import load_model
    return load_model(path, dtype=mx.float16)


def find_aligner() -> Path | None:
    """The aligner's folder in this machine's model stores, or None."""
    from knurlogic.machine.discover import find_named
    found = find_named(ALIGNER_REPO)
    return Path(found[0].path) if found else None


def load_aligner(path: Path) -> Any:
    """The forced aligner at `path`: its config, its weights (quantised
    where the config says so, on the layers that carry scales), and its
    tokenizer and feature extractor (transformers, the files its repo
    ships) -- what mlx-audio's load_model does for this model."""
    import mlx.core as mx
    from mlx import nn

    from knurlogic.engine.model import weight_files

    from .qwen3_aligner.architecture.qwen3_forced_aligner import (
        ForcedAlignerConfig,
        ForcedAlignerModel,
    )
    raw = json.loads((path / "config.json").read_text())
    model = ForcedAlignerModel(ForcedAlignerConfig.from_dict(raw))
    weights: dict = {}
    for f in sorted(path.glob("*.safetensors")):
        weights.update(weight_files.load(f))
    weights = model.sanitize(weights)
    quant = raw.get("quantization")
    if quant:
        nn.quantize(model, group_size=quant["group_size"], bits=quant["bits"],
                    class_predicate=lambda p, m: hasattr(m, "to_quantized")
                    and f"{p}.scales" in weights)
    model.load_weights(list(weights.items()), strict=False)
    mx.eval(model.parameters())
    model.eval()
    logger.info("forced aligner loaded: %s", path)
    return ForcedAlignerModel.post_load_hook(model, path)
