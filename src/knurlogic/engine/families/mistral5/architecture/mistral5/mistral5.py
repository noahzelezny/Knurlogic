import mlx.core as mx
import mlx.nn as nn

from .config import ModelConfig
from .language import LanguageModel
from .vision import VisionModel
from .weights import sanitize_consolidated


class PatchMerger(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.vision_config.hidden_size
        self.patch = config.vision_config.patch_size
        self.merge = config.spatial_merge_size
        self.merging_layer = nn.Linear(d * self.merge**2, d, bias=False)

    def __call__(self, features, image_sizes):
        s = self.merge
        d = features.shape[-1]
        parts = []
        start = 0
        for height, width in image_sizes:
            h, w = height // self.patch, width // self.patch
            grid = features[0, start : start + h * w].reshape(h // s, s, w // s, s, d)
            parts.append(grid.transpose(0, 2, 4, 1, 3).reshape(-1, d * s * s))
            start += h * w
        return self.merging_layer(mx.concatenate(parts))


class Adapter(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.text_config.hidden_size
        self.w_in = nn.Linear(config.vision_config.hidden_size, d, bias=False)
        self.w_out = nn.Linear(d, d, bias=False)

    def __call__(self, x):
        return self.w_out(nn.gelu_approx(self.w_in(x)))


class ImageTower(nn.Module):
    """Pixels to rows of the text model's width: the Pixtral encoder, its
    norm, the patch merger and the adapter."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.vision_tower = VisionModel(config.vision_config)
        self.pre_mm_projector_norm = nn.RMSNorm(
            config.vision_config.hidden_size, eps=config.vision_config.rms_norm_eps
        )
        self.patch_merger = PatchMerger(config)
        self.vision_language_adapter = Adapter(config)

    def __call__(self, pixel_values, image_sizes=None):
        if pixel_values.ndim == 3:
            pixel_values = pixel_values[None]
        if image_sizes is None:
            image_sizes = [pixel_values.shape[-2:]] * pixel_values.shape[0]
        elif isinstance(image_sizes, mx.array):
            image_sizes = image_sizes.tolist()
        features, _ = self.vision_tower(
            pixel_values.transpose(0, 2, 3, 1), image_sizes=image_sizes
        )
        merged = self.patch_merger(self.pre_mm_projector_norm(features), image_sizes)
        return self.vision_language_adapter(merged)


class Model(nn.Module):
    """The text model. `ImageTower` is loaded apart from it."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config.text_config)

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def __call__(
        self,
        input_ids,
        cache=None,
        input_embeddings=None,
        mask=None,
        **kwargs,
    ):
        return self.language_model(
            input_ids,
            cache=cache,
            input_embeddings=input_embeddings,
            mask=mask,
            **kwargs,
        )

    def sanitize(self, weights):
        return sanitize_consolidated(weights, self.config)
