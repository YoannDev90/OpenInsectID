"""Knowledge Distillation from a BioCLIP teacher into the shared trunk.

Section 2.2 of the plan: transfer BioCLIP's biologically-informed visual
features (pretrained on the iNaturalist tree of life) into the compact
edge-bound cascade. ``FeatureDistillationLoss`` matches a learned projection of
the trunk embedding to the frozen teacher embedding; ``DistillationLoss`` is
the logit-KD alternative.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """KD = T^2 * KL(student_T || teacher_T), optionally blended with hard CE.

    Args:
        temperature: softmax temperature T (higher = softer targets).
        alpha: weight of the KD term vs. the hard-label CE term
            (1.0 = pure distillation, 0.0 = pure supervised).
    """

    def __init__(self, temperature: float = 4.0, alpha: float = 0.5):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.temperature = temperature
        self.alpha = alpha

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t = self.temperature
        # kl_div's default log_target=False expects probabilities, not
        # log-probabilities; passing log_softmax(teacher) here yields NaN.
        kd = F.kl_div(
            F.log_softmax(student_logits / t, dim=-1),
            F.softmax(teacher_logits / t, dim=-1),
            reduction="batchmean",
        ) * (t * t)
        if target is None or self.alpha >= 1.0:
            return self.alpha * kd
        ce = F.cross_entropy(student_logits, target, ignore_index=-100)
        return self.alpha * kd + (1.0 - self.alpha) * ce


class FeatureDistillationLoss(nn.Module):
    """Match student trunk features to a frozen teacher embedding space.

    A small linear projection maps the student feature dimension to the
    teacher's embedding dimension; the loss is cosine distance (default) or
    MSE. The teacher output is detached, so gradients flow only into the
    student trunk and the projection.
    """

    def __init__(
        self,
        student_dim: int,
        teacher_dim: int,
        mode: str = "cosine",
    ):
        super().__init__()
        if mode not in ("cosine", "mse"):
            raise ValueError("mode must be 'cosine' or 'mse'")
        self.proj = nn.Linear(student_dim, teacher_dim, bias=False)
        self.mode = mode

    def forward(
        self, student_features: torch.Tensor, teacher_features: torch.Tensor
    ) -> torch.Tensor:
        projected = self.proj(student_features)
        teacher = teacher_features.detach().to(projected.dtype)
        if self.mode == "cosine":
            return (1.0 - F.cosine_similarity(projected, teacher, dim=-1)).mean()
        return F.mse_loss(projected, teacher)


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def load_bioclip_teacher(pretrained: str = "imageomics/bioclip",
                         device: str | torch.device = "cpu") -> nn.Module:
    """Load a frozen BioCLIP image encoder as a distillation teacher.

    Requires the optional ``transformers`` + ``torch`` dependencies:
        pip install transformers

    The returned module maps ``[0, 1]`` images to a contrastive embedding
    space; it owns CLIP resize + normalization so the trainer can pass the
    same tensors it gives the student.
    """
    try:
        from transformers import AutoModel
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError(
            "BioCLIP teacher requires 'transformers': pip install transformers"
        ) from e
    model = AutoModel.from_pretrained(pretrained)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    mean, std, image_size = CLIP_MEAN, CLIP_STD, 224
    try:  # use the checkpoint's processor when available
        from transformers import AutoImageProcessor

        proc = AutoImageProcessor.from_pretrained(pretrained)
        mean = tuple(getattr(proc, "image_mean", mean))
        std = tuple(getattr(proc, "image_std", std))
        crop = getattr(proc, "crop_size", None) or getattr(proc, "size", None)
        if isinstance(crop, dict):
            image_size = int(
                crop.get("height") or crop.get("shortest_edge") or image_size
            )
        elif isinstance(crop, int):
            image_size = crop
    except Exception:  # noqa: BLE001 - processor is optional/best-effort
        pass
    return BioCLIPWrapper(
        model, mean=mean, std=std, image_size=image_size
    )


class BioCLIPWrapper(nn.Module):
    """Expose BioCLIP's pooled visual embedding as (B, D) teacher features.

    Adapts to common BioCLIP HF layouts (``vision_model`` / ``model.vision_model``
    / direct ``get_image_features``) and applies the CLIP preprocessing that
    those models expect.
    """

    def __init__(
        self,
        model: nn.Module,
        mean: tuple[float, ...] = CLIP_MEAN,
        std: tuple[float, ...] = CLIP_STD,
        image_size: int = 224,
    ):
        super().__init__()
        self.model = model
        self.image_size = int(image_size)
        self.register_buffer("input_mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("input_std", torch.tensor(std).view(1, 3, 1, 1))

    def _features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        m = self.model
        if hasattr(m, "get_image_features"):
            return m.get_image_features(pixel_values=pixel_values)
        vision = getattr(m, "vision_model", None) or getattr(m, "model", m)
        out = vision(pixel_values=pixel_values)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        return out.last_hidden_state[:, 0]

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.shape[-2:] != (self.image_size, self.image_size):
            pixel_values = F.interpolate(
                pixel_values, size=(self.image_size, self.image_size),
                mode="bicubic", align_corners=False, antialias=True,
            )
        return self._features(
            (pixel_values - self.input_mean) / self.input_std
        )
