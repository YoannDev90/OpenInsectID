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


def load_bioclip_teacher(pretrained: str = "imageomics/bioclip",
                         device: str | torch.device = "cpu") -> nn.Module:
    """Load a frozen BioCLIP image encoder as a distillation teacher.

    Requires the optional ``transformers`` + ``torch`` dependencies:
        pip install transformers

    The returned module maps images to a contrastive embedding space; use its
    visual projection output as the teacher signal. Adjust the attribute path
    if you swap in a different BioCLIP checkpoint.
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
    return BioCLIPWrapper(model)


class BioCLIPWrapper(nn.Module):
    """Expose BioCLIP's pooled visual embedding as (B, D) teacher logits proxy.

    Adapts to common BioCLIP HF layouts (``vision_model`` / ``model.vision_model``
    / direct ``get_image_features``).
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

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
        return self._features(pixel_values)
