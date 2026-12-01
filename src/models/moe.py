"""Hierarchical Vision MoE: a 4-level taxonomic cascade on a shared trunk.

Architecture (see docs/architecture-shared-trunk.md):

    image -> ONE MobileNetV4 trunk -> features z (B, D)
    z -> 4 global linear heads (order / family / genus / species), each row of
    a head being one class weight; a parent owns the contiguous child range
    [ranges[p], ranges[p+1]) of its head.

Level 1 (order) is the unmasked root head. Levels 2-4 mask each row to the
children of its ground-truth parent (invalid classes filled with a large
negative constant), so the hierarchical loss consumes the same
(B, n_classes_global) tensors as the original per-expert scatter design.

Two entry points:
- ``forward(x, targets)``: training. One trunk pass, masked heads.
- ``forward_mix(x_a, t_a, x_b, t_b)``: mixup/CutMix. One trunk pass over the
  concatenated batch, then the heads on each half.
- ``route(x)``: inference on a single image. Top-K order routing with
  threshold tau_order, per-level acceptance thresholds and early stopping:
  the deepest accepted level is the answer, with an explicit uncertainty flag.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .backbones import build_backbone
from .heads import CascadeHeads
from .router import prediction_entropy, topk_with_threshold
from .taxonomy import TaxonomyTree


@dataclass
class LevelPrediction:
    level: str  # "order" | "family" | "genus" | "species"
    index: int  # global class index at that level
    name: str
    prob: float
    entropy: float
    accepted: bool

    def __str__(self) -> str:  # pragma: no cover - display helper
        flag = "ok" if self.accepted else "REJECTED"
        return f"{self.level}={self.name} (p={self.prob:.2f}, {flag})"


@dataclass
class CascadeResult:
    """Result of routing one image through the cascade."""

    path: list[LevelPrediction] = field(default_factory=list)
    complete: bool = False  # species reached and accepted
    stop_level: str | None = None  # first rejected level, if any
    ambiguous_orders: bool = False  # Top-K order routing was triggered
    joint_prob: float = 0.0  # product of accepted-level probabilities

    @property
    def validated_path(self) -> list[LevelPrediction]:
        return [p for p in self.path if p.accepted]

    @property
    def last_valid(self) -> LevelPrediction | None:
        v = self.validated_path
        return v[-1] if v else None

    def describe(self) -> str:
        last = self.last_valid
        if last is None:
            return "Uncertain: even the order could not be validated."
        confirmed = " > ".join(p.name for p in self.validated_path)
        if self.complete:
            return f"Identified: {confirmed} (joint p={self.joint_prob:.2f})."
        return (
            f"Confirmed only to {last.level.upper()}: {confirmed}. "
            f"Stopped at level '{self.stop_level}' below the confidence threshold "
            f"(joint p={self.joint_prob:.2f})."
        )


class HierarchicalMoE(nn.Module):
    LEVELS = ("order", "family", "genus", "species")

    def __init__(
        self,
        tree: TaxonomyTree,
        backbone_name: str = "mnv4_small",
        width_mult: float = 1.0,
        tau_order: float = 0.85,
        tau_levels: tuple[float, float, float, float] = (0.85, 0.80, 0.70, 0.50),
        top_k_orders: int = 2,
        head_dim: int | None = None,
        head_dropout: float = 0.0,
        beam_width: int = 3,
        pooling: str = "gem",
        backbone_kwargs: dict | None = None,
    ):
        super().__init__()
        self.tree = tree
        self.tau_order = tau_order
        self.tau_levels = tuple(tau_levels)
        self.top_k_orders = top_k_orders
        self.beam_width = max(1, int(beam_width))
        self.backbone_name = backbone_name
        self.width_mult = width_mult
        self.head_dim = head_dim
        self.pooling = pooling
        self.backbone_kwargs = dict(backbone_kwargs or {})

        # Global label spaces (order -> family -> genus -> species). Children
        # of one parent are contiguous, matching CascadeHeads' ranges.
        self.order_names = tree.orders
        self.family_names = [f for o in self.order_names for f in tree.families_of(o)]
        self.genus_names = [
            g
            for o in self.order_names
            for f in tree.families_of(o)
            for g in tree.genera_of(f)
        ]
        self.species_names = [
            s
            for o in self.order_names
            for f in tree.families_of(o)
            for g in tree.genera_of(f)
            for s in tree.species_of(g)
        ]
        self.n_orders = len(self.order_names)
        self.n_families = len(self.family_names)
        self.n_genera = len(self.genus_names)
        self.n_species = len(self.species_names)

        # ONE trunk for the whole cascade (was: one full backbone per parent).
        trunk_kwargs = dict(self.backbone_kwargs)
        if not backbone_name.startswith("timm:"):
            trunk_kwargs.setdefault("pooling", pooling)
        self.trunk = build_backbone(
            backbone_name, width_mult=width_mult, **trunk_kwargs
        )
        self.heads = CascadeHeads(
            feature_dim=self.trunk.out_channels,
            sizes={
                "order": self.n_orders,
                "family": self.n_families,
                "genus": self.n_genera,
                "species": self.n_species,
            },
            children_per_parent={
                "family": [len(tree.families_of(o)) for o in self.order_names],
                "genus": [len(tree.genera_of(f)) for f in self.family_names],
                "species": [len(tree.species_of(g)) for g in self.genus_names],
            },
            head_dim=head_dim,
            dropout=head_dropout,
        )

        self._level_index = {
            "order": {name: i for i, name in enumerate(self.order_names)},
            "family": {name: i for i, name in enumerate(self.family_names)},
            "genus": {name: i for i, name in enumerate(self.genus_names)},
            "species": {name: i for i, name in enumerate(self.species_names)},
        }

    def config(self) -> dict:
        """Constructor arguments needed to rebuild this exact architecture."""
        return {
            "backbone_name": self.backbone_name,
            "width_mult": self.width_mult,
            "tau_order": self.tau_order,
            "tau_levels": list(self.tau_levels),
            "top_k_orders": self.top_k_orders,
            "head_dim": self.head_dim,
            "head_dropout": self.heads.dropout.p if hasattr(self.heads.dropout, "p") else 0.0,
            "beam_width": self.beam_width,
            "pooling": self.pooling,
            "backbone_kwargs": self.backbone_kwargs,
        }

    def preprocessing(self) -> dict:
        """Image preprocessing embedded in the exported trunk."""
        trunk = self.trunk
        mean = getattr(trunk, "input_mean", None)
        std = getattr(trunk, "input_std", None)
        return {
            "input_range": [0.0, 1.0],
            "color": "RGB",
            "resize": "resize_center_crop",
            "mean": mean.flatten().tolist() if mean is not None else None,
            "std": std.flatten().tolist() if std is not None else None,
        }

    # --------------------------------------------------------------- training

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Trunk forward: images (B, 3, H, W) -> features (B, D)."""
        return self.trunk(x)

    def forward_features(
        self, x: torch.Tensor, targets: dict[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Training forward pass returning ``(logits, features)``.

        The features are exposed for feature distillation without a second
        trunk pass.
        """
        z = self.features(x)
        return self.heads(z, targets), z

    def forward(
        self, x: torch.Tensor, targets: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Training forward pass (one trunk pass).

        ``targets`` maps each level to a (B,) LongTensor of *global* class
        indices; the ground-truth parent masks levels 2-4. Returns per-level
        logits (B, n_classes_global).
        """
        return self.heads(self.features(x), targets)

    def forward_mix_features(
        self,
        x_a: torch.Tensor,
        targets_a: dict[str, torch.Tensor],
        x_b: torch.Tensor,
        targets_b: dict[str, torch.Tensor],
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        """Mixup forward returning ``(logits_a, logits_b, features_a, features_b)``.

        ONE trunk pass over the concatenated batch, then the heads applied to
        each half with its own targets. The features are exposed for feature
        distillation.
        """
        z = self.features(torch.cat([x_a, x_b], dim=0))
        z_a, z_b = z.chunk(2, dim=0)
        return self.heads(z_a, targets_a), self.heads(z_b, targets_b), z_a, z_b

    def forward_mix(
        self,
        x_a: torch.Tensor,
        targets_a: dict[str, torch.Tensor],
        x_b: torch.Tensor,
        targets_b: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Mixup forward: ONE trunk pass over the concatenated batch, then the
        heads applied to each half with its own targets."""
        logits_a, logits_b, _z_a, _z_b = self.forward_mix_features(
            x_a, targets_a, x_b, targets_b
        )
        return logits_a, logits_b

    # --------------------------------------------------------------- inference

    @torch.no_grad()
    def route(
        self,
        x: torch.Tensor,
        tau_order: float | None = None,
        tau_levels: tuple[float, ...] | None = None,
        top_k_orders: int | None = None,
        beam_width: int | None = None,
    ) -> CascadeResult:
        """Route a single image (1,3,H,W) through the cascade.

        Beam search runs at every level, not only on the order. The trunk is
        shared and lower-level heads are sliced, so a width-3 beam costs a few
        extra small matmuls instead of extra backbone passes. This is what
        lets a wrong early parent be recovered later.
        """
        if x.dim() == 4:
            if x.size(0) != 1:
                raise ValueError("route() expects a single image; use forward() for batches")
        elif x.dim() == 3:
            x = x.unsqueeze(0)
        tau_order = self.tau_order if tau_order is None else tau_order
        tau = self.tau_levels if tau_levels is None else tuple(tau_levels)
        k = self.top_k_orders if top_k_orders is None else int(top_k_orders)
        bw = self.beam_width if beam_width is None else max(1, int(beam_width))

        # One trunk pass: every beam path reuses the same features.
        z = self.features(x)

        if self.heads.order is not None:
            order_logits = self.heads.order_logits(z)
            order_probs = torch.softmax(
                order_logits / max(self.heads.temperature("order"), 1e-6), dim=-1
            )[0]
            dec = topk_with_threshold(order_probs, tau_order, max(k, bw))
            ambiguous = (not dec.confident) and k > 1
            # Explore more than the old top-k only when the beam asks for it;
            # keep top_k_orders as a minimum when the order is ambiguous.
            n_candidates = min(
                max(bw, k if ambiguous else 1), self.n_orders
            )
            candidates = list(
                zip(dec.indices[:n_candidates], dec.probs[:n_candidates])
            )
        else:
            # Single order: pass through with certainty (prob 1.0, entropy 0).
            order_probs = torch.ones(1, device=x.device)
            candidates = [(torch.tensor(0, device=x.device), 1.0)]
            ambiguous = False

        terminals: list[CascadeResult] = []
        beam: list[CascadeResult] = []
        for order_idx, order_p in candidates:
            res = CascadeResult(joint_prob=float(order_p))
            idx = int(order_idx)
            pred = LevelPrediction(
                "order", idx, self.order_names[idx], float(order_p),
                prediction_entropy(order_probs), float(order_p) >= tau[0],
            )
            res.path.append(pred)
            if pred.accepted:
                beam.append(res)
            else:
                res.stop_level = "order"
                terminals.append(res)

        if not beam:
            return self._best_terminal(terminals, ambiguous)

        # Descend: at each level the parent is the accepted child's *global*
        # index (heads' ranges are indexed by global parent index).
        for level, tau_level in (
            ("family", tau[1]),
            ("genus", tau[2]),
            ("species", tau[3]),
        ):
            next_beam: list[CascadeResult] = []
            for res in beam:
                parent_idx = res.path[-1].index
                start, end = self.heads.child_range(level, parent_idx)
                if end - start == 1:
                    # Single child: deterministic pass-through (prob 1.0).
                    child = LevelPrediction(
                        level, start, getattr(self, f"{level}_names")[start],
                        1.0, 0.0, True,
                    )
                    nxt = self._clone_result(res)
                    nxt.path.append(child)
                    next_beam.append(nxt)
                    continue
                logits = self.heads.child_logits(z, level, parent_idx)[0]
                probs = torch.softmax(
                    logits / max(self.heads.temperature(level), 1e-6), dim=-1
                )
                k_children = min(bw, probs.numel())
                top_p, top_i = probs.topk(k_children)
                for child_p, child_local in zip(top_p.tolist(), top_i.tolist()):
                    child_idx = start + int(child_local)
                    accepted = child_p >= tau_level
                    child = LevelPrediction(
                        level, child_idx, getattr(self, f"{level}_names")[child_idx],
                        float(child_p), prediction_entropy(probs), accepted,
                    )
                    nxt = self._clone_result(res)
                    nxt.path.append(child)
                    if accepted:
                        nxt.joint_prob = res.joint_prob * float(child_p)
                        next_beam.append(nxt)
                    else:
                        nxt.stop_level = level
                        terminals.append(nxt)
            if not next_beam:
                return self._best_terminal(terminals, ambiguous)
            next_beam.sort(key=lambda r: (r.joint_prob, len(r.path)), reverse=True)
            beam = next_beam[:bw]

        for res in beam:
            res.complete = True
            terminals.append(res)
        return self._best_terminal(terminals, ambiguous)

    @staticmethod
    def _clone_result(res: CascadeResult) -> CascadeResult:
        return CascadeResult(
            path=list(res.path),
            complete=res.complete,
            stop_level=res.stop_level,
            ambiguous_orders=res.ambiguous_orders,
            joint_prob=res.joint_prob,
        )

    @staticmethod
    def _best_terminal(
        terminals: list[CascadeResult], ambiguous: bool
    ) -> CascadeResult:
        if not terminals:
            raise RuntimeError("route() produced no candidate path")
        # A rejected branch keeps its parent's joint probability, so sorting by
        # joint alone always prefers "stop here" over an accepted child. Prefer
        # the deepest validated path first, then the joint probability.
        best = max(
            terminals,
            key=lambda r: (
                len(r.validated_path),
                r.complete,
                r.stop_level is None,
                r.joint_prob,
                len(r.path),
            ),
        )
        best.ambiguous_orders = ambiguous
        return best

    # ----------------------------------------------------------------- export

    def export_modules(self):
        """Yield (name, module) pairs for ONNX/TFLite export.

        The cascade cannot be a single static graph (head selection is data
        dependent), but the shared trunk collapses the payload to 5 modules:
        the trunk (image -> features) plus one head per level (features ->
        that level's global logits). The child ranges needed to slice heads
        on-device live in the export manifest.
        """
        yield "trunk", self.trunk
        for level in ("order", "family", "genus", "species"):
            if level == "order" and self.heads.order is None:
                continue  # single-order tree: nothing to route
            yield f"head_{level}", self.heads.export_head(level)
