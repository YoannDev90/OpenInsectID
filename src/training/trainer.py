"""Minimal hierarchical trainer for the Vision MoE.

Designed to be driven from a Kaggle notebook: build the tree from the manifest,
construct the model + loss, and call ``Trainer.fit``. Supports:
- per-level hierarchical loss (CE for order/family, Focal for genus/species)
  plus the taxonomic cost-matrix penalty,
- optional Mixup/CutMix,
- optional feature distillation from a supplied teacher (BioCLIP or any
  embedding model),
- gradient clipping, cosine LR, AMP on GPU,
- accuracy at each level and end-to-end path accuracy,
- bit-exact resumable training: checkpoints carry every RNG stream (torch,
  CUDA, Python, numpy) and the trainer defaults to deterministic algorithms,
  so an interrupted + resumed run is indistinguishable from an uninterrupted
  one.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..models.moe import HierarchicalMoE
from .augment import mixup_cutmix_batch
from .distillation import FeatureDistillationLoss
from .losses import CombinedTaxonomicLoss


def _numpy_rng_state() -> list:
    """numpy RNG state as plain weights_only-safe types."""
    st = np.random.get_state()
    return [str(st[0]), st[1].tolist(), int(st[2]), int(st[3]), float(st[4])]


def _set_numpy_rng_state(st: list) -> None:
    np.random.set_state(
        (st[0], np.asarray(st[1], dtype=np.uint32), int(st[2]), int(st[3]), float(st[4]))
    )


@dataclass
class TrainConfig:
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    # Fine-grained insects: Mixup/CutMix often creates impossible morphologies.
    # Keep it off by default; enable only after an ablation.
    mixup_alpha: float = 0.0  # 0 disables
    mixup_prob: float = 0.5
    # More balanced than the old (8,4,2,1), which could starve the species head.
    level_weights: tuple = (2.0, 2.0, 2.0, 1.0)
    focal_gamma: float = 2.0
    focal_alpha: float = 1.0
    lambda_cost: float = 1.0
    # Feature distillation from a frozen teacher (0 disables). The teacher must
    # return a (B, D) embedding tensor for the batch of images.
    distill_weight: float = 0.0
    distill_mode: str = "cosine"  # cosine | mse
    distill_image_size: int = 224
    image_size: int = 256
    class_balanced: bool = False
    class_balance_power: float = 0.5
    use_amp: bool = True
    log_every: int = 50
    device: str = "cuda"
    # Bit-exact reproducibility (and therefore bit-exact resumes): fixed
    # cudnn algorithms + strict deterministic ops. Off = faster but
    # run-to-run differences possible on CUDA.
    deterministic: bool = True
    # Chunked / resumable training (0 or "" disables each mechanism):
    ckpt_dir: str = ""        # where last.pt is written periodically
    ckpt_every: int = 5       # save every N completed epochs
    max_minutes: float = 0.0  # wall-clock budget per run (stop cleanly at 0)


@dataclass
class EpochStats:
    loss: float = 0.0
    acc_order: float = 0.0
    acc_family: float = 0.0
    acc_genus: float = 0.0
    acc_species: float = 0.0
    macro_order: float = 0.0
    macro_family: float = 0.0
    macro_genus: float = 0.0
    macro_species: float = 0.0
    top5_species: float = 0.0
    seconds: float = 0.0
    terms: dict = field(default_factory=dict)


class Trainer:
    def __init__(
        self,
        model: HierarchicalMoE,
        config: TrainConfig,
        teacher: nn.Module | None = None,
    ):
        self.model = model
        self.cfg = config
        self.device = torch.device(
            config.device if torch.cuda.is_available() or config.device == "cpu" else "cpu"
        )
        # Determinism must be configured before the first CUDA matmul so the
        # cuBLAS workspace and cudnn algorithm choices are pinned: identical
        # runs (and resumed runs) then produce bit-identical weights.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(config.deterministic)
        torch.backends.cudnn.deterministic = config.deterministic
        torch.backends.cudnn.benchmark = False
        self.model.to(self.device)
        self.teacher = teacher
        self.distill: FeatureDistillationLoss | None = None
        if teacher is not None:
            teacher.to(self.device).eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            if config.distill_weight > 0:
                # Probe the teacher once to learn its embedding dimension. The
                # projection is part of the optimizer from the start, so a
                # checkpoint restores a complete optimizer state.
                with torch.no_grad():
                    probe = torch.zeros(
                        1, 3, config.distill_image_size, config.distill_image_size,
                        device=self.device,
                    )
                    teacher_out = teacher(probe)
                if not torch.is_tensor(teacher_out):
                    raise TypeError(
                        "distillation teacher must return a (B, D) tensor; "
                        f"got {type(teacher_out).__name__}"
                    )
                self.distill = FeatureDistillationLoss(
                    model.heads.feature_dim,
                    int(teacher_out.size(-1)),
                    mode=config.distill_mode,
                ).to(self.device)
        # species_paths for the cost matrix, aligned with the model label space.
        from .losses import TaxonomicCostMatrix

        self.cost_matrix = TaxonomicCostMatrix(
            torch.zeros(model.n_species, 4, dtype=torch.long)
        ).build_from_tree(model)
        self.loss_fn = CombinedTaxonomicLoss(
            level_weights=config.level_weights,
            focal_gamma=config.focal_gamma,
            focal_alpha=config.focal_alpha,
            lambda_cost=config.lambda_cost,
        )
        # Both loss paths share ONE matrix: the mixup branch calls
        # self.cost_matrix directly, the plain branch goes through loss_fn
        # (whose own matrix would otherwise stay None and silently drop the
        # lambda_cost term). Move it with the model so buffers follow to CUDA.
        self.loss_fn.cost_matrix = self.cost_matrix
        self.loss_fn.to(self.device)
        self.cost_matrix.to(self.device)
        params = list(model.parameters())
        if self.distill is not None:
            params += list(self.distill.parameters())
        self.optimizer = torch.optim.AdamW(
            params, lr=config.lr, weight_decay=config.weight_decay
        )
        self.scaler = torch.amp.GradScaler(
            enabled=config.use_amp and self.device.type == "cuda"
        )
        # Epoch index fit() starts from; raised by load_checkpoint().
        self.start_epoch = 0

    def save_checkpoint(self, path: str | Path, epoch: int) -> Path:
        """Persist everything needed to resume after ``epoch`` (exclusive).

        Besides model/optimizer/scaler state, every RNG stream active during
        training (torch CPU, CUDA, Python ``random``, numpy) is captured —
        restoring them on resume makes the continuation bit-identical to an
        uninterrupted run.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rng = {
            "torch": torch.get_rng_state(),
            "python": random.getstate(),
            "numpy": _numpy_rng_state(),
        }
        if torch.cuda.is_available():
            rng["cuda"] = torch.cuda.get_rng_state_all()
        torch.save(
            {
                "model": self.model.state_dict(),
                "model_config": self.model.config(),
                "image_size": self.cfg.image_size,
                "calibration": getattr(self.model, "calibration_report", None),
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(),
                "distill": (
                    self.distill.state_dict() if self.distill is not None else None
                ),
                "epoch": int(epoch),
                "rng": rng,
            },
            path,
        )
        return path

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore a checkpoint saved by :meth:`save_checkpoint`.

        Returns the epoch index ``fit()`` will resume from. RNG streams are
        restored last so training continues exactly where it left off;
        checkpoints without RNG state (older format) still load.

        A checkpoint whose parameter names predate the shared-trunk
        architecture (or otherwise mismatch) cannot resume: a clear message is
        printed and 0 is returned (train from scratch) instead of raising, so
        a stale mounted checkpoints dataset doesn't crash the run. Shape
        mismatches on matching names still raise: resuming with a different
        taxonomy is a real configuration error, not a stale-format one.
        """
        ckpt = torch.load(path, map_location="cpu")
        sd = ckpt["model"]
        try:
            self.model.load_state_dict(sd)
        except RuntimeError:
            # Decide missing/unexpected keys (old format) from shape errors.
            model_keys, ckpt_keys = set(self.model.state_dict()), set(sd)
            if model_keys == ckpt_keys:
                raise  # same names, different shapes: wrong tree/config
            print(
                f"checkpoint {path} is from an incompatible architecture "
                f"({len(ckpt_keys - model_keys)} obsolete / "
                f"{len(model_keys - ckpt_keys)} missing tensors): "
                "training from scratch"
            )
            self.start_epoch = 0
            return 0
        if ckpt.get("calibration") is not None:
            self.model.calibration_report = ckpt["calibration"]
        distill_state = ckpt.get("distill")
        if self.distill is not None and distill_state is not None:
            self.distill.load_state_dict(distill_state)
        elif self.distill is not None:
            print(
                f"checkpoint {path} has no distillation projection: "
                "keeping a freshly initialized projection"
            )

        opt_state = ckpt["optimizer"]
        if len(opt_state["param_groups"]) != len(self.optimizer.param_groups):
            print(
                f"checkpoint {path} optimizer has "
                f"{len(opt_state['param_groups'])} parameter groups, trainer has "
                f"{len(self.optimizer.param_groups)}: optimizer state not restored"
            )
        else:
            self.optimizer.load_state_dict(opt_state)
            # Optimizer state tensors come back on CPU: move them to the device.
            for state in self.optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(self.device)
        if ckpt.get("scaler"):
            self.scaler.load_state_dict(ckpt["scaler"])
        rng = ckpt.get("rng")
        if rng:
            torch.set_rng_state(rng["torch"])
            random.setstate(rng["python"])
            _set_numpy_rng_state(rng["numpy"])
            cuda_states = rng.get("cuda")
            if (
                cuda_states
                and torch.cuda.is_available()
                and len(cuda_states) == torch.cuda.device_count()
            ):
                torch.cuda.set_rng_state_all(cuda_states)
        self.start_epoch = int(ckpt["epoch"])
        return self.start_epoch

    def _targets(self, batch: dict) -> dict[str, torch.Tensor]:
        return {
            lvl: batch[f"target_{lvl}"].to(self.device)
            for lvl in ("order", "family", "genus", "species")
        }

    def _teacher_features(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = self.teacher(images)
        if not torch.is_tensor(out):
            raise TypeError(
                "distillation teacher must return a (B, D) tensor; "
                f"got {type(out).__name__}"
            )
        return out

    def _step_loss(self, images, targets):
        use_distill = (
            self.distill is not None
            and self.cfg.distill_weight > 0
            and self.model.training
        )
        if self.cfg.mixup_alpha > 0 and self.model.training:
            # Blend targets, then ONE trunk pass over the concatenated batch
            # (forward_mix_features); branch A stays the clean images/targets.
            images_b, targets_b, lam = mixup_cutmix_batch(
                images, targets, self.cfg.mixup_alpha, self.cfg.mixup_prob
            )
            logits, logits_b, z_a, z_b = self.model.forward_mix_features(
                images, targets, images_b, targets_b
            )
            loss = 0.0
            for lvl in ("order", "family", "genus", "species"):
                l_a, _ = self._level_loss(logits[lvl], targets[lvl], lvl)
                l_b, _ = self._level_loss(logits_b[lvl], targets_b[lvl], lvl)
                loss = loss + lam * l_a + (1 - lam) * l_b
            cost_a = self.cost_matrix(logits["species"], targets["species"])
            cost_b = self.cost_matrix(logits_b["species"], targets_b["species"])
            cost = lam * cost_a + (1 - lam) * cost_b
            loss = loss + self.cfg.lambda_cost * cost
            terms = {
                "cost_matrix": float(cost.detach()),
                "total": float(loss.detach()),
            }
            if use_distill:
                teacher = self._teacher_features(torch.cat([images, images_b], dim=0))
                t_a, t_b = teacher.chunk(2, dim=0)
                distill = (
                    lam * self.distill(z_a, t_a)
                    + (1 - lam) * self.distill(z_b, t_b)
                )
                loss = loss + self.cfg.distill_weight * distill
                terms["distill"] = float(distill.detach())
                terms["total"] = float(loss.detach())
            return loss, terms, logits
        logits, z = self.model.forward_features(images, targets)
        loss, terms = self.loss_fn(logits, targets)
        if use_distill:
            teacher = self._teacher_features(images)
            distill = self.distill(z, teacher)
            loss = loss + self.cfg.distill_weight * distill
            terms["distill"] = float(distill.detach())
            terms["total"] = float(loss.detach())
        return loss, terms, logits

    def _level_loss(self, logits, target, level):
        from .losses import FocalLoss
        import torch.nn.functional as F

        if level in ("genus", "species") and self.cfg.focal_gamma > 0:
            return (
                FocalLoss(self.cfg.focal_gamma, self.cfg.focal_alpha)(logits, target),
                None,
            )
        return F.cross_entropy(logits, target, ignore_index=-100), None

    def fit(
        self, train_loader: DataLoader, val_loader: DataLoader | None = None,
        callbacks: list | None = None,
    ) -> dict[str, list]:
        history: dict[str, list] = {"train": [], "val": []}
        callbacks = callbacks or []
        t0 = time.time()
        for epoch in range(self.start_epoch, self.cfg.epochs):
            self._set_lr(epoch)
            tr = self._run_epoch(train_loader, train=True)
            history["train"].append(tr)
            msg = (f"epoch {epoch+1}/{self.cfg.epochs} "
                   f"loss={tr.loss:.3f} "
                   f"ord={tr.acc_order:.3f} fam={tr.acc_family:.3f} "
                   f"gen={tr.acc_genus:.3f} sp={tr.acc_species:.3f} "
                   f"({tr.seconds:.0f}s)")
            if val_loader is not None:
                va = self._run_epoch(val_loader, train=False)
                history["val"].append(va)
                msg += (f" | val loss={va.loss:.3f} "
                        f"ord={va.acc_order:.3f} fam={va.acc_family:.3f} "
                        f"gen={va.acc_genus:.3f} sp={va.acc_species:.3f} "
                        f"sp-macro={va.macro_species:.3f} "
                        f"sp-top5={va.top5_species:.3f}")
            print(msg)
            for cb in callbacks:
                cb(epoch, self.model, history)

            # Resumable / chunked runs: persist periodically, and stop cleanly
            # (with a checkpoint) when the wall-clock budget is exhausted.
            done = epoch + 1
            over = (
                self.cfg.max_minutes > 0
                and (time.time() - t0) / 60.0 >= self.cfg.max_minutes
            )
            periodic = (
                bool(self.cfg.ckpt_dir)
                and self.cfg.ckpt_every > 0
                and done % self.cfg.ckpt_every == 0
            )
            if self.cfg.ckpt_dir and (periodic or over):
                ckpt = self.save_checkpoint(
                    Path(self.cfg.ckpt_dir) / "last.pt", done
                )
                print(f"checkpoint: {ckpt} (epoch {done}/{self.cfg.epochs})")
            if over:
                print(
                    f"time budget {self.cfg.max_minutes:.0f} min reached: "
                    f"stopping after epoch {done}/{self.cfg.epochs} — "
                    "re-run to resume"
                )
                break
        return history

    def _run_epoch(self, loader: DataLoader, train: bool) -> EpochStats:
        self.model.train(train)
        stats = EpochStats()
        levels = ("order", "family", "genus", "species")
        n, correct, total = 0, {l: 0 for l in levels}, 0
        sizes = {
            "order": self.model.n_orders,
            "family": self.model.n_families,
            "genus": self.model.n_genera,
            "species": self.model.n_species,
        }
        class_total = {l: torch.zeros(sizes[l], dtype=torch.long) for l in levels}
        class_correct = {l: torch.zeros(sizes[l], dtype=torch.long) for l in levels}
        top5_species = 0
        start = time.time()
        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            targets = self._targets(batch)
            with torch.set_grad_enabled(train):
                with torch.amp.autocast(
                    self.device.type, enabled=self.cfg.use_amp and self.device.type == "cuda"
                ):
                    loss, terms, logits = self._step_loss(images, targets)
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.scale(loss).backward()
                    if self.cfg.grad_clip:
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
            stats.loss += float(loss.detach())
            stats.terms = terms
            bs = images.size(0)
            n += bs
            total += bs
            # Accuracy from the step's own logits (detached): with a shared
            # trunk a second no-grad forward would re-run the whole backbone
            # per batch for metrics only.
            with torch.no_grad():
                for lvl in levels:
                    valid = targets[lvl] != -100
                    pred = logits[lvl].argmax(-1)
                    correct[lvl] += int(((pred == targets[lvl]) & valid).sum())
                    if not train:
                        # Per-class metrics are only needed for validation;
                        # bincount over a 40k species head on every training
                        # batch would be pure overhead.
                        t = targets[lvl][valid].detach().cpu()
                        p = pred[valid].detach().cpu()
                        class_total[lvl] += torch.bincount(t, minlength=sizes[lvl])
                        class_correct[lvl] += torch.bincount(
                            t[p == t], minlength=sizes[lvl]
                        )
                if not train:
                    top = logits["species"].topk(
                        min(5, logits["species"].size(-1)), dim=-1
                    ).indices
                    valid = targets["species"] != -100
                    hit = (top == targets["species"].unsqueeze(-1)).any(-1)
                    top5_species += int((hit & valid).sum())
        stats.seconds = time.time() - start
        stats.loss /= max(n, 1)
        for lvl, key in (("order", "acc_order"), ("family", "acc_family"),
                         ("genus", "acc_genus"), ("species", "acc_species")):
            setattr(stats, key, correct[lvl] / max(total, 1))
            seen = class_total[lvl] > 0
            stats.__dict__[key.replace("acc_", "macro_")] = (
                float((class_correct[lvl][seen] / class_total[lvl][seen]).mean())
                if bool(seen.any()) else 0.0
            )
        stats.top5_species = top5_species / max(total, 1) if not train else 0.0
        return stats

    @torch.no_grad()
    def evaluate_cascade(
        self, loader: DataLoader, max_samples: int = 512
    ) -> dict[str, float]:
        """End-to-end cascade accuracy on a bounded validation subset.

        Per-level accuracy can look good while the full path is wrong; this
        runs ``model.route`` and checks the deepest validated level. Bounded
        because route() is a per-image Python loop.
        """
        self.model.eval()
        levels = ("order", "family", "genus", "species")
        correct = {lvl: 0 for lvl in levels}
        complete = 0
        n = 0
        for batch in loader:
            images = batch["image"].to(self.device)
            for i in range(images.size(0)):
                if n >= max_samples:
                    break
                targets = {
                    lvl: int(batch[f"target_{lvl}"][i]) for lvl in levels
                }
                if any(targets[lvl] < 0 for lvl in levels):
                    continue  # unlabeled row: no cascade ground truth
                res = self.model.route(images[i : i + 1])
                validated = {p.level: p.name for p in res.validated_path}
                for lvl in levels:
                    truth = getattr(self.model, f"{lvl}_names")[targets[lvl]]
                    correct[lvl] += int(validated.get(lvl) == truth)
                complete += int(res.complete)
                n += 1
            if n >= max_samples:
                break
        denom = max(n, 1)
        return {
            "path": complete / denom,
            **{lvl: correct[lvl] / denom for lvl in levels},
            "n": float(n),
        }

    def _set_lr(self, epoch: int):
        import math

        scale = 0.5 * (1 + math.cos(math.pi * epoch / max(self.cfg.epochs, 1)))
        for g in self.optimizer.param_groups:
            g["lr"] = self.cfg.lr * scale
