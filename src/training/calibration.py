"""Post-hoc confidence calibration and open-set scoring.

A softmax probability is not a calibrated probability, and the product of
four per-level softmaxes is definitely not one. This module fits one
temperature per taxonomic level on a validation loader, then chooses
per-level acceptance thresholds from a target precision (coverage/precision
curve). The fitted temperatures live in ``CascadeHeads`` buffers, so they are
checkpointed and exported with the model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

LEVELS = ("order", "family", "genus", "species")


@dataclass
class CalibrationReport:
    temperatures: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    precision: dict[str, float] = field(default_factory=dict)
    coverage: dict[str, float] = field(default_factory=dict)
    ece_before: dict[str, float] = field(default_factory=dict)
    ece_after: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "temperatures": self.temperatures,
            "thresholds": self.thresholds,
            "precision": self.precision,
            "coverage": self.coverage,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "CalibrationReport":
        return cls(**{k: payload.get(k, {}) for k in cls.__dataclass_fields__})


def fit_temperature(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    max_iter: int = 50,
) -> float:
    """Fit a scalar temperature by minimizing validation NLL (LBFGS)."""
    valid = targets != ignore_index
    if int(valid.sum()) < 2:
        return 1.0
    logits = logits.detach().float()
    targets = targets.detach()
    log_temp = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS(
        [log_temp], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(
            logits / torch.exp(log_temp), targets, ignore_index=ignore_index
        )
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp.detach()).clamp(1e-3, 1e3))


def expected_calibration_error(
    confidence: torch.Tensor, correct: torch.Tensor, n_bins: int = 15
) -> float:
    """ECE: weighted gap between confidence and accuracy across bins."""
    if confidence.numel() == 0:
        return 0.0
    conf = confidence.detach().float().flatten()
    acc = correct.detach().float().flatten()
    bins = torch.linspace(0.0, 1.0, n_bins + 1, device=conf.device)
    ece = torch.zeros((), device=conf.device)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if bool(mask.any()):
            ece = ece + mask.float().mean() * (
                acc[mask].mean() - conf[mask].mean()
            ).abs()
    return float(ece)


def select_threshold(
    confidence: torch.Tensor,
    correct: torch.Tensor,
    target_precision: float = 0.95,
) -> tuple[float, float, float]:
    """Lowest threshold whose accepted set reaches ``target_precision``.

    Returns ``(threshold, precision, coverage)``. If no threshold reaches the
    target, returns ``(1.0, 0.0, 0.0)`` so every prediction is rejected rather
    than silently accepted at an unsafe precision.
    """
    conf = confidence.detach().float().flatten()
    ok = correct.detach().bool().flatten()
    if conf.numel() == 0:
        return 1.0, 0.0, 0.0
    order = torch.argsort(conf, descending=True)
    conf_sorted = conf[order]
    ok_sorted = ok[order].float()
    cumulative_precision = torch.cumsum(ok_sorted, 0) / torch.arange(
        1, conf.numel() + 1, device=conf.device, dtype=torch.float32
    )
    valid = cumulative_precision >= target_precision
    if not bool(valid.any()):
        return 1.0, 0.0, 0.0
    k = int(torch.nonzero(valid, as_tuple=False)[-1].item()) + 1
    return (
        float(conf_sorted[k - 1]),
        float(cumulative_precision[k - 1]),
        float(k / conf.numel()),
    )


def energy_score(logits: torch.Tensor) -> torch.Tensor:
    """Free-energy OOD score (higher = more likely out-of-distribution)."""
    return -torch.logsumexp(logits.float(), dim=-1)


@torch.no_grad()
def collect_logits(
    model,
    loader,
    max_batches: int | None = None,
    max_samples: int | None = None,
) -> dict[str, tuple]:
    """Collect per-level logits and targets from a validation loader.

    ``max_samples`` is important at 40k species: storing the full species
    logits of a large validation set would cost tens of gigabytes.
    """
    device = next(model.parameters()).device
    model.eval()
    chunks: dict[str, list[torch.Tensor]] = {lvl: [] for lvl in LEVELS}
    target_chunks: dict[str, list[torch.Tensor]] = {lvl: [] for lvl in LEVELS}
    seen = 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        if max_samples is not None and seen >= max_samples:
            break
        images = batch["image"].to(device)
        targets = {
            lvl: batch[f"target_{lvl}"].to(device) for lvl in LEVELS
        }
        logits = model(images, targets)
        take = images.size(0)
        if max_samples is not None:
            take = min(take, max_samples - seen)
        for lvl in LEVELS:
            chunks[lvl].append(logits[lvl][:take].detach().cpu())
            target_chunks[lvl].append(targets[lvl][:take].detach().cpu())
        seen += take
    if not chunks["order"]:
        return {lvl: (torch.empty(0), torch.empty(0, dtype=torch.long)) for lvl in LEVELS}
    return {
        lvl: (torch.cat(chunks[lvl]), torch.cat(target_chunks[lvl]))
        for lvl in LEVELS
    }


def calibrate_model(
    model,
    loader,
    target_precision: float = 0.95,
    max_batches: int | None = 8,
    max_samples: int | None = 2048,
) -> CalibrationReport:
    """Fit temperatures + thresholds and install them on ``model``."""
    collected = collect_logits(
        model, loader, max_batches=max_batches, max_samples=max_samples
    )
    report = CalibrationReport()
    thresholds: dict[str, float] = {}
    for lvl in LEVELS:
        logits, targets = collected[lvl]
        temp = fit_temperature(logits, targets)
        model.heads.set_temperature(lvl, temp)
        raw_probs = torch.softmax(logits, dim=-1)
        probs = torch.softmax(logits / temp, dim=-1)
        confidence, pred = probs.max(dim=-1)
        valid = targets != -100
        correct = (pred == targets) & valid
        conf = confidence[valid]
        ok = correct[valid]
        threshold, precision, coverage = select_threshold(
            conf, ok, target_precision
        )
        thresholds[lvl] = threshold
        report.temperatures[lvl] = temp
        report.thresholds[lvl] = threshold
        report.precision[lvl] = precision
        report.coverage[lvl] = coverage
        report.ece_before[lvl] = expected_calibration_error(
            raw_probs.max(dim=-1).values[valid], ok
        )
        report.ece_after[lvl] = expected_calibration_error(conf, ok)

    model.tau_order = thresholds["order"]
    model.tau_levels = tuple(thresholds[lvl] for lvl in LEVELS)
    return report


def save_calibration(report: CalibrationReport, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2))
    return path


def load_calibration(path: str | Path) -> CalibrationReport:
    return CalibrationReport.from_dict(json.loads(Path(path).read_text()))
