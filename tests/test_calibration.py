"""Tests for post-hoc temperature scaling and precision thresholds."""

import math
from pathlib import Path

import polars as pl
import pytest
import torch
from PIL import Image

from src.models import HierarchicalMoE, TaxonomyTree
from src.training.calibration import (
    CalibrationReport,
    calibrate_model,
    fit_temperature,
    select_threshold,
)


def test_select_threshold_hits_target_precision():
    confidence = torch.tensor([0.9, 0.8, 0.7])
    correct = torch.tensor([True, True, False])
    # At 0.8 precision is 1.0 and coverage 2/3; at 0.7 precision drops.
    threshold, precision, coverage = select_threshold(confidence, correct, 0.9)
    assert threshold == pytest.approx(0.8)
    assert precision == pytest.approx(1.0)
    assert coverage == pytest.approx(2 / 3)


def test_fit_temperature_returns_finite_positive_scale():
    torch.manual_seed(0)
    logits = torch.randn(200, 7) * 4
    targets = torch.randint(0, 7, (200,))
    temp = fit_temperature(logits, targets, max_iter=20)
    assert math.isfinite(temp)
    assert temp > 0


def _tiny_loader(tmp_path: Path):
    from src.training import build_dataloaders, eval_transform

    root = tmp_path / "images"
    rows = []
    for i in range(8):
        rel = f"Order/Fam/Gen/sp_{i}/{i}.jpg"
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (i * 20, 30, 40)).save(p)
        rows.append({
            "image_path": rel, "order": "Order", "family": "Fam",
            "genus": "Gen", "species": f"sp_{i}",
        })
    manifest = tmp_path / "manifest.parquet"
    pl.DataFrame(rows).write_parquet(manifest)
    _train, val, tree = build_dataloaders(
        manifest, root, batch_size=4, val_fraction=0.25, num_workers=0,
        transform=eval_transform(image_size=64), seed=0,
    )
    return val, tree


def test_calibrate_model_installs_temperatures_and_report(tmp_path):
    val_loader, tree = _tiny_loader(tmp_path)
    model = HierarchicalMoE(tree, backbone_name="mnv4_small", width_mult=0.25)
    report = calibrate_model(
        model, val_loader, target_precision=0.9, max_batches=1, max_samples=2
    )
    assert isinstance(report, CalibrationReport)
    assert set(report.temperatures) == {"order", "family", "genus", "species"}
    for level in report.temperatures:
        assert model.heads.temperature(level) == pytest.approx(
            report.temperatures[level]
        )
    restored = CalibrationReport.from_dict(report.to_dict())
    assert restored.temperatures == report.temperatures
