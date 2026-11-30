"""Dataloader/trainer behaviour on tiny (smoke-test) manifests.

Guards two Kaggle-sized failures: an empty train loader (drop_last discarding
the only batch when samples < batch_size) and a missing val split on small
manifests (8-row e2e batches).
"""

from pathlib import Path

import polars as pl
import pytest
from PIL import Image


def _write_tiny_manifest(tmp_path: Path, n: int = 8) -> tuple[str, str]:
    """n curated rows; families/genus/species unique, two orders interleaved."""
    root = tmp_path / "images"
    rows = []
    for i in range(n):
        rel = f"Order_{i % 2}/Fam_{i}/Gen_{i}/sp_{i}/{i}.jpg"
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (256, 256), (i * 25 % 255, 60, 90)).save(p)
        rows.append(
            {
                "image_path": rel,
                "order": f"Order_{i % 2}",
                "family": f"Fam_{i}",
                "genus": f"Gen_{i}",
                "species": f"sp_{i}",
            }
        )
    mpath = tmp_path / "manifest.parquet"
    pl.DataFrame(rows).write_parquet(mpath)
    return str(mpath), str(root)


def test_tiny_manifest_never_yields_empty_loaders(tmp_path):
    from src.training import build_dataloaders, train_transform

    mpath, root = _write_tiny_manifest(tmp_path, n=8)
    train_loader, val_loader, tree = build_dataloaders(
        mpath, root, batch_size=128, val_fraction=0.1,
        num_workers=0, transform=train_transform(image_size=224), seed=42,
    )
    batches = list(train_loader)
    # drop_last must not swallow the only batch (samples < batch_size).
    assert len(batches) == 1
    assert batches[0]["image"].shape[0] == 7  # 1 row held out for validation
    # Tiny manifests must still produce a non-empty val split.
    assert len(val_loader.dataset) == 1
    assert tree.num_species >= 1


def test_build_dataloaders_uses_val_transform_and_stratifies(tmp_path):
    """Validation must be deterministic and every species must appear on both
    sides when it has enough rows (long-tail datasets otherwise lose rare
    species from validation entirely)."""
    import torch

    from src.training import build_dataloaders

    root = tmp_path / "images"
    rows = []
    for sp in ("spA", "spB"):
        for i in range(5):
            rel = f"Order/Fam/Gen/{sp}_{i}/{i}.jpg"
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), (i * 20, 30, 40)).save(p)
            rows.append({
                "image_path": rel, "order": "Order", "family": "Fam",
                "genus": "Gen", "species": sp,
            })
    mpath = tmp_path / "manifest.parquet"
    pl.DataFrame(rows).write_parquet(mpath)

    class ConstTransform:
        def __init__(self, value):
            self.value = value

        def __call__(self, img):
            return torch.full((3, 8, 8), self.value)

    train_t, val_t = ConstTransform(1.0), ConstTransform(2.0)
    train_loader, val_loader, _tree = build_dataloaders(
        mpath, root, batch_size=4, val_fraction=0.2, num_workers=0,
        transform=train_t, val_transform=val_t, seed=0,
    )

    assert train_loader.dataset.dataset.transform is train_t
    assert val_loader.dataset.dataset.transform is val_t

    def species_of(loader):
        df = loader.dataset.dataset.df
        return {df["species"][i] for i in loader.dataset.indices}

    assert species_of(train_loader) == species_of(val_loader) == {"spA", "spB"}
    assert len(train_loader.dataset) == 8 and len(val_loader.dataset) == 2
    batch = next(iter(val_loader))
    assert torch.allclose(batch["image"], torch.full_like(batch["image"], 2.0))


def test_stratified_split_keeps_rare_species_in_both_splits():
    from src.training.dataset import stratified_split_indices

    species = ["rare"] * 2 + ["common"] * 10
    train_idx, val_idx = stratified_split_indices(species, 0.2, seed=0)
    assert {species[i] for i in val_idx} == {"rare", "common"}
    assert {species[i] for i in train_idx} == {"rare", "common"}


def test_trainer_one_epoch_on_tiny_manifest(tmp_path):
    from src.models import HierarchicalMoE
    from src.training import (
        Trainer, TrainConfig, build_dataloaders, train_transform,
    )

    mpath, root = _write_tiny_manifest(tmp_path, n=8)
    train_loader, val_loader, tree = build_dataloaders(
        mpath, root, batch_size=8, val_fraction=0.25,
        num_workers=0, transform=train_transform(image_size=224), seed=0,
    )
    model = HierarchicalMoE(tree, backbone_name="mnv4_small")
    cfg = TrainConfig(
        epochs=1, device="cpu", use_amp=False, mixup_alpha=0.0, log_every=1,
    )
    trainer = Trainer(model, cfg)
    # The plain loss path and the mixup path must share one cost matrix
    # (otherwise lambda_cost is silently dropped on non-mixup batches), and
    # its buffers must follow the model to the training device.
    assert trainer.loss_fn.cost_matrix is trainer.cost_matrix
    assert trainer.cost_matrix.paths.device == trainer.device
    history = trainer.fit(train_loader, val_loader)

    assert history["train"] and history["val"]
    tr = history["train"][0]
    assert tr.loss > 0  # loss averaged over at least one real batch
    assert 0.0 <= tr.acc_species <= 1.0


def test_step_loss_mixup_path_costs_and_backprops(tmp_path):
    """The mixup branch calls the cost matrix directly (this is where the
    Kaggle CUDA run crashed); it must share the wired matrix and backprop."""
    import torch

    from src.models import HierarchicalMoE
    from src.training import (
        Trainer, TrainConfig, build_dataloaders, train_transform,
    )

    mpath, root = _write_tiny_manifest(tmp_path, n=8)
    train_loader, _, tree = build_dataloaders(
        mpath, root, batch_size=8, val_fraction=0.25,
        num_workers=0, transform=train_transform(image_size=224), seed=0,
    )
    model = HierarchicalMoE(tree, backbone_name="mnv4_small")
    cfg = TrainConfig(
        epochs=1, device="cpu", use_amp=False,
        mixup_alpha=0.4, mixup_prob=1.0, log_every=1,  # force the mixup branch
    )
    trainer = Trainer(model, cfg)
    assert trainer.loss_fn.cost_matrix is trainer.cost_matrix

    batch = next(iter(train_loader))
    model.train()
    loss, _terms, _logits = trainer._step_loss(
        batch["image"], trainer._targets(batch)
    )
    assert torch.isfinite(loss)
    assert loss.requires_grad
    loss.backward()


def test_mixup_cost_term_blends_both_branches(tmp_path, monkeypatch):
    """The taxonomic cost must follow the same lam blend as the CE terms."""
    import torch

    import src.training.trainer as trainer_mod
    from src.models import HierarchicalMoE
    from src.training import (
        Trainer, TrainConfig, build_dataloaders, train_transform,
    )

    mpath, root = _write_tiny_manifest(tmp_path, n=8)
    train_loader, _, tree = build_dataloaders(
        mpath, root, batch_size=8, val_fraction=0.25,
        num_workers=0, transform=train_transform(image_size=224), seed=0,
    )
    cfg = TrainConfig(
        epochs=1, device="cpu", use_amp=False,
        mixup_alpha=0.4, mixup_prob=1.0, log_every=1,
    )
    trainer = Trainer(HierarchicalMoE(tree, backbone_name="mnv4_small"), cfg)
    trainer.model.train()

    batch = next(iter(train_loader))
    images = batch["image"]
    targets = trainer._targets(batch)
    targets = {k: torch.zeros_like(v) for k, v in targets.items()}
    targets_b = {k: torch.ones_like(v) for k, v in targets.items()}

    monkeypatch.setattr(
        trainer_mod, "mixup_cutmix_batch",
        lambda images, targets, alpha, prob: (images, targets_b, 0.25),
    )
    calls: list[int] = []

    def fake_cost(logits, target):
        calls.append(int(target[0]))
        value = 1.0 if int(target[0]) == 0 else 3.0
        return torch.tensor(value, requires_grad=True)

    trainer.cost_matrix = fake_cost
    loss, terms, _logits = trainer._step_loss(images, targets)
    assert calls == [0, 1]
    assert terms["cost_matrix"] == pytest.approx(0.25 * 1.0 + 0.75 * 3.0)
    assert torch.isfinite(loss)


def test_trainer_feature_distillation_runs_and_checkpoints(tmp_path):
    """A supplied teacher must actually contribute a loss term and its
    projection must survive a checkpoint roundtrip."""
    import torch
    import torch.nn as nn

    from src.models import HierarchicalMoE
    from src.training import (
        Trainer, TrainConfig, build_dataloaders, train_transform,
    )

    class FakeTeacher(nn.Module):
        def forward(self, x):
            return x.mean(dim=(2, 3))  # (B, 3)

    mpath, root = _write_tiny_manifest(tmp_path, n=8)
    train_loader, val_loader, tree = build_dataloaders(
        mpath, root, batch_size=8, val_fraction=0.25,
        num_workers=0, transform=train_transform(image_size=224), seed=0,
    )
    ckpt_dir = tmp_path / "ckpt"
    cfg = TrainConfig(
        epochs=1, device="cpu", use_amp=False, mixup_alpha=0.0,
        distill_weight=0.5, ckpt_dir=str(ckpt_dir), ckpt_every=1,
    )
    trainer = Trainer(HierarchicalMoE(tree, backbone_name="mnv4_small"), cfg,
                      teacher=FakeTeacher())
    assert trainer.distill is not None
    history = trainer.fit(train_loader, val_loader)
    assert "distill" in history["train"][0].terms
    assert torch.isfinite(torch.tensor(history["train"][0].terms["distill"]))
    assert (ckpt_dir / "last.pt").exists()

    t2 = Trainer(HierarchicalMoE(tree, backbone_name="mnv4_small"), cfg,
                 teacher=FakeTeacher())
    assert t2.load_checkpoint(ckpt_dir / "last.pt") == 1
    for a, b in zip(trainer.distill.state_dict().values(),
                    t2.distill.state_dict().values()):
        assert torch.equal(a, b)


def test_checkpoint_roundtrip_and_resume(tmp_path):
    """save_checkpoint -> load_checkpoint restores model + optimizer and
    tells fit() where to continue (chunked Kaggle runs)."""
    import torch

    from src.models import HierarchicalMoE
    from src.training import Trainer, TrainConfig, build_dataloaders, train_transform

    mpath, root = _write_tiny_manifest(tmp_path, n=8)
    train_loader, val_loader, tree = build_dataloaders(
        mpath, root, batch_size=8, val_fraction=0.25,
        num_workers=0, transform=train_transform(image_size=224), seed=0,
    )
    ckpt_dir = tmp_path / "ckpt"
    cfg = TrainConfig(
        epochs=2, device="cpu", use_amp=False, mixup_alpha=0.0, log_every=1,
        ckpt_dir=str(ckpt_dir), ckpt_every=1,
    )
    t1 = Trainer(HierarchicalMoE(tree, backbone_name="mnv4_small"), cfg)
    t1.fit(train_loader, val_loader)
    ckpt = ckpt_dir / "last.pt"
    assert ckpt.exists()

    # A fresh trainer (fresh model + optimizer) resumes with identical state.
    t2 = Trainer(HierarchicalMoE(tree, backbone_name="mnv4_small"), cfg)
    assert t2.load_checkpoint(ckpt) == 2  # both epochs completed
    assert t2.fit(train_loader, val_loader)["train"] == []  # nothing left
    sd1, sd2 = t1.model.state_dict(), t2.model.state_dict()
    assert all(torch.equal(sd1[k], sd2[k]) for k in sd1)
    # Optimizer state survived the roundtrip (needed for real continuations).
    assert t2.optimizer.state


def test_load_checkpoint_rejects_old_format_without_crashing(tmp_path, capsys):
    """A checkpoint from the pre-shared-trunk architecture (stale mounted
    dataset) must print a clear message and return 0 (train from scratch)
    instead of raising — a Kaggle run must not die on a stale mount."""
    import torch

    from src.models import HierarchicalMoE
    from src.training import Trainer, TrainConfig, build_dataloaders, train_transform

    mpath, root = _write_tiny_manifest(tmp_path, n=8)
    _train_loader, _val_loader, tree = build_dataloaders(
        mpath, root, batch_size=8, val_fraction=0.25,
        num_workers=0, transform=train_transform(image_size=224), seed=0,
    )
    cfg = TrainConfig(
        epochs=1, device="cpu", use_amp=False, mixup_alpha=0.0, log_every=1,
        ckpt_dir=str(tmp_path), ckpt_every=1,
    )
    trainer = Trainer(HierarchicalMoE(tree, backbone_name="mnv4_small"), cfg)

    # Forge a checkpoint with foreign parameter names (old "expert" format).
    stale = tmp_path / "stale.pt"
    torch.save(
        {"model": {"family_experts.0.weight": torch.zeros(1)},
         "optimizer": trainer.optimizer.state_dict(),
         "epoch": 3},
        stale,
    )
    assert trainer.load_checkpoint(stale) == 0
    out = capsys.readouterr().out
    assert "incompatible architecture" in out
    assert "training from scratch" in out


def test_time_budget_stops_with_checkpoint(tmp_path):
    """max_minutes stops fit() after a completed epoch — with a checkpoint
    on disk so the next run can resume (quota / kernel-limit guard)."""
    from src.models import HierarchicalMoE
    from src.training import Trainer, TrainConfig, build_dataloaders, train_transform

    mpath, root = _write_tiny_manifest(tmp_path, n=8)
    train_loader, val_loader, tree = build_dataloaders(
        mpath, root, batch_size=8, val_fraction=0.25,
        num_workers=0, transform=train_transform(image_size=224), seed=0,
    )
    cfg = TrainConfig(
        epochs=50, device="cpu", use_amp=False, mixup_alpha=0.0, log_every=1,
        ckpt_dir=str(tmp_path), ckpt_every=1000, max_minutes=1e-9,
    )
    trainer = Trainer(HierarchicalMoE(tree, backbone_name="mnv4_small"), cfg)
    history = trainer.fit(train_loader, val_loader)

    assert len(history["train"]) == 1       # stopped after the first epoch
    assert (tmp_path / "last.pt").exists()  # ...but checkpointed first
    t2 = Trainer(HierarchicalMoE(tree, backbone_name="mnv4_small"), cfg)
    assert t2.load_checkpoint(tmp_path / "last.pt") == 1  # resumes at epoch 2


def test_checkpoint_restores_all_rng_streams(tmp_path):
    """Seamless resume: the checkpoint must capture/restore every RNG stream
    (torch, python random, numpy) so the continuation is bit-identical."""
    import random

    import numpy as np
    import torch

    from src.models import HierarchicalMoE
    from src.training import Trainer, TrainConfig, build_dataloaders, train_transform

    mpath, root = _write_tiny_manifest(tmp_path, n=8)
    train_loader, _, tree = build_dataloaders(
        mpath, root, batch_size=8, val_fraction=0.25,
        num_workers=0, transform=train_transform(image_size=224), seed=0,
    )
    cfg = TrainConfig(epochs=1, device="cpu", mixup_alpha=0.0, log_every=1)
    trainer = Trainer(HierarchicalMoE(tree, backbone_name="mnv4_small"), cfg)
    # Deterministic algorithms are on by default (bit-exact run-to-run).
    assert torch.are_deterministic_algorithms_enabled()

    # Advance every stream so the captured state is non-trivial, then save.
    torch.manual_seed(7)
    random.seed(7)
    np.random.seed(7)
    torch.rand(4)
    random.random()
    np.random.rand(3)
    ckpt = trainer.save_checkpoint(tmp_path / "last.pt", 42)

    expected = (torch.rand(6), random.random(), np.random.rand(4))

    # Scramble everything, then restore: the next draws must match exactly.
    torch.manual_seed(999)
    random.seed(999)
    np.random.seed(999)
    assert trainer.load_checkpoint(ckpt) == 42

    got = (torch.rand(6), random.random(), np.random.rand(4))
    assert torch.equal(expected[0], got[0])
    assert expected[1] == got[1]
    assert np.array_equal(expected[2], got[2])


def test_grouped_split_never_separates_an_occurrence():
    from src.training.dataset import grouped_split_indices

    species = ["spA"] * 6 + ["spB"] * 6
    groups = ["a1", "a1", "a2", "a2", "a3", "a3",
              "b1", "b1", "b2", "b2", "b3", "b3"]
    train_idx, val_idx = grouped_split_indices(species, groups, 0.3, seed=0)
    assert train_idx and val_idx
    for group in set(groups):
        rows = {i for i, g in enumerate(groups) if g == group}
        assert rows <= set(train_idx) or rows <= set(val_idx)


def test_build_dataloaders_class_balanced_sampler(tmp_path):
    from torch.utils.data import WeightedRandomSampler

    from src.training import build_dataloaders, train_transform

    mpath, root = _write_tiny_manifest(tmp_path, n=8)
    train_loader, _val, _tree = build_dataloaders(
        mpath, root, batch_size=4, val_fraction=0.25, num_workers=0,
        transform=train_transform(image_size=64), seed=0,
        class_balanced=True, class_balance_power=0.5,
    )
    assert isinstance(train_loader.sampler, WeightedRandomSampler)
    batch = next(iter(train_loader))
    assert batch["image"].shape[0] == 4


def test_trainer_reports_macro_and_cascade_metrics(tmp_path):
    from src.models import HierarchicalMoE
    from src.training import (
        Trainer, TrainConfig, build_dataloaders, train_transform,
    )

    mpath, root = _write_tiny_manifest(tmp_path, n=8)
    train_loader, val_loader, tree = build_dataloaders(
        mpath, root, batch_size=8, val_fraction=0.25,
        num_workers=0, transform=train_transform(image_size=224), seed=0,
    )
    model = HierarchicalMoE(tree, backbone_name="mnv4_small")
    cfg = TrainConfig(epochs=1, device="cpu", use_amp=False, log_every=1)
    trainer = Trainer(model, cfg)
    history = trainer.fit(train_loader, val_loader)
    va = history["val"][0]
    assert 0.0 <= va.macro_species <= 1.0
    assert 0.0 <= va.top5_species <= 1.0
    expected = min(2, len(val_loader.dataset))
    cascade = trainer.evaluate_cascade(val_loader, max_samples=2)
    assert cascade["n"] == float(expected)
    assert 0.0 <= cascade["path"] <= 1.0
