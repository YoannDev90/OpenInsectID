"""Dataset over the curated image manifest (Parquet).

Manifest schema (one row per curated image), produced by the data pipeline:
    image_path : relative path under the image root (or under the row's shard)
    order      : taxonomic order name
    family     : taxonomic family name
    genus      : taxonomic genus name
    species    : taxonomic species (binomial) name
    shard      : [optional] dataset slug owning the row (campaign manifests)
    [optional] h3_cell, lat, lon, occurrence_id, media_url

``image_root`` is either one directory or, for campaign manifests with a
``shard`` column, a ``{slug: root}`` mapping resolved per row (each shard is
a separately mounted Kaggle dataset).

Targets are global class indices at each level, aligned with the label spaces
of ``HierarchicalMoE`` (order/family/genus/species).
"""

from __future__ import annotations

import copy
import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

from ..models.taxonomy import TaxonomyTree


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """HWC uint8 PIL -> CHW float in [0,1]. The trunk owns mean/std."""
    import numpy as np

    arr = np.asarray(img, dtype="float32") / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


class InsectDataset(Dataset):
    """Reads the manifest, loads images, returns per-level global targets."""

    LEVELS = ("order", "family", "genus", "species")

    def __init__(
        self,
        manifest_path: str | Path,
        image_root: str | Path,
        tree: TaxonomyTree | None = None,
        transform=None,
        species_names: list[str] | None = None,
    ):
        import polars as pl

        self.manifest_path = Path(manifest_path)
        # Single root (Path) or {shard slug -> root} for campaign manifests.
        self.image_root = image_root if isinstance(image_root, dict) else Path(image_root)
        self.transform = transform

        df = pl.read_parquet(self.manifest_path)
        required = {"image_path", "order", "family", "genus", "species"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        if isinstance(image_root, dict) and "shard" not in df.columns:
            raise ValueError(
                "Multi-root image_root requires a 'shard' column in the manifest"
            )
        self.df = df

        # Taxonomy tree / label spaces.
        self.tree = tree or TaxonomyTree.from_manifest(df)
        self.species_names = species_names or [
            s for o in self.tree.orders for f in self.tree.families_of(o)
            for g in self.tree.genera_of(f) for s in self.tree.species_of(g)
        ]
        self._index = {
            "order": {n: i for i, n in enumerate(self.tree.orders)},
            "family": {n: i for i, n in enumerate(
                [f for o in self.tree.orders for f in self.tree.families_of(o)])},
            "genus": {n: i for i, n in enumerate(
                [g for o in self.tree.orders for f in self.tree.families_of(o)
                 for g in self.tree.genera_of(f)])},
            "species": {n: i for i, n in enumerate(self.species_names)},
        }

    def __len__(self) -> int:
        return len(self.df)

    def _root_for(self, row: dict) -> Path:
        if isinstance(self.image_root, dict):
            slug = row.get("shard")
            if slug not in self.image_root:
                raise KeyError(
                    f"no mounted root for shard {slug!r} "
                    f"(have: {sorted(self.image_root)})"
                )
            return self.image_root[slug]
        return self.image_root

    def __getitem__(self, idx: int) -> dict:
        row = self.df.row(idx, named=True)
        img = Image.open(self._root_for(row) / row["image_path"])
        img = ImageOps.exif_transpose(img).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = _pil_to_tensor(img)
        targets = {lvl: self._index[lvl][row[lvl]] for lvl in self.LEVELS}
        return {"image": img, **{f"target_{k}": v for k, v in targets.items()}}

    @property
    def num_classes(self) -> dict[str, int]:
        return {lvl: len(self._index[lvl]) for lvl in self.LEVELS}


def _collate(batch: list[dict]) -> dict:
    images = torch.stack([b["image"] for b in batch])
    out = {"image": images}
    for lvl in InsectDataset.LEVELS:
        out[f"target_{lvl}"] = torch.tensor(
            [b[f"target_{lvl}"] for b in batch], dtype=torch.long
        )
    return out


def stratified_split_indices(
    species: list[str], val_fraction: float, seed: int = 42
) -> tuple[list[int], list[int]]:
    """Deterministic species-stratified train/val index split.

    Every species with at least two rows contributes at least one row to
    validation and keeps at least one training row, so rare species are not
    silently absent from either side. Species with a single row stay in train
    unless that would leave validation empty (tiny smoke-test manifests).
    """
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(species):
        groups.setdefault(name, []).append(i)

    rng = random.Random(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for name in sorted(groups):
        idx = groups[name]
        rng.shuffle(idx)
        if len(idx) >= 2:
            k = max(1, int(round(len(idx) * val_fraction)))
            k = min(k, len(idx) - 1)
            val_idx.extend(idx[:k])
            train_idx.extend(idx[k:])
        else:
            train_idx.extend(idx)

    if len(species) > 1:
        # Guarantee both sides are non-empty on tiny manifests.
        if not val_idx:
            val_idx.append(train_idx.pop())
        if not train_idx:
            train_idx.append(val_idx.pop())
    return train_idx, val_idx


def grouped_split_indices(
    species: list[str],
    groups: list[str],
    val_fraction: float,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Species-stratified split that never separates rows of one group.

    GBIF occurrences often carry several near-duplicate images; a random row
    split leaks them into both sides and inflates validation accuracy. Groups
    (``occurrence_id``, photographer, etc.) stay entirely in train or val.
    Species with only one group go to train so the group is not broken.
    """
    by_species: dict[str, dict[str, list[int]]] = {}
    for i, (sp, group) in enumerate(zip(species, groups)):
        by_species.setdefault(sp, {}).setdefault(str(group), []).append(i)

    rng = random.Random(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for sp in sorted(by_species):
        group_rows = list(by_species[sp].items())
        if len(group_rows) < 2:
            for _group, rows in group_rows:
                train_idx.extend(rows)
            continue
        rng.shuffle(group_rows)
        target = max(1, int(round(sum(len(r) for _, r in group_rows) * val_fraction)))
        val_count = 0
        val_groups: set[str] = set()
        # Leave at least one group for training; stop once the target is met.
        for group, rows in group_rows[:-1]:
            if val_count >= target:
                break
            val_groups.add(group)
            val_idx.extend(rows)
            val_count += len(rows)
        if not val_groups:
            group, rows = group_rows[0]
            val_groups.add(group)
            val_idx.extend(rows)
        for group, rows in group_rows:
            if group not in val_groups:
                train_idx.extend(rows)

    if len(species) > 1:
        if not val_idx:
            val_idx.append(train_idx.pop())
        if not train_idx:
            train_idx.append(val_idx.pop())
    return train_idx, val_idx


def _class_balanced_weights(
    species: list[str], indices: list[int], power: float = 0.5
) -> list[float]:
    counts = Counter(species[i] for i in indices)
    return [1.0 / (counts[species[i]] ** power) for i in indices]


def build_dataloaders(
    manifest_path: str | Path,
    image_root: str | Path,
    batch_size: int = 128,
    val_fraction: float = 0.1,
    num_workers: int = 2,
    transform=None,
    val_transform=None,
    seed: int = 42,
    tree: TaxonomyTree | None = None,
    group_column: str | None = "occurrence_id",
    class_balanced: bool = False,
    class_balance_power: float = 0.5,
) -> tuple[DataLoader, DataLoader, TaxonomyTree]:
    """Split the manifest into train/val by species-stratified rows.

    ``transform`` is used for training. ``val_transform`` is used for the
    validation subset and should be deterministic (``eval_transform``); when
    omitted it falls back to ``transform`` for backwards compatibility.

    When ``group_column`` exists (e.g. ``occurrence_id``), all images from one
    occurrence stay on the same side: near-duplicate GBIF images otherwise leak
    into validation and inflate accuracy. ``class_balanced`` enables a
    species-balanced WeightedRandomSampler for the long tail.

    Returns (train_loader, val_loader, tree).
    """
    ds = InsectDataset(manifest_path, image_root, tree=tree, transform=transform)
    species = ds.df["species"].to_list()

    groups: list[str] | None = None
    if group_column and group_column in ds.df.columns:
        raw = ds.df[group_column].to_list()
        if any(v not in (None, "") for v in raw):
            groups = [
                str(v) if v not in (None, "") else f"__row_{i}"
                for i, v in enumerate(raw)
            ]
    if groups is None:
        train_idx, val_idx = stratified_split_indices(species, val_fraction, seed)
    else:
        train_idx, val_idx = grouped_split_indices(
            species, groups, val_fraction, seed
        )

    # Two dataset views share the manifest/tree but carry different transforms.
    train_view = copy.copy(ds)
    val_view = copy.copy(ds)
    val_view.transform = val_transform if val_transform is not None else transform
    train_ds = Subset(train_view, train_idx)
    val_ds = Subset(val_view, val_idx)

    train_kwargs: dict = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": _collate,
        # Never drop the only batch: with fewer samples than batch_size,
        # drop_last=True would yield an empty loader and train nothing.
        "drop_last": len(train_ds) > batch_size,
    }
    if class_balanced:
        weights = _class_balanced_weights(species, train_idx, class_balance_power)
        generator = torch.Generator().manual_seed(seed)
        train_kwargs["sampler"] = WeightedRandomSampler(
            weights, num_samples=len(train_idx), replacement=True,
            generator=generator,
        )
    else:
        train_kwargs["shuffle"] = True
    train_loader = DataLoader(train_ds, **train_kwargs)
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=_collate,
    )
    return train_loader, val_loader, ds.tree
