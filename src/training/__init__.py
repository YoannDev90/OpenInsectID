"""Training utilities: hierarchical losses, distillation, data, trainer."""

from .losses import HierarchicalCrossEntropy, FocalLoss, CombinedTaxonomicLoss
from .distillation import DistillationLoss, FeatureDistillationLoss
from .dataset import (
    InsectDataset,
    build_dataloaders,
    grouped_split_indices,
    stratified_split_indices,
)
from .augment import train_transform, eval_transform, mixup_cutmix_batch
from .trainer import Trainer, TrainConfig
from .calibration import (
    CalibrationReport,
    calibrate_model,
    collect_logits,
    energy_score,
    fit_temperature,
    load_calibration,
    save_calibration,
    select_threshold,
)

__all__ = [
    "HierarchicalCrossEntropy",
    "FocalLoss",
    "CombinedTaxonomicLoss",
    "DistillationLoss",
    "FeatureDistillationLoss",
    "InsectDataset",
    "build_dataloaders",
    "grouped_split_indices",
    "stratified_split_indices",
    "train_transform",
    "eval_transform",
    "mixup_cutmix_batch",
    "Trainer",
    "TrainConfig",
    "CalibrationReport",
    "calibrate_model",
    "collect_logits",
    "energy_score",
    "fit_temperature",
    "load_calibration",
    "save_calibration",
    "select_threshold",
]
