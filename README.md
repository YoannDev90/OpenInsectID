# Open Insect ID v2

On-device insect identification built on a **hierarchical vision cascade** —
a shared MobileNetV4 trunk feeding 4 taxonomic heads (Order → Family → Genus →
Species), trained on global GBIF data and exported to **TFLite** for
Android/Kotlin inference.

This repository contains the **model + data + training + export** Python package and
its **Kaggle notebooks**. The Android app lives in a separate repository.

## Why a hierarchical cascade instead of flat classification?

A single softmax over tens of thousands of insect species is dominated by the
long tail and forces every image through one giant classifier. Instead we run
one small backbone and descend a cascade of per-parent heads, each only
discriminating between **siblings**:

```mermaid
flowchart TD
    IMG([Image])

    subgraph TRUNK["Shared trunk — one MobileNetV4 pass"]
        T[Trunk<br/>features z]
    end

    subgraph HEADS["4 level heads (linear)"]
        R[Order head]
        FA[Family head<br/>sliced to the predicted order]
        G[Genus head<br/>sliced to the predicted family]
        S[Species head<br/>sliced to the predicted genus]
    end

    AMB[Two candidate paths<br/>weighted by order probability]
    UNC[Order-level<br/>uncertainty]
    ANSWER([Deepest accepted level = the answer])

    IMG --> T
    T --> R
    R -->|confidence &ge; τ₁ — Top-1| FA
    R -.->|confidence &lt; τ₁ — keep Top-2 orders| AMB
    R -.->|entropy &gt; τ_level| UNC
    AMB -.-> FA
    FA --> G
    G --> S
    S --> ANSWER
```

Each head only discriminates between the children of one parent node, so
sub-problems stay small and edge-friendly. The production configuration uses a
0.75× MobileNetV4-Medium trunk (~22.7M parameters) and a 256-d per-level
projection: at 40k species the whole cascade is ~38M parameters, versus ~185B
for a backbone per parent. The trunk owns ImageNet normalization and GeM
pooling, and inference uses a width-3 beam at every level (not only on the
order), so a wrong early parent can still be recovered. A confidence check at
every level returns the deepest *certain* taxon instead of guessing; the
thresholds are calibrated on validation for a target precision rather than
hand-picked.

## Repository layout

```
configs/               # reference data/model YAML (not loaded by the package;
                       #   runtime defaults live in the dataclasses)
src/
  data_pipeline/       # GBIF ingestion, DuckDB/H3 spatial cleaning, async image
                       #   download, automated curation
  models/              # MobileNetV4 UIB backbones, taxonomy tree, cascade heads,
                       #   Top-K router, the 4-level HierarchicalMoE cascade
  training/            # hierarchical CE + focal + taxonomic cost-matrix loss,
                       #   feature distillation (BioCLIP or any embedding teacher),
                       #   dataset, Mixup/CutMix, Trainer
  export/              # trunk+heads ONNX, INT8 PTQ, TFLite conversion
notebooks/             # runnable Kaggle entry points (data → train → export)
tests/                 # unit tests covering all of the above
scripts/               # notebook generator + GBIF bulk downloader
```

## Backbones

The default on-device backbone is a **MobileNetV4-style UIB stack**
(`mnv4_small` / `mnv4_medium`) — depthwise-separable, quantization-friendly,
strong accuracy/latency on CPU/NPU.

**On MobileNetV5** (released June 2025): it is a single ~300M-parameter encoder
built for Gemma 3n (768×768 inputs, sparse attention, RMSNorm/GELU). The only
public pretrained weights are under the **Gemma license** and its classification
heads are marked WIP. It is not a drop-in replacement for the compact on-device
trunk, so MobileNetV4 remains the default. A `timm:<model>` seam is provided for
experimentation; it creates the model with `num_classes=0` and returns pooled
`(B, num_features)` embeddings:

```python
from src.models import build_backbone
backbone = build_backbone("timm:mobilenetv5_base")   # requires `pip install timm`
```

## Quickstart

### Run the tests (CPU)

```bash
python -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest tests/ -q
```

### Run on Kaggle (the intended workflow)

Each folder under `notebooks/` is one pushable Kaggle kernel (notebook +
`kernel-metadata.json`):

| Notebook | Purpose | Accelerator |
|----------|---------|-------------|
| `01-data-pipeline.ipynb` | data campaign: GBIF census → sampling → shard download (curate + 320-px resize) → merged manifest | CPU |
| `02-train-moe.ipynb` | build tree → MoE + loss → train (± distillation) → checkpoints | **GPU** |
| `03-export-tflite.ipynb` | load checkpoints → trunk+heads ONNX → INT8 trunk + FP16 heads → `.tflite` bundle | CPU |

Each notebook installs the package from GitHub in its setup cell
(`GITHUB_REPO`). Artifacts flow through Kaggle datasets: the smoke dataset
[yoanndev90/open-insect-id-v2](https://www.kaggle.com/datasets/yoanndev90/open-insect-id-v2)
(curated manifest + images),
[yoanndev90/open-insect-id-checkpoints](https://www.kaggle.com/datasets/yoanndev90/open-insect-id-checkpoints)
(trained `moe_state.pt` + `taxonomy.json`, published by `02` on its first
run), and — for the 40k-species campaign — `open-insect-id-v2-meta` (census +
sampling), `open-insect-id-v2-data-00..11` (image shards) and
`open-insect-id-v2-manifest` (per-shard manifest parts + the merged training
manifest), all published by `01` depending on its `PHASE`. Notebook `02`
consumes the manifest + shards, `03` the checkpoints.

### Bulk GBIF metadata (large campaigns)

Paging `/occurrence/search` once per species is the wrong tool at 40k species:
GBIF rate-limits it and the sampling phase alone can take days. Request one
asynchronous Darwin Core Archive instead, then join `occurrence.txt` and
`multimedia.txt` locally:

```bash
export GBIF_USER=... GBIF_PASSWORD=... GBIF_EMAIL=...
python scripts/gbif_bulk.py --out data/candidates.parquet
```

The output has one row per image candidate (`gbif_id`, lineage, `url`,
`license`, `rights_holder`, `creator`, `host`). GBIF does not host the image
bytes, so the downloader still fetches them from the publishers — but with
host-aware limits: iNaturalist's open-data S3 is treated as bulk storage
(64 req/s) and `original.jpg` is rewritten to the 500-px `medium.jpg`
(~13x less bandwidth for a 320-px target). Small publisher sites keep a
politeness cap, and permanent 4xx responses are not retried.

Training is **resumable**: `02` checkpoints model + optimizer every 5 epochs
(`checkpoints/last.pt`, also pushed to the checkpoints dataset) and stops
cleanly once its wall-clock budget is spent, so a run cut short by the kernel
limit or by GPU quota continues on the next execution instead of restarting.

### Use as a library

```python
from src.models import HierarchicalMoE, TaxonomyTree
from src.training import CombinedTaxonomicLoss, build_dataloaders
from src.export import export_moe

tree = TaxonomyTree.load("taxonomy.json")
model = HierarchicalMoE(
    tree, backbone_name="mnv4_medium", width_mult=0.75,
    head_dim=256, pooling="gem", beam_width=3,
    tau_order=0.85, tau_levels=(0.85, 0.80, 0.70, 0.50),
)
res = model.route(image_tensor)      # inference on one image
print(res.describe())                # deepest certain taxon + confidence
```

## Key ideas from the engineering plan

- **Hierarchical loss** — per-level weighted CE plus a **taxonomic cost-matrix**
  penalty driven by tree distance (LCA depth) between predicted and true
  species. The default weights are `(2, 2, 2, 1)`, not the old order-heavy
  `(8, 4, 2, 1)`; tune them on validation.
- **Focal loss** on genus/species to survive the long-tail distribution, with a
  species-balanced sampler available in `build_dataloaders`.
- **Beam search at every level + per-level rejection** to recover from an
  uncertain parent and report "Genus certain, species uncertain" fallbacks.
- **Post-hoc calibration** (`src.training.calibration`): per-level temperature
  scaling and thresholds selected for a target precision, with energy scores
  for open-set rejection.
- **Preprocessing inside the trunk** — ImageNet mean/std and GeM pooling are
  part of the exported graph, so training and Android cannot drift.
- **Occurrence-grouped validation splits** — near-duplicate GBIF images from
  one occurrence never straddle train/val.
- **DuckDB + Uber H3** for world-scale, RAM-safe occurrence cleaning and spatial
  outlier (mislabelled / lab specimen) removal.
- **Feature distillation** from BioCLIP or any teacher that returns embeddings
  (`FeatureDistillationLoss`, optional, needs `transformers` + GPU). The
  BioCLIP wrapper owns CLIP resize/normalization.
- **INT8 PTQ + TFLite** for NNAPI/Hexagon on-device inference; the export
  manifest carries preprocessing, routing thresholds, beam width and taxonomy
  hash.

## Dataset

The curated, world-scale insect image dataset is published on Kaggle — see
[`docs/dataset_card.md`](docs/dataset_card.md).

## License

MIT (see `LICENSE`). Note: any weights distilled from BioCLIP or MobileNetV5
inherit their upstream licenses — check before redistributing.
