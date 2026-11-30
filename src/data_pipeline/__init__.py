"""Data pipeline: GBIF ingestion, DuckDB/H3 spatial processing, async image
download, and automated curation (sections 1 and 2 of the plan).
"""

from .gbif import GBIFExtractor, GBIFConfig, TaxonLineage
from .gbif_bulk import (
    GBIFDownloadConfig,
    build_predicate,
    download_archive,
    parse_dwca_candidates,
    request_download,
    wait_for_download,
)
from .spatial import SpatialProcessor, H3Config
from .downloader import ImageDownloader, DownloadConfig
from .curation import CurationConfig, curate_image, curate_directory
from .campaign import (
    CampaignConfig,
    SamplingIndex,
    census_sync,
    sample_sync,
    download_sync,
    merge_manifests,
    write_shard_manifest,
)

__all__ = [
    "GBIFExtractor",
    "GBIFConfig",
    "TaxonLineage",
    "GBIFDownloadConfig",
    "build_predicate",
    "request_download",
    "wait_for_download",
    "download_archive",
    "parse_dwca_candidates",
    "SpatialProcessor",
    "H3Config",
    "ImageDownloader",
    "DownloadConfig",
    "CurationConfig",
    "curate_image",
    "curate_directory",
    "CampaignConfig",
    "SamplingIndex",
    "census_sync",
    "sample_sync",
    "download_sync",
    "merge_manifests",
    "write_shard_manifest",
]
