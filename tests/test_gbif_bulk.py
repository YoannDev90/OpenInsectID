"""Tests for the bulk GBIF DwC-A candidate builder (no network)."""

from __future__ import annotations

import zipfile

import polars as pl
import pytest

from src.data_pipeline import gbif_bulk
from src.data_pipeline.gbif_bulk import build_predicate, parse_dwca_candidates


def test_build_predicate_contains_taxon_and_coordinate_filters():
    pred = build_predicate(216, basis_of_record=("HUMAN_OBSERVATION",))
    assert pred["type"] == "and"
    keys = {p["key"]: p for p in pred["predicates"]}
    assert keys["TAXON_KEY"]["value"] == "216"
    assert keys["HAS_COORDINATE"]["value"] == "true"
    assert keys["OCCURRENCE_STATUS"]["value"] == "PRESENT"
    assert keys["BASIS_OF_RECORD"]["values"] == ["HUMAN_OBSERVATION"]


def _write_dwca(path) -> None:
    occurrence = pl.DataFrame(
        {
            "gbifID": ["1", "2", "3"],
            "order": ["Coleoptera", "Coleoptera", "Coleoptera"],
            "family": ["Carabidae", "Carabidae", "Carabidae"],
            "genus": ["Carabus", "Carabus", "Carabus"],
            "species": ["Carabus auratus", "Carabus auratus", ""],
        }
    )
    media = pl.DataFrame(
        {
            "gbifID": ["1", "1", "2", "3"],
            "identifier": [
                "https://inaturalist-open-data.s3.amazonaws.com/photos/1/original.jpg",
                "https://inaturalist-open-data.s3.amazonaws.com/photos/1/original.jpg",
                "https://example.org/sound.mp3",
                "https://example.org/image.jpg",
            ],
            "type": ["StillImage", "StillImage", "Sound", "StillImage"],
            "format": ["image/jpeg", "image/jpeg", "audio/mpeg", "image/jpeg"],
            "license": ["CC-BY", "CC-BY", "CC-BY", "CC-BY"],
            "rightsHolder": ["A", "A", "B", "C"],
            "creator": ["A", "A", "B", "C"],
        }
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("occurrence.txt", occurrence.write_csv(separator="\t"))
        zf.writestr("multimedia.txt", media.write_csv(separator="\t"))


def test_parse_dwca_keeps_only_complete_still_images(tmp_path):
    archive = tmp_path / "insecta.zip"
    _write_dwca(archive)
    out = parse_dwca_candidates(archive, tmp_path / "candidates.parquet")
    df = pl.read_parquet(out)
    assert df.height == 1  # duplicate URL collapsed; Sound and empty species dropped
    assert set(df.columns) == {
        "gbif_id", "order", "family", "genus", "species",
        "url", "license", "rights_holder", "creator", "host",
    }
    row = df.row(0, named=True)
    assert row["gbif_id"] == "1"
    assert row["host"] == "inaturalist-open-data.s3.amazonaws.com"
    assert row["license"] == "CC-BY"


def test_wait_for_download_returns_link(monkeypatch):
    monkeypatch.setattr(
        gbif_bulk,
        "download_status",
        lambda key: {"status": "SUCCEEDED", "downloadLink": "https://example.org/x.zip"},
    )
    assert gbif_bulk.wait_for_download("abc", poll_interval=0) == "https://example.org/x.zip"


def test_wait_for_download_raises_on_failure(monkeypatch):
    monkeypatch.setattr(
        gbif_bulk,
        "download_status",
        lambda key: {"status": "FAILED", "error": "bad predicate"},
    )
    with pytest.raises(RuntimeError, match="FAILED"):
        gbif_bulk.wait_for_download("abc", poll_interval=0)
