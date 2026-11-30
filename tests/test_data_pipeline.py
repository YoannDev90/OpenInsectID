"""Tests for data-pipeline curation, spatial masking, and downloader naming."""

import io
from pathlib import Path

import pytest
from PIL import Image

from src.data_pipeline.curation import CurationConfig, curate_image, curate_directory
from src.data_pipeline.downloader import ImageDownloader, DownloadConfig
from src.data_pipeline.gbif import GBIFExtractor, TaxonLineage, OccurrenceRecord
from src.data_pipeline.spatial import SpatialProcessor, H3Config


# ------------------------------------------------------------------ curation

def _write_img(path, size=(300, 300), fmt="JPEG"):
    Image.new("RGB", size, color=(10, 120, 40)).save(path, fmt)


def test_curate_accepts_valid(tmp_path):
    p = tmp_path / "good.jpg"
    _write_img(p, (300, 300))
    v = curate_image(p)
    assert v.ok, v.reason


def test_curate_rejects_low_res(tmp_path):
    p = tmp_path / "small.jpg"
    _write_img(p, (100, 100))
    # Isolate the resolution check (disable the byte-size floor).
    v = curate_image(p, CurationConfig(min_resolution=224, min_bytes=0))
    assert not v.ok and "low_resolution" in v.reason


def test_curate_rejects_extreme_aspect(tmp_path):
    p = tmp_path / "wide.jpg"
    # Both sides >= min_resolution, but ratio 1200/250 = 4.8 > 3.0.
    _write_img(p, (1200, 250))
    v = curate_image(p, CurationConfig(min_resolution=224, max_aspect_ratio=3.0, min_bytes=0))
    assert not v.ok and "extreme_aspect" in v.reason


def test_curate_rejects_corrupt(tmp_path):
    p = tmp_path / "corrupt.jpg"
    p.write_bytes(b"not an image at all")
    v = curate_image(p)
    assert not v.ok


def test_curate_directory_counts(tmp_path):
    _write_img(tmp_path / "a.jpg", (300, 300))
    _write_img(tmp_path / "b.jpg", (100, 100))  # low res
    (tmp_path / "sub").mkdir()
    _write_img(tmp_path / "sub" / "c.png", (400, 400))
    verdicts = curate_directory(tmp_path, CurationConfig(min_resolution=224))
    assert len(verdicts) == 3
    assert sum(v.ok for v in verdicts) == 2


# ------------------------------------------------------------------ spatial

def test_presence_mask_and_outliers():
    import polars as pl

    # Species concentrated around Paris (48.85, 2.35). Give >=3 occurrences in
    # one H3 cell so a mask forms, plus one far-away outlier.
    lat, lon = 48.8566, 2.3522
    rows = []
    for _ in range(5):
        rows.append(("Carabus auratus", lat + 0.0001, lon + 0.0001))
    rows.append(("Carabus auratus", 40.0, -3.7))  # Madrid -> outlier

    df = pl.DataFrame(
        {
            "species": [r[0] for r in rows],
            "decimalLatitude": [r[1] for r in rows],
            "decimalLongitude": [r[2] for r in rows],
        }
    )
    sp = SpatialProcessor(H3Config(resolution=5, min_occurrences_per_cell=3))
    mask = sp.build_presence_mask(df)
    assert "Carabus auratus" in mask
    clean, stats = sp.clean(df)
    assert stats["outliers"] >= 1
    assert len(clean) < len(df)


def test_duckdb_load(tmp_path):
    pl = pytest.importorskip("polars")
    df = pl.DataFrame(
        {
            "gbifID": ["1", "2", "3"],
            "species": ["A", "A", None],  # dropped (incomplete lineage)
            "genus": ["A", "A", "A"],
            "family": ["A", "A", "A"],
            "order": ["Coleoptera", "Coleoptera", "Coleoptera"],
            "decimalLatitude": [48.8, 48.8, 48.8],
            "decimalLongitude": [2.3, 2.3, 2.3],
            "countryCode": ["FR", "FR", "FR"],
            "basisOfRecord": ["HUMAN_OBSERVATION"] * 3,
            "media": ["u", "u", "u"],
            "issues": ["", "COORDINATE_INVALID", ""],
        }
    )
    tsv = tmp_path / "occ.tsv"
    df.write_csv(tsv, separator="\t")
    sp = SpatialProcessor()
    out = sp.load_occurrences(tsv)
    # Row with null species dropped; row with COORDINATE_INVALID dropped.
    assert len(out) == 1
    # gbifID may be inferred as int or str depending on the reader.
    assert str(out["gbifID"][0]) == "1"


def test_duckdb_load_without_optional_issues_column(tmp_path):
    """GBIF exports vary; a missing `issues` column must not crash the loader."""
    import polars as pl

    df = pl.DataFrame(
        {
            "gbifID": ["1"],
            "species": ["A"],
            "genus": ["A"],
            "family": ["A"],
            "order": ["Coleoptera"],
            "decimalLatitude": [48.8],
            "decimalLongitude": [2.3],
            "countryCode": ["FR"],
            "basisOfRecord": ["HUMAN_OBSERVATION"],
            "media": ["u"],
        }
    )
    tsv = tmp_path / "occ_no_issues.tsv"
    df.write_csv(tsv, separator="\t")
    out = SpatialProcessor().load_occurrences(tsv)
    assert len(out) == 1 and str(out["gbifID"][0]) == "1"


def test_duckdb_load_missing_required_column_raises(tmp_path):
    import polars as pl

    df = pl.DataFrame(
        {
            "gbifID": ["1"],
            "genus": ["A"],
            "family": ["A"],
            "order": ["Coleoptera"],
            "decimalLatitude": [48.8],
            "decimalLongitude": [2.3],
        }
    )
    tsv = tmp_path / "occ_no_species.tsv"
    df.write_csv(tsv, separator="\t")
    with pytest.raises(ValueError, match="required columns"):
        SpatialProcessor().load_occurrences(tsv)


# ---------------------------------------------------------------- downloader

def test_content_hash_and_dedup():
    d = ImageDownloader(DownloadConfig())
    a = d.content_hash(b"abc")
    b = d.content_hash(b"abc")
    assert a == b
    assert a != d.content_hash(b"abd")


def test_relative_path_sanitizes():
    d = ImageDownloader()
    rec = OccurrenceRecord(
        gbif_id="1",
        lineage=TaxonLineage(
            order="Coleoptera", family="Carabidae", genus="Carabus",
            species="Carabus/auratus",
        ),
        image_urls=["http://x/a.jpg"],
    )
    p = d.relative_path(rec)
    parts = p.parts
    assert parts[0] == "Coleoptera"
    assert parts[1] == "Carabidae"
    # Slash in species must be sanitized into a single path segment.
    assert "/" not in parts[3]
    assert len(parts) == 4


# ---------------------------------------------------------------- gbif parse

def test_gbif_lineage_and_media_parse():
    raw = {
        "key": 123,
        "order": "Coleoptera",
        "family": "Carabidae",
        "genus": "Carabus",
        "species": "Carabus auratus",
        "taxonKey": 999,
        "decimalLatitude": 48.8,
        "decimalLongitude": 2.3,
        "countryCode": "FR",
        "media": [{"type": "StillImage", "identifier": "http://img/1.jpg"}],
    }
    ex = GBIFExtractor()
    rec = ex._parse(raw)
    assert rec is not None
    assert rec.lineage.order == "Coleoptera"
    assert rec.lineage.is_complete
    assert rec.image_urls == ["http://img/1.jpg"]


def test_gbif_parse_skips_medialess():
    raw = {"key": 1, "order": "Coleoptera", "media": []}
    ex = GBIFExtractor()
    assert ex._parse(raw) is None


def test_gbif_media_ignores_non_still_image():
    """A Sound/Video media item must never become an image URL."""
    raw = {
        "key": 1,
        "order": "Coleoptera",
        "issues": [],
        "media": [{"type": "Sound", "identifier": "http://x/audio.mp3"}],
    }
    ex = GBIFExtractor()
    assert ex._image_urls(raw) == []
    assert ex._parse(raw) is None


def test_gbif_params_filters():
    ex = GBIFExtractor()
    params = ex._params(0)
    assert params["classKey"] == 216
    assert params["mediaType"] == "StillImage"
    assert params["occurrenceStatus"] == "PRESENT"
    assert "HUMAN_OBSERVATION" in params["basisOfRecord"]


# ------------------------------------------- sync wrappers inside Jupyter
# ipykernel runs an event loop in the calling thread, so asyncio.run() would
# raise "cannot be called from a running event loop". The *_sync wrappers must
# work there too -- that is where the Kaggle notebooks execute.


def test_run_async_nested_in_running_loop():
    import asyncio

    from src.data_pipeline._compat import run_async

    async def inner():
        return 42

    async def outer():
        return run_async(inner())

    assert asyncio.run(outer()) == 42


def test_extract_sync_inside_running_loop(monkeypatch):
    import asyncio

    ex = GBIFExtractor()

    async def fake_extract(**kwargs):
        return ["record"]

    monkeypatch.setattr(ex, "extract", fake_extract)

    async def call_from_loop():
        return ex.extract_sync(max_records=1)

    assert asyncio.run(call_from_loop()) == ["record"]


def test_download_sync_inside_running_loop(monkeypatch):
    import asyncio

    from src.data_pipeline.downloader import DownloadResult

    dl = ImageDownloader(DownloadConfig())

    async def fake_download(records, session=None):
        return DownloadResult(ok=3)

    monkeypatch.setattr(dl, "download_records", fake_download)

    async def call_from_loop():
        return dl.download_sync([])

    assert asyncio.run(call_from_loop()).ok == 3


def test_gbif_query_repeats_basis_of_record():
    """GBIF400s on comma-joined enums: the key must repeat instead."""
    ex = GBIFExtractor()
    q = ex._query(0)
    bor = [v for k, v in q if k == "basisOfRecord"]
    assert bor == ["HUMAN_OBSERVATION", "PRESERVED_SPECIMEN"]
    assert all("," not in v for v in bor)
    assert ("classKey", "216") in q
    assert ("limit", "300") in q


# ------------------------------------------------------ downloader optimization

def test_inaturalist_urls_use_open_data_medium():
    from src.data_pipeline.downloader import optimized_image_url

    s3 = "https://inaturalist-open-data.s3.amazonaws.com/photos/604651399/original.jpg"
    assert optimized_image_url(s3).endswith("/photos/604651399/medium.jpg")
    static = "https://static.inaturalist.org/photos/604651399/large.jpeg"
    assert optimized_image_url(static) == (
        "https://inaturalist-open-data.s3.amazonaws.com/photos/604651399/medium.jpeg"
    )
    # Already-small renditions and unrelated hosts stay untouched.
    small = "https://inaturalist-open-data.s3.amazonaws.com/photos/1/small.jpg"
    assert optimized_image_url(small) == small
    other = "https://www.e-butterfly.org/attachments/observations/med/x.jpg"
    assert optimized_image_url(other) == other


def test_bulk_hosts_get_a_higher_rate_limit_and_priority():
    from src.data_pipeline.downloader import (
        DEFAULT_HOST_RPS,
        INAT_S3_HOST,
        ImageDownloader,
        host_priority,
    )

    dl = ImageDownloader(DownloadConfig())
    s3_limiter = dl._limiter(f"https://{INAT_S3_HOST}/photos/1/medium.jpg")
    eb_limiter = dl._limiter("https://www.e-butterfly.org/attachments/observations/med/x.jpg")
    assert s3_limiter.interval < eb_limiter.interval
    assert DEFAULT_HOST_RPS[INAT_S3_HOST] >= 32
    assert host_priority(f"https://{INAT_S3_HOST}/photos/1/medium.jpg") < host_priority(
        "https://www.e-butterfly.org/attachments/observations/med/x.jpg"
    )


class _Resp:
    def __init__(self, status: int, data: bytes = b"", headers=None):
        self.status = status
        self._data = data
        self.headers = headers or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def read(self):
        return self._data


class _Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[str] = []

    def get(self, url, **kwargs):
        self.calls.append(url)
        return self.responses.pop(0)


def test_permanent_4xx_is_not_retried():
    from src.data_pipeline._compat import run_async

    dl = ImageDownloader(DownloadConfig(min_bytes=1, max_retries=3))
    session = _Session([_Resp(404)])
    assert run_async(dl.fetch(session, "https://example.org/missing.jpg")) is None
    assert len(session.calls) == 1
    assert dl._results.http_4xx == 1


def test_medium_404_falls_back_to_original_url():
    from src.data_pipeline._compat import run_async

    dl = ImageDownloader(DownloadConfig(min_bytes=1, max_retries=1))
    original = "https://inaturalist-open-data.s3.amazonaws.com/photos/1/original.jpg"
    session = _Session([_Resp(404), _Resp(200, b"x" * 2048)])
    assert run_async(dl.fetch(session, original)) == b"x" * 2048
    assert session.calls[0].endswith("/medium.jpg")
    assert session.calls[1] == original
