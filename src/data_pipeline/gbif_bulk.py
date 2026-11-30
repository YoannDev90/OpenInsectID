"""Bulk GBIF occurrence downloads -> image candidate table.

The GBIF search API is not meant for tens of thousands of species: the official
route is an asynchronous Darwin Core Archive (DwC-A) download.  GBIF does not
host the image bytes, but the archive's ``multimedia.txt`` contains every media
URL, licence and attribution field, which is exactly the candidate table the
image downloader needs.

Usage (credentials come from the environment)::

    export GBIF_USER=...
    export GBIF_PASSWORD=...
    export GBIF_EMAIL=...
    python scripts/gbif_bulk.py --out data/candidates.parquet

The download is asynchronous: the script requests it, polls until ``SUCCEEDED``
and then streams the ZIP to disk.
"""

from __future__ import annotations

import os
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl

GBIF_API = "https://api.gbif.org/v1"
DOWNLOAD_REQUEST = f"{GBIF_API}/occurrence/download/request"
DOWNLOAD_STATUS = f"{GBIF_API}/occurrence/download"


@dataclass
class GBIFDownloadConfig:
    username: str
    password: str
    email: str
    format: str = "DWCA"
    send_notification: bool = True
    poll_interval: float = 30.0
    timeout: float = 120.0

    @classmethod
    def from_env(cls) -> "GBIFDownloadConfig":
        user = os.environ.get("GBIF_USER") or os.environ.get("GBIF_USERNAME")
        password = os.environ.get("GBIF_PASSWORD")
        email = os.environ.get("GBIF_EMAIL")
        missing = [
            name
            for name, value in (
                ("GBIF_USER", user),
                ("GBIF_PASSWORD", password),
                ("GBIF_EMAIL", email),
            )
            if not value
        ]
        if missing:
            raise RuntimeError("missing GBIF credentials: " + ", ".join(missing))
        return cls(username=user, password=password, email=email)


def build_predicate(
    class_key: int = 216,
    *,
    has_coordinate: bool = True,
    occurrence_status: str = "PRESENT",
    basis_of_record: tuple[str, ...] | None = None,
) -> dict:
    """Predicate for one bulk Insecta download.

    ``mediaType`` is not a documented download predicate, so StillImage is
    filtered from ``multimedia.txt`` after the archive is downloaded.
    """
    predicates: list[dict] = [
        {"type": "equals", "key": "TAXON_KEY", "value": str(class_key)},
        {
            "type": "equals",
            "key": "HAS_COORDINATE",
            "value": "true" if has_coordinate else "false",
        },
        {"type": "equals", "key": "OCCURRENCE_STATUS", "value": occurrence_status},
    ]
    if basis_of_record:
        predicates.append(
            {
                "type": "in",
                "key": "BASIS_OF_RECORD",
                "values": list(basis_of_record),
            }
        )
    return {"type": "and", "predicates": predicates}


def request_download(config: GBIFDownloadConfig, predicate: dict) -> str:
    """Submit a download request and return its key."""
    import requests

    payload = {
        "creator": config.username,
        "notificationAddresses": [config.email],
        "sendNotification": config.send_notification,
        "format": config.format,
        "predicate": predicate,
    }
    resp = requests.post(
        DOWNLOAD_REQUEST,
        auth=(config.username, config.password),
        json=payload,
        timeout=config.timeout,
    )
    resp.raise_for_status()
    return resp.text.strip()


def download_status(key: str, timeout: float = 60.0) -> dict:
    import requests

    resp = requests.get(f"{DOWNLOAD_STATUS}/{key}", timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def wait_for_download(
    key: str,
    *,
    poll_interval: float = 30.0,
    timeout: float | None = None,
) -> str:
    """Poll until the download succeeds and return its ZIP URL."""
    started = time.monotonic()
    while True:
        status = download_status(key)
        state = status.get("status")
        if state == "SUCCEEDED":
            link = status.get("downloadLink")
            if not link:
                raise RuntimeError(f"download {key} succeeded without a link")
            return link
        if state in {"FAILED", "KILLED", "CANCELLED"}:
            raise RuntimeError(
                f"GBIF download {key} ended in {state}: {status.get('error') or status}"
            )
        if timeout is not None and time.monotonic() - started > timeout:
            raise TimeoutError(f"GBIF download {key} not ready after {timeout}s")
        time.sleep(poll_interval)


def download_archive(url: str, dest: str | Path, timeout: float = 300.0) -> Path:
    """Stream a prepared DwC-A ZIP to disk."""
    import requests

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        tmp = dest.with_name(dest.name + ".part")
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
        tmp.replace(dest)
    return dest


def _extract_members(zip_path: str | Path, workdir: str | Path) -> tuple[Path, Path]:
    """Extract occurrence.txt and multimedia.txt (case-insensitive)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    found: dict[str, Path] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            name = Path(member).name.lower()
            if name in {"occurrence.txt", "multimedia.txt"}:
                target = workdir / name
                with zf.open(member) as src, target.open("wb") as dst:
                    while chunk := src.read(1024 * 1024):
                        dst.write(chunk)
                found[name] = target
    missing = {"occurrence.txt", "multimedia.txt"} - set(found)
    if missing:
        raise ValueError(f"DwC-A is missing {sorted(missing)}")
    return found["occurrence.txt"], found["multimedia.txt"]


def _scan(path: Path, wanted: tuple[str, ...]) -> pl.LazyFrame:
    lf = pl.scan_csv(
        path,
        separator="\t",
        infer_schema_length=0,
        truncate_ragged_lines=True,
    )
    available = set(lf.collect_schema().names())
    missing = {"gbifID"} - available
    if missing:
        raise ValueError(f"{path.name} is missing {sorted(missing)}")
    return lf.select([c for c in wanted if c in available])


def parse_dwca_candidates(
    zip_path: str | Path,
    out_path: str | Path,
    *,
    max_rows: int | None = None,
) -> Path:
    """Join occurrence.txt + multimedia.txt into one image-candidate parquet.

    Output columns: ``gbif_id, order, family, genus, species, url, license,
    rights_holder, creator, host``.  The URL is kept as published; the image
    downloader rewrites iNaturalist originals to the S3 ``medium`` rendition.
    """
    import tempfile

    out_path = Path(out_path)
    with tempfile.TemporaryDirectory(prefix="gbif-dwca-") as tmp:
        occ_path, media_path = _extract_members(zip_path, tmp)
        occ = _scan(
            occ_path,
            ("gbifID", "order", "family", "genus", "species", "taxonRank"),
        )
        media = _scan(
            media_path,
            (
                "gbifID",
                "identifier",
                "type",
                "format",
                "license",
                "rightsHolder",
                "creator",
            ),
        )
        # Normalise optional attribution columns so the select below is stable.
        media_names = set(media.collect_schema().names())
        media = media.with_columns(
            [
                pl.col(c) if c in media_names else pl.lit(None).alias(c)
                for c in ("license", "rightsHolder", "creator")
            ]
        )
        joined = (
            occ.join(media, on="gbifID", how="inner")
            .filter(pl.col("type").str.to_lowercase() == "stillimage")
            .filter(pl.col("identifier").str.starts_with("http"))
            .filter(
                pl.col("species").is_not_null()
                & (pl.col("species") != "")
                & pl.col("order").is_not_null()
                & pl.col("family").is_not_null()
                & pl.col("genus").is_not_null()
            )
            .select(
                pl.col("gbifID").alias("gbif_id"),
                "order",
                "family",
                "genus",
                "species",
                pl.col("identifier").alias("url"),
                pl.col("license").alias("license"),
                pl.col("rightsHolder").alias("rights_holder"),
                pl.col("creator").alias("creator"),
                pl.col("identifier")
                .str.extract(r"https?://([^/]+)", 1)
                .alias("host"),
            )
            .unique(subset=["gbif_id", "url"])
        )
        if max_rows is not None:
            joined = joined.head(max_rows)
        df = joined.collect()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_name(out_path.name + ".tmp")
        df.write_parquet(tmp_out)
        tmp_out.replace(out_path)
    return out_path
