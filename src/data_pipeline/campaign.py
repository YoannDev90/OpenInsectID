"""Data campaign: 40k species x up to 150 images (architecture doc section 9).

Four resumable phases. Every artifact is written atomically (temp file +
rename) and existing artifacts are skipped, so a killed Kaggle session simply
resumes on the next run:

1. ``census``    - page GBIF's ``speciesKey`` facet for species with at least
                   ``min_occurrences`` eligible occurrences ->
                   ``census/page-*.parquet``, merged into ``census.parquet``
                   plus the deterministic ``shards.parquet`` assignment.
2. ``sample``    - one occurrence page (``limit=300``) per species ->
                   ``sampling/part-*.parquet`` (500 species per part, in
                   census order: stable across runs).
3. ``download``  - per shard: fetch -> curate -> resize -> q85 JPEG into the
                   taxonomic tree, capped per species; writes the shard's
                   ``manifest.parquet``.
4. ``manifest``  - merge the per-shard manifests into the training manifest
                   with a ``shard`` column (dataset slug) for multi-root
                   loading.

HTTP is injected (``fetch`` callables) so every phase driver is unit-testable
without network; the ``*_sync`` wrappers open a real aiohttp session.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from ._compat import run_async
from .curation import CurationConfig
from .downloader import (
    DEFAULT_HOST_RPS,
    DownloadConfig,
    ImageDownloader,
    host_priority,
    optimized_image_url,
)
from .gbif import GBIF_SEARCH_URL, GBIFConfig, GBIFExtractor

log = logging.getLogger(__name__)

# Shared manifest schema (one row per curated image file).
MANIFEST_SCHEMA = {
    "image_path": pl.Utf8,
    "order": pl.Utf8,
    "family": pl.Utf8,
    "genus": pl.Utf8,
    "species": pl.Utf8,
}

# One row per sampled candidate image URL.
SAMPLE_SCHEMA = {
    "species_key": pl.Int64,
    "gbif_id": pl.Utf8,
    "url": pl.Utf8,
    "order": pl.Utf8,
    "family": pl.Utf8,
    "genus": pl.Utf8,
    "species": pl.Utf8,
    "lat": pl.Float64,
    "lon": pl.Float64,
    "country": pl.Utf8,
}


@dataclass
class CampaignConfig:
    """Sizing knobs for the 40k x 150 campaign (docs section 9)."""

    gbif: GBIFConfig = field(default_factory=GBIFConfig)
    curation: CurationConfig = field(default_factory=CurationConfig)
    # Census: which species are worth sampling.
    min_occurrences: int = 50
    facet_page: int = 1000
    target_species: int = 40_000
    n_shards: int = 12
    curation_yield: float = 0.65  # sampled candidates that survive curation
    # Sampling: candidates gathered per species.
    sample_limit: int = 300
    part_species: int = 500
    # A part is fetched in several waves: the initial pass plus retries that
    # ride out GBIF throttle storms (escalating pause between waves).
    sample_waves: int = 4
    sample_wave_pause: float = 60.0  # s before wave n+1; x4 each, capped at 900
    # Download: what lands on disk.
    max_images_per_species: int = 150
    image_size: int = 320  # stored long side; the 224-px quality floor wins
    jpeg_quality: int = 85
    download_concurrency: int = 64  # image fetches in flight (global)
    species_concurrency: int = 16  # species worked on in parallel
    per_domain_rps: float = 4.0  # fallback for small publishers
    host_rps: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_HOST_RPS))
    download_timeout: float = 15.0
    download_max_retries: int = 3
    prefer_medium_images: bool = True
    sample_concurrency: int = 8  # GBIF sample requests in flight
    request_interval: float = 0.15  # min seconds between GBIF request starts
    max_shard_bytes: int = 18 * 1024**3  # /kaggle/working guard (20 GB cap)


# --------------------------------------------------------------------- atomic


def write_parquet_atomic(df: pl.DataFrame, path: str | Path) -> Path:
    """Write a parquet file via temp + rename (crash-safe resume)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.write_parquet(tmp)
    tmp.replace(path)
    return path


# GBIF throttles "depending on server load": a 429 is normal, not an error.
# It gets a patient budget of its own (doubling waits, Retry-After honoured)
# on top of the regular transient retries, and halves the request pace. The
# ceiling matches what GBIF actually accepts from one IP: v6 logged 30k
# rejections in 9 h pinned at a 2 s ceiling (only ~1 accepted request in 6),
# so backing off to 6 s keeps the accepted throughput far more politely.
GBIF_429_TRIES = 5
GBIF_429_BACKOFF = 10.0  # s before the first 429 retry; doubles each time
GBIF_MAX_INTERVAL = 6.0  # AIMD ceiling for the gate (base interval 0.15 s)


class RequestGate:
    """Spaces request starts by >= interval while allowing overlap.

    ``penalize``/``relax`` implement AIMD pacing: a 429 doubles the interval
    (up to ``ceiling``), each success halves it back toward the base — GBIF's
    limit moves with server load, so the pace must adapt both ways.
    """

    def __init__(self, interval: float, ceiling: float = GBIF_MAX_INTERVAL):
        self.base = interval
        self.interval = interval
        self.ceiling = ceiling
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        if wait > 0:
            await asyncio.sleep(wait)

    def penalize(self) -> None:
        """On HTTP 429: halve throughput by doubling the pacing interval."""
        self.interval = min(self.interval * 2, self.ceiling)

    def relax(self) -> None:
        """On success: undo half of the throttling, never below the base."""
        if self.interval > self.base:
            self.interval = max(self.interval / 2, self.base)


def _retry_after(resp) -> float | None:
    """Seconds from a sane ``Retry-After`` header, if the response carries one."""
    try:
        value = float(resp.headers.get("Retry-After"))
    except (TypeError, ValueError):
        return None
    return value if 0 < value <= 300 else None


def gbif_fetcher(session, cfg: GBIFConfig, interval: float = 0.15):
    """Async ``fetch(query) -> dict`` with pacing, retries and 429 backoff.

    Load-dependent 429s are not plain retries: each one halves the request
    pace (AIMD, restored on success) and waits a patient doubling delay
    (honouring ``Retry-After``) out of a dedicated ``GBIF_429_TRIES`` budget,
    so a throttle storm can't sink a whole part after 3 quick attempts.
    """
    gate = RequestGate(interval)

    async def fetch(query: list[tuple[str, str]]) -> dict:
        import aiohttp

        last: Exception | None = None
        n429 = 0
        total = cfg.max_retries + GBIF_429_TRIES
        for attempt in range(total):
            await gate.wait()
            delay = cfg.backoff ** attempt
            try:
                async with session.get(
                    GBIF_SEARCH_URL,
                    params=query,
                    timeout=aiohttp.ClientTimeout(total=cfg.timeout),
                ) as resp:
                    if resp.status == 429:
                        n429 += 1
                        gate.penalize()
                        ra = _retry_after(resp)
                        delay = ra or min(
                            GBIF_429_BACKOFF * 2 ** (n429 - 1),
                            GBIF_429_BACKOFF * 2 ** (GBIF_429_TRIES - 1),
                        )
                        last = RuntimeError("HTTP 429 (rate limited)")
                        # Visible in the kernel logs: silent 429s were eating
                        # the wall clock with no trace in the previous run.
                        log.warning(
                            "GBIF 429 (try %d/%d, Retry-After %s): waiting %.0f s, "
                            "pace now %.2f s/req",
                            attempt + 1, total,
                            f"{ra:.0f} s" if ra else "none",
                            delay, gate.interval,
                        )
                    elif resp.status >= 500:
                        last = RuntimeError(f"HTTP {resp.status}")
                    else:
                        resp.raise_for_status()
                        gate.relax()
                        return await resp.json()
            except Exception as e:  # noqa: BLE001 - retry any transient error
                last = e
            if attempt + 1 < total:  # never sleep after the final try
                await asyncio.sleep(delay)
        raise RuntimeError(f"GBIF request failed after {total} tries: {last}")

    fetch.gate = gate  # exposed for tests: observe the AIMD pace
    return fetch


# --------------------------------------------------------------------- census


def census_params(cfg: CampaignConfig, offset: int) -> list[tuple[str, str]]:
    """Occurrence-search query for one page of the speciesKey facet."""
    query = [
        p
        for p in GBIFExtractor(cfg.gbif)._query(0)
        if p[0] not in ("limit", "offset")
    ]
    query += [
        ("limit", "0"),
        ("facet", "speciesKey"),
        ("facetLimit", str(cfg.facet_page)),
        ("facetMincount", str(cfg.min_occurrences)),
        ("facetOffset", str(offset)),
    ]
    return query


def parse_census_page(payload: dict) -> list[tuple[int, int]]:
    """[(species_key, eligible_occurrence_count)] from one facet page."""
    facets = payload.get("facets") or []
    if not facets:
        return []
    return [
        (int(c["name"]), int(c["count"]))
        for c in facets[0].get("counts") or []
        if str(c.get("name", "")).lstrip("-").isdigit()
    ]


def plan_shards(census: pl.DataFrame, cfg: CampaignConfig) -> pl.DataFrame:
    """Deterministic species -> shard assignment, balanced by est. images.

    Species are taken in census order (count desc, key asc) and packed into
    ``n_shards`` contiguous blocks whose estimated image totals stay close to
    ``total / n_shards``. Estimated images = occurrences x curation yield,
    capped at ``max_images_per_species``.
    """
    top = census.head(cfg.target_species)
    keys = top["species_key"].to_list()
    counts = top["occurrence_count"].to_list()
    est = [
        min(int(round(c * cfg.curation_yield)), cfg.max_images_per_species)
        for c in counts
    ]
    total = sum(est)
    target = total / max(cfg.n_shards, 1) if total else 0.0
    shard, acc, shards = 0, 0.0, []
    for e in est:
        if acc > 0 and acc + e > target and shard < cfg.n_shards - 1:
            shard += 1
            acc = 0.0
        shards.append(shard)
        acc += e
    return pl.DataFrame(
        {"species_key": keys, "shard": shards, "est_images": est},
        schema={"species_key": pl.Int64, "shard": pl.Int32, "est_images": pl.Int32},
    )


def finalize_census(out_dir: str | Path, cfg: CampaignConfig) -> Path:
    """Merge the facet pages into census.parquet + shards.parquet."""
    out = Path(out_dir)
    pages = sorted(out.glob("page-*.parquet"))
    if pages:
        df = pl.concat([pl.read_parquet(p) for p in pages])
        df = df.unique(subset=["species_key"], keep="first")
        df = df.sort(["occurrence_count", "species_key"], descending=[True, False])
    else:
        df = pl.DataFrame(
            schema={"species_key": pl.Int64, "occurrence_count": pl.Int64}
        )
    write_parquet_atomic(df, out / "census.parquet")
    write_parquet_atomic(plan_shards(df, cfg), out / "shards.parquet")
    log.info("census finalized: %d species", df.height)
    return out / "census.parquet"


async def run_census(cfg: CampaignConfig, out_dir: str | Path, fetch) -> Path:
    """Page the facet until a short page, writing one parquet per page.

    Resumes from the last stored page; a short last page means the facet is
    exhausted (only the final merge is missing).
    """
    out = Path(out_dir)
    final = out / "census.parquet"
    if final.exists():
        return final
    pages = sorted(out.glob("page-*.parquet"))
    if pages:
        last_offset = int(pages[-1].name[len("page-") : -len(".parquet")])
        if pl.read_parquet(pages[-1]).height < cfg.facet_page:
            return finalize_census(out, cfg)
        offset = last_offset + cfg.facet_page
    else:
        offset = 0
    while True:
        payload = await fetch(census_params(cfg, offset))
        rows = parse_census_page(payload)
        if rows:
            write_parquet_atomic(
                pl.DataFrame(
                    rows,
                    schema={"species_key": pl.Int64, "occurrence_count": pl.Int64},
                    orient="row",
                ),
                out / f"page-{offset:07d}.parquet",
            )
        if len(rows) < cfg.facet_page:
            break
        offset += cfg.facet_page
    return finalize_census(out, cfg)


def census_sync(cfg: CampaignConfig, out_dir: str | Path) -> Path:
    async def go():
        import aiohttp

        async with aiohttp.ClientSession() as session:
            fetch = gbif_fetcher(session, cfg.gbif, cfg.request_interval)
            return await run_census(cfg, out_dir, fetch)

    return run_async(go())


# -------------------------------------------------------------------- sampling


def sample_params(cfg: CampaignConfig, species_key: int) -> list[tuple[str, str]]:
    """One occurrence page (all campaign filters + the speciesKey)."""
    query = [
        p
        for p in GBIFExtractor(cfg.gbif)._query(0)
        if p[0] not in ("limit", "offset")
    ]
    query += [
        ("limit", str(cfg.sample_limit)),
        ("offset", "0"),
        ("speciesKey", str(species_key)),
    ]
    return query


def parse_sample_page(payload: dict, species_key: int) -> list[dict]:
    """Flat candidate rows (one per image URL) from one species' page."""
    rows: list[dict] = []
    seen: set[str] = set()
    for raw in payload.get("results") or []:
        urls = GBIFExtractor._image_urls(raw)
        if not urls:
            continue
        lin = GBIFExtractor._lineage_from(raw)
        if not lin.is_complete:
            continue  # image path needs the full order/family/genus/species
        for url in urls:
            if url in seen:
                continue
            seen.add(url)
            rows.append(
                {
                    "species_key": species_key,
                    "gbif_id": str(raw.get("key") or ""),
                    "url": url,
                    "order": lin.order,
                    "family": lin.family,
                    "genus": lin.genus,
                    "species": lin.species,
                    "lat": raw.get("decimalLatitude"),
                    "lon": raw.get("decimalLongitude"),
                    "country": raw.get("countryCode"),
                }
            )
    return rows


async def run_sample(
    cfg: CampaignConfig,
    census_path: str | Path,
    out_dir: str | Path,
    fetch,
    *,
    budget_min: float = 0.0,
    now=None,
) -> Path:
    """Sample every census species into deterministic part files.

    Parts that already exist are skipped, so an interrupted run resumes at the
    first missing part (500 species per part, census order). A species whose
    request fails is retried once inside the part; a part that still has
    failures raises WITHOUT being written (the next run refetches only that
    part). ``budget_min`` stops cleanly between parts, leaving the rest queued.
    """
    now = now or time.monotonic
    deadline = now() + budget_min * 60 if budget_min > 0 else None
    census_keys = pl.read_parquet(census_path)["species_key"].to_list()
    # Only the top `target_species` are assigned to shards; sampling the rest
    # would waste GBIF quota and storage because the download phase never sees
    # them. plan_shards() takes census.head(...), so the shard keys are a
    # census prefix and part names stay aligned with SamplingIndex.
    shards_path = Path(census_path).with_name("shards.parquet")
    if shards_path.exists():
        keys = pl.read_parquet(shards_path)["species_key"].to_list()
        if keys != census_keys[: len(keys)]:
            raise ValueError(
                "shards.parquet species keys must be a prefix of census order "
                "for SamplingIndex part alignment"
            )
    else:
        keys = census_keys
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(cfg.sample_concurrency)
    for start in range(0, len(keys), cfg.part_species):
        part = out / f"part-{start:06d}.parquet"
        if part.exists():
            continue
        if deadline is not None and now() >= deadline:
            log.info(
                "sample budget reached: %d/%d species done, next run resumes here",
                start, len(keys),
            )
            break
        chunk = keys[start : start + cfg.part_species]

        async def one(key: int) -> list[dict]:
            async with sem:
                payload = await fetch(sample_params(cfg, key))
            return parse_sample_page(payload, key)

        # Escalating waves ride out throttle storms: a failure retries after
        # a pause that grows x4 each wave (60 s / 4 min / 15 min by default),
        # so a 5-minute 429 storm never sinks a whole part. The pause is cut
        # short by the wall-clock budget (clean stop, part for the next run).
        by_key: dict[int, list[dict]] = {}
        pending = list(chunk)
        for wave in range(cfg.sample_waves):
            if wave:
                pause = min(cfg.sample_wave_pause * 4 ** (wave - 1), 900.0)
                if deadline is not None and now() + pause >= deadline:
                    log.warning(
                        "sample budget reached during the retry pause; part %s "
                        "left unwritten for the next run", part.name,
                    )
                    return out
                log.info("part %s: retrying %d species after %.0f s (wave %d)",
                         part.name, len(pending), pause, wave)
                await asyncio.sleep(pause)
            got = await asyncio.gather(
                *(one(k) for k in pending), return_exceptions=True
            )
            for k, r in zip(pending, got):
                if isinstance(r, BaseException):
                    log.warning("sample species %s failed (wave %d): %r", k, wave, r)
                else:
                    by_key[k] = r
            pending = [k for k in pending if k not in by_key]
            if not pending:
                break
        if pending:
            raise RuntimeError(
                f"part {part.name}: {len(pending)} species still failing after "
                f"{cfg.sample_waves} waves (first: {pending[0]}); part left "
                f"unwritten for the next run"
            )
        rows = [r for k in chunk for r in by_key[k]]
        write_parquet_atomic(pl.DataFrame(rows, schema=SAMPLE_SCHEMA), part)
        log.info("sampled part %s: %d species, %d candidate rows", part.name, len(chunk), len(rows))
    return out


def sample_sync(
    cfg: CampaignConfig,
    census_path: str | Path,
    out_dir: str | Path,
    budget_min: float = 0.0,
) -> Path:
    async def go():
        import aiohttp

        async with aiohttp.ClientSession() as session:
            fetch = gbif_fetcher(session, cfg.gbif, cfg.request_interval)
            return await run_sample(
                cfg, census_path, out_dir, fetch, budget_min=budget_min
            )

    return run_async(go())


class SamplingIndex:
    """Lazy access to sampled candidate rows, with a small part LRU.

    Workers process contiguous species but can straddle a part boundary; a
    single-entry cache would then reload a 500-species parquet on every call.
    """

    def __init__(
        self,
        census_path: str | Path,
        parts_dir: str | Path,
        part_size: int = 500,
        max_cached_parts: int = 3,
    ):
        self.keys = pl.read_parquet(census_path)["species_key"].to_list()
        self.pos = {k: i for i, k in enumerate(self.keys)}
        self.parts_dir = Path(parts_dir)
        self.part_size = part_size
        self.max_cached_parts = max(1, max_cached_parts)
        self._cache: OrderedDict[int, dict[int, list[dict]]] = OrderedDict()

    def rows_for(self, species_key: int) -> list[dict]:
        if species_key not in self.pos:
            raise KeyError(f"species {species_key} not in census")
        start = (self.pos[species_key] // self.part_size) * self.part_size
        if start not in self._cache:
            path = self.parts_dir / f"part-{start:06d}.parquet"
            if not path.exists():
                raise FileNotFoundError(
                    f"sampling part {path} missing: run the 'sample' phase first"
                )
            grouped: dict[int, list[dict]] = defaultdict(list)
            for row in pl.read_parquet(path).to_dicts():
                grouped[row["species_key"]].append(row)
            self._cache[start] = grouped
            while len(self._cache) > self.max_cached_parts:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(start)
        return self._cache[start].get(species_key, [])


# ------------------------------------------------------------------- download


def prepare_image(data: bytes, cfg: CampaignConfig) -> bytes | None:
    """Curate + resize + re-encode one image; None = reject.

    The long side is downscaled to ``image_size`` unless that would push the
    short side under the curation floor: the training transform upscales the
    short side to 224 px, so the floor protects real detail (wide images then
    keep min side = floor, max side <= floor x max_aspect_ratio).
    """
    from io import BytesIO

    from PIL import Image, ImageOps, UnidentifiedImageError

    cur = cfg.curation
    try:
        img = Image.open(BytesIO(data))
        # Draft before loading: JPEG decoders can emit a 1/2, 1/4 or 1/8
        # decode. Keep >= 2x the curation floor so the decoded short side
        # never forces an upscale back to 224 px.
        if cfg.image_size and img.format == "JPEG":
            try:
                img.draft(
                    "RGB", (max(cfg.image_size, 2 * cur.min_resolution),) * 2
                )
                if min(img.size) < cur.min_resolution:
                    img = Image.open(BytesIO(data))
            except (OSError, ValueError):
                img = Image.open(BytesIO(data))
        # EXIF orientation must be applied after the draft decode so the
        # stored image is upright without losing the draft speed-up.
        img = ImageOps.exif_transpose(img)
        w, h = img.size
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return None
    if min(w, h) < cur.min_resolution:
        return None
    ratio = max(w, h) / max(min(w, h), 1)
    if ratio > cur.max_aspect_ratio:
        return None
    if cfg.image_size and max(w, h) > cfg.image_size:
        try:
            img.load()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
            return None
        w, h = img.size
        s = cfg.image_size / max(w, h)
        if min(w, h) * s < cur.min_resolution:
            s = cur.min_resolution / min(w, h)  # curation guarantees <= 1
        resample = Image.Resampling.BOX if s < 0.5 else Image.Resampling.LANCZOS
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), resample)
    else:
        try:
            img.load()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
            return None
    if img.mode != "RGB":
        try:
            img = img.convert("RGB")
        except ValueError:
            return None
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=cfg.jpeg_quality)
    out = buf.getvalue()
    return out if len(out) >= cur.min_bytes else None


class _Guard:
    """Wall-clock + byte budget shared by every in-flight download task."""

    def __init__(self, now, deadline: float | None, byte_limit: int):
        self._now = now
        self._deadline = deadline
        self._byte_limit = byte_limit
        self.bytes = 0
        self.reason = "bytes" if byte_limit <= 0 else ""

    def expired(self) -> bool:
        if self.reason:
            return True
        if self._deadline is not None and self._now() >= self._deadline:
            self.reason = "budget"
            return True
        return False

    def add_bytes(self, n: int) -> bool:
        """Account written bytes; False once the working-dir guard trips."""
        self.bytes += n
        if self.bytes >= self._byte_limit:
            self.reason = "bytes"
            return False
        return True


_LINEAGE_KEYS = ("order", "family", "genus", "species")


async def _download_species(
    cfg: CampaignConfig,
    root: Path,
    species_key: int,
    index: SamplingIndex,
    fetch,
    sem: asyncio.Semaphore,
    stop: asyncio.Event,
    guard: _Guard,
    stats: dict,
    now,
    fetch_original=None,
) -> bool:
    """Download one species up to the cap. True = species is complete."""
    rows = index.rows_for(species_key)
    if not rows:
        return True
    # Canonical taxonomic dir from the first complete lineage; drop rows whose
    # lineage disagrees (synonym records would land in the wrong folder).
    base = None
    for r in rows:
        if all(r.get(k) for k in _LINEAGE_KEYS):
            base = tuple(ImageDownloader.safe_segment(r[k]) for k in _LINEAGE_KEYS)
            break
    if base is None:
        return True
    rows = [
        r
        for r in rows
        if tuple(ImageDownloader.safe_segment(r[k]) for k in _LINEAGE_KEYS) == base
    ]
    species_dir = root.joinpath(*base)
    species_dir.mkdir(parents=True, exist_ok=True)
    # Sidecar keeps the stable GBIF speciesKey next to the images; the shard
    # manifest walks the tree later and cannot recover it from names alone.
    key_file = species_dir / ".species_key"
    if not key_file.exists():
        key_file.write_text(str(species_key))
    # GBIF occurrence id per source URL: near-duplicate images from one
    # occurrence must stay on the same side of the train/val split.
    occurrence_by_url = {}
    for r in rows:
        occ = r.get("gbif_id") or r.get("occurrence_id")
        if occ:
            occurrence_by_url.setdefault(r["url"], str(occ))
    existing = len(list(species_dir.glob("*.jpg"))) if species_dir.exists() else 0
    need = cfg.max_images_per_species - existing
    if need <= 0:
        stats["skipped_full"] += 1
        return True
    saved = 0

    async def one(url: str) -> None:
        nonlocal saved
        if stop.is_set() or guard.expired() or saved >= need:
            return
        try:
            async with sem:
                if stop.is_set() or saved >= need:
                    return  # cap reached while queued: no network spent
                data = await fetch(url)
            if data is None:
                stats["failed"] += 1
                return
            out = await asyncio.to_thread(prepare_image, data, cfg)
            if (
                out is None
                and fetch_original is not None
                and optimized_image_url(url, cfg.prefer_medium_images) != url
            ):
                # The 500-px rendition can be too narrow for the 224-px floor
                # (wide images); fall back to the original before giving up.
                async with sem:
                    data = await fetch_original(url)
                if data is not None:
                    out = await asyncio.to_thread(prepare_image, data, cfg)
                    if out is not None:
                        stats["original_fallbacks"] += 1
            if out is None:
                stats["rejected"] += 1
                return
            digest = hashlib.sha256(out).hexdigest()
            dest = species_dir / f"{digest}.jpg"
            occ_id = occurrence_by_url.get(url)
            occ_file = dest.with_suffix(".occ")
            if dest.exists():
                if occ_id and not occ_file.exists():
                    occ_file.write_text(occ_id)
                stats["duplicate"] += 1
                return
            if saved >= need:
                return  # the cap filled meanwhile (no await below this line)
            species_dir.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_bytes(out)
            tmp.replace(dest)
            if occ_id:
                occ_file.write_text(occ_id)
            saved += 1
            stats["ok"] += 1
            if not guard.add_bytes(len(out)):
                stop.set()
        except Exception as e:  # noqa: BLE001 - one bad URL must not kill the shard
            stats["errors"] += 1
            log.debug("image failed for species %s: %r", species_key, e)

    # Bulk hosts first: on most species iNaturalist S3 alone fills the cap,
    # so the slow e-butterfly/museum hosts are never touched.
    urls = sorted({r["url"] for r in rows}, key=lambda u: (host_priority(u), u))
    for priority in sorted({host_priority(u) for u in urls}):
        if stop.is_set() or guard.expired() or saved >= need:
            break
        group = [u for u in urls if host_priority(u) == priority]
        while group and saved < need and not stop.is_set() and not guard.expired():
            batch = group[: max(1, need - saved)]
            group = group[len(batch):]
            await asyncio.gather(*(one(u) for u in batch))
    return not guard.expired()


async def run_download(
    cfg: CampaignConfig,
    shard_dir: str | Path,
    species_keys: list[int],
    index: SamplingIndex,
    fetch,
    *,
    budget_min: float = 0.0,
    flush_every_min: float = 0.0,
    on_flush=None,
    now=None,
    fetch_original=None,
) -> dict:
    """Fill one shard: every species up to its cap, resumably.

    ``fetch(url) -> bytes | None`` is already rate-limited/retried. Stops
    cleanly on the wall-clock budget or the working-dir byte guard; unvisited
    species stay queued for the next run. ``fetch_original`` is used only when
    an optimized iNaturalist rendition fails curation.

    If *flush_every_min* > 0, *on_flush* is called between species at most
    that often (via ``asyncio.to_thread`` so downloads keep progressing).
    The callback should publish shard + manifest progress and be idempotent:
    nothing is re-uploaded when no new image exists since the last call.
    """
    now = now or time.monotonic
    root = Path(shard_dir)
    root.mkdir(parents=True, exist_ok=True)
    existing_bytes = sum(p.stat().st_size for p in root.rglob("*.jpg"))
    deadline = now() + budget_min * 60 if budget_min > 0 else None
    guard = _Guard(now, deadline, max(cfg.max_shard_bytes - existing_bytes, 0))
    sem = asyncio.Semaphore(cfg.download_concurrency)
    stop = asyncio.Event()
    stats = {
        "ok": 0, "failed": 0, "rejected": 0, "duplicate": 0,
        "skipped_full": 0, "species_done": 0, "bytes": 0, "stop": "",
        "flushes": 0, "errors": 0, "original_fallbacks": 0,
    }
    queue: asyncio.Queue[int] = asyncio.Queue()
    for k in species_keys:
        queue.put_nowait(k)
    incomplete = 0  # popped but unfinished: work for the next run too
    last_flush = now()
    flush_lock = asyncio.Lock()

    async def worker() -> None:
        nonlocal incomplete, last_flush
        while not stop.is_set():
            try:
                key = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            done = await _download_species(
                cfg, root, key, index, fetch, sem, stop, guard, stats, now,
                fetch_original=fetch_original,
            )
            if done:
                stats["species_done"] += 1
            else:
                incomplete += 1
                if guard.reason:
                    stop.set()
            # Periodic flush between species: publish progress so a killed
            # session loses at most one flush window instead of the whole
            # run. Runs in a thread so downloads keep going during the
            # (potentially multi-GB) upload; image writes are atomic
            # (tmp + rename), so the snapshot never holds a half-written file.
            if on_flush and flush_every_min > 0.0:
                async with flush_lock:
                    # Re-check under the lock: another worker may have just
                    # flushed while this one was waiting.
                    if now() - last_flush >= flush_every_min * 60:
                        last_flush = now()
                        stats["flushes"] += 1
                        await asyncio.to_thread(on_flush)

    await asyncio.gather(*(worker() for _ in range(cfg.species_concurrency)))
    stats["bytes"] = guard.bytes
    stats["stop"] = guard.reason
    stats["remaining"] = queue.qsize() + incomplete
    log.info("download shard %s: %s", root, stats)
    return stats


def download_sync(
    cfg: CampaignConfig,
    shard_dir: str | Path,
    species_keys: list[int],
    index: SamplingIndex,
    budget_min: float = 0.0,
    flush_every_min: float = 0.0,
    on_flush=None,
) -> dict:
    async def go():
        import aiohttp

        async with aiohttp.ClientSession() as session:
            dl = ImageDownloader(
                DownloadConfig(
                    concurrency=cfg.download_concurrency,
                    per_domain_rps=cfg.per_domain_rps,
                    host_rps=dict(cfg.host_rps),
                    timeout=cfg.download_timeout,
                    max_retries=cfg.download_max_retries,
                    min_bytes=cfg.curation.min_bytes,
                    raw_root=str(shard_dir),
                    prefer_medium=cfg.prefer_medium_images,
                )
            )

            async def fetch(url: str) -> bytes | None:
                return await dl.fetch(session, url)

            async def fetch_original(url: str) -> bytes | None:
                return await dl.fetch(session, url, original=True)

            return await run_download(
                cfg, shard_dir, species_keys, index, fetch,
                budget_min=budget_min,
                flush_every_min=flush_every_min,
                on_flush=on_flush,
                fetch_original=fetch_original,
            )

    return run_async(go())


def write_shard_manifest(shard_dir: str | Path) -> Path:
    """Walk the shard's image tree into ``manifest.parquet`` (atomic)."""
    root = Path(shard_dir)
    rows = []
    for p in sorted(root.rglob("*.jpg")):
        rel = p.relative_to(root)
        if len(rel.parts) != 5:
            continue  # order/family/genus/species/hash.jpg only
        o, f, g, s, _name = rel.parts
        row = {
            "image_path": rel.as_posix(),
            "order": o,
            "family": f,
            "genus": g,
            "species": s,
        }
        key_file = p.parent / ".species_key"
        if key_file.exists():
            try:
                row["species_key"] = int(key_file.read_text().strip())
            except (OSError, ValueError):
                pass
        occ_file = p.with_suffix(".occ")
        if occ_file.exists():
            try:
                row["occurrence_id"] = occ_file.read_text().strip() or None
            except OSError:
                pass
        rows.append(row)
    schema = dict(MANIFEST_SCHEMA)
    if any("species_key" in r for r in rows):
        schema["species_key"] = pl.Int64
    if any("occurrence_id" in r for r in rows):
        schema["occurrence_id"] = pl.Utf8
    df = pl.DataFrame(rows, schema=schema)
    return write_parquet_atomic(df, root / "manifest.parquet")


# -------------------------------------------------------------------- manifest


def merge_manifests(
    shard_manifests: list[tuple[str, Path]], out_path: str | Path
) -> pl.DataFrame:
    """Concat per-shard manifests into the training manifest (+ ``shard``).

    ``shard_manifests`` is [(slug, manifest.parquet path)] in a deterministic
    order (sort by slug first): the merged row order must be stable across
    runs so train/val splits stay reproducible.
    """
    frames = []
    for slug, path in sorted(shard_manifests, key=lambda t: t[0]):
        df = pl.read_parquet(path)
        frames.append(df.with_columns(pl.lit(slug, dtype=pl.Utf8).alias("shard")))
    if frames:
        # Shards may differ by optional columns (species_key/occurrence_id
        # sidecars are written per species/occurrence), so union the schema.
        out = pl.concat(frames, how="diagonal_relaxed")
    else:
        out = pl.DataFrame(schema={**MANIFEST_SCHEMA, "shard": pl.Utf8})
    write_parquet_atomic(out, out_path)
    return out
