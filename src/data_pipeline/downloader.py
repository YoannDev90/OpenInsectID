"""Async, fault-tolerant image downloader (sections 1.2-1.3 of the plan).

Downloads occurrence images concurrently with ``asyncio`` + ``aiohttp``:
per-domain rate limiting, retry/backoff, URL + content de-duplication, and a
content-hash naming scheme under ``data/raw/{order}/{family}/{genus}/{species}/``.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse, urlunparse

log = logging.getLogger(__name__)

INAT_S3_HOST = "inaturalist-open-data.s3.amazonaws.com"
INAT_STATIC_HOSTS = frozenset({"static.inaturalist.org", "www.inaturalist.org"})

# Object storage and large CDNs are built for bulk reads; applying a website
# politeness cap to them is the main throughput bottleneck of the campaign.
DEFAULT_HOST_RPS: dict[str, float] = {
    INAT_S3_HOST: 64.0,
    "live.staticflickr.com": 16.0,
    "static.inaturalist.org": 8.0,
    "www.e-butterfly.org": 4.0,
}

# Permanent HTTP errors: retrying cannot help and burns the host's request
# budget (GBIF has many dead media URLs).
PERMANENT_4XX = frozenset({400, 401, 403, 404, 410, 451})


def _retry_after(resp) -> float:
    """Honour a sane ``Retry-After`` header, else use a short default."""
    try:
        value = float(resp.headers.get("Retry-After"))
    except (TypeError, ValueError):
        return 5.0
    return value if 0 < value <= 300 else 5.0


def _image_extension(path: str) -> str:
    suffix = Path(path).suffix.lower()
    return suffix if suffix in {".jpg", ".jpeg", ".png", ".webp"} else ".jpg"


def optimized_image_url(url: str, prefer_medium: bool = True) -> str:
    """Point iNaturalist originals at the open-data S3 ``medium`` rendition.

    ``medium`` is 500 px, which is plenty for a 320 px stored image and avoids
    downloading 2048 px originals. Non-iNaturalist URLs are returned untouched.
    """
    if not prefer_medium:
        return url
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    parts = parsed.path.split("/")
    if host == INAT_S3_HOST:
        if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].startswith(
            ("original.", "large.")
        ):
            parts[-1] = f"medium{_image_extension(parts[-1])}"
            return urlunparse(parsed._replace(path="/".join(parts)))
        return url
    if host in INAT_STATIC_HOSTS:
        # static.inaturalist.org/photos/{id}/original.jpg -> open-data S3
        if len(parts) >= 3 and parts[-2].isdigit():
            return (
                f"https://{INAT_S3_HOST}/photos/{parts[-2]}/"
                f"medium{_image_extension(parts[-1])}"
            )
    return url


def host_priority(url: str) -> int:
    """Lower is better: fill species from bulk hosts before slow publishers."""
    host = urlparse(url).netloc.lower()
    if host == INAT_S3_HOST:
        return 0
    if host == "live.staticflickr.com":
        return 1
    return 5


@dataclass
class DownloadConfig:
    concurrency: int = 8
    per_domain_rps: float = 4.0
    host_rps: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_HOST_RPS))
    timeout: float = 15.0
    max_retries: int = 3
    backoff: float = 1.5
    min_bytes: int = 1024  # discard tiny / placeholder images
    raw_root: str = "data/raw"
    prefer_medium: bool = True


class _DomainLimiter:
    """Token-bucket rate limiter, one per host.

    ``rps <= 0`` means unlimited (useful for object storage). 429 responses
    double the interval (AIMD), successes relax it back toward the base.
    """

    def __init__(self, rps: float, ceiling: float = 30.0):
        self.base_interval = 0.0 if rps <= 0 else 1.0 / rps
        self.interval = self.base_interval
        self.ceiling = ceiling
        self._last = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        if self.interval <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            wait = self._last + self.interval - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = time.monotonic()

    def penalize(self) -> None:
        self.interval = min(max(self.interval * 2, 0.25), self.ceiling)

    def relax(self) -> None:
        if self.interval > self.base_interval:
            self.interval = max(self.interval / 2, self.base_interval)


@dataclass
class DownloadResult:
    ok: int = 0
    failed: int = 0
    skipped: int = 0
    requests: int = 0
    http_4xx: int = 0
    http_5xx: int = 0
    timeouts: int = 0
    bytes: int = 0
    seen_hashes: set[str] = field(default_factory=set)


class ImageDownloader:
    def __init__(self, config: DownloadConfig | None = None):
        self.config = config or DownloadConfig()
        self._limiters: dict[str, _DomainLimiter] = {}
        self._results = DownloadResult()

    # ------------------------------------------------------------- naming

    @staticmethod
    def content_hash(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def safe_segment(name: str | None, fallback: str = "unknown") -> str:
        if not name:
            return fallback
        return "".join(c if c.isalnum() or c in "-_ " else "_" for c in name).strip() or fallback

    def relative_path(self, record) -> Path:
        """``{order}/{family}/{genus}/{species}/`` under raw_root.

        The downloader appends the content-hash filename (``{sha256}.jpg``).
        """
        lin = record.lineage
        seg = [self.safe_segment(getattr(lin, k)) for k in ("order", "family", "genus", "species")]
        return Path(*seg)

    # ------------------------------------------------------------- download

    def _limiter(self, url: str) -> _DomainLimiter:
        host = urlparse(url).netloc.lower()
        if host not in self._limiters:
            rps = self.config.host_rps.get(host, self.config.per_domain_rps)
            self._limiters[host] = _DomainLimiter(rps)
        return self._limiters[host]

    def candidate_urls(self, url: str) -> list[str]:
        """Preferred URL first, then the original as a 404/format fallback."""
        preferred = optimized_image_url(url, self.config.prefer_medium)
        return [preferred] if preferred == url else [preferred, url]

    async def _fetch_url(self, session, url: str) -> bytes | None:
        import aiohttp

        limiter = self._limiter(url)
        for attempt in range(self.config.max_retries):
            await limiter.acquire()
            self._results.requests += 1
            try:
                async with session.get(
                    url, timeout=aiohttp.ClientTimeout(total=self.config.timeout)
                ) as resp:
                    if resp.status == 200:
                        data = await resp.read()
                        limiter.relax()
                        if len(data) < self.config.min_bytes:
                            return None
                        self._results.bytes += len(data)
                        return data
                    if resp.status in PERMANENT_4XX:
                        self._results.http_4xx += 1
                        log.debug("HTTP %s (permanent) for %s", resp.status, url)
                        return None
                    if resp.status == 429:
                        self._results.http_4xx += 1
                        limiter.penalize()
                        delay = _retry_after(resp)
                    else:
                        self._results.http_5xx += 1
                        delay = self.config.backoff ** attempt
                    log.debug("HTTP %s for %s; retrying in %.1fs",
                              resp.status, url, delay)
            except asyncio.TimeoutError:
                self._results.timeouts += 1
                delay = self.config.backoff ** attempt
                log.debug("timeout %s (attempt %d)", url, attempt)
            except Exception as e:  # noqa: BLE001 - transient network errors
                delay = self.config.backoff ** attempt
                log.debug("retry %s (%s) after error: %s", url, attempt, e)
            if attempt + 1 < self.config.max_retries:
                await asyncio.sleep(delay)
        return None

    async def fetch(self, session, url: str, *, original: bool = False) -> bytes | None:
        """Download one image, trying the optimized iNaturalist URL first.

        ``original=True`` skips the rewrite: callers use it when the 500-px
        rendition failed curation (e.g. a 3:1 image whose short side is below
        the 224-px floor).
        """
        candidates = [url] if original else self.candidate_urls(url)
        for candidate in candidates:
            data = await self._fetch_url(session, candidate)
            if data is not None:
                return data
        return None

    async def download_records(self, records, session=None) -> DownloadResult:
        """Download every image URL of each record into its taxonomic folder.

        Reuses ``session`` when supplied; otherwise opens and closes its own
        ``aiohttp.ClientSession``.
        """
        import aiohttp

        if session is not None:
            return await self._download_records(records, session)
        async with aiohttp.ClientSession() as own_session:
            return await self._download_records(records, own_session)

    async def _download_records(self, records, session) -> DownloadResult:
        sem = asyncio.Semaphore(self.config.concurrency)
        root = Path(self.config.raw_root)
        self._results = DownloadResult()

        async def one(record) -> None:
            base = root / self.relative_path(record)
            async with sem:
                for url in record.image_urls:
                    data = await self.fetch(session, url)
                    if data is None:
                        self._results.failed += 1
                        continue
                    h = self.content_hash(data)
                    if h in self._results.seen_hashes:
                        self._results.skipped += 1
                        continue
                    self._results.seen_hashes.add(h)
                    dest = base / f"{h}.jpg"
                    if dest.exists():
                        self._results.skipped += 1
                        continue
                    base.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
                    self._results.ok += 1

        tasks = [asyncio.create_task(one(r)) for r in records]
        await asyncio.gather(*tasks)
        return self._results

    def download_sync(self, records) -> DownloadResult:
        from ._compat import run_async

        return run_async(self.download_records(records))
