"""Stage 1 - Ingest.

Downloads the download-ranked package universe and the full PyPI JSON
metadata document for every project in it. Responses are cached as gzip'd
JSON so the crawl is resumable and idempotent: re-running only fetches what
is missing.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import logging
import random
import ssl
import urllib.request
from pathlib import Path

import aiohttp

from .config import PYPI_JSON_URL, RAW, SETTINGS, TOP_PACKAGES_URL

log = logging.getLogger(__name__)


def cache_path(name: str) -> Path:
    safe = name.lower().replace("/", "_")
    return RAW / "pypi" / f"{safe}.json.gz"


def fetch_universe(size: int = SETTINGS.universe_size) -> list[dict]:
    """Return [{rank, project, download_count}] for the top-`size` projects."""
    target = RAW / "top-pypi-packages.json"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading package universe from %s", TOP_PACKAGES_URL)
        with urllib.request.urlopen(TOP_PACKAGES_URL, timeout=60) as resp:
            target.write_bytes(resp.read())
    doc = json.loads(target.read_text())
    rows = doc["rows"][:size]
    return [
        {"rank": i + 1, "project": r["project"], "download_count": r["download_count"],
         "snapshot": doc.get("last_update")}
        for i, r in enumerate(rows)
    ]


async def _fetch_one(session: aiohttp.ClientSession, sem: asyncio.Semaphore,
                     name: str, stats: dict) -> None:
    path = cache_path(name)
    if path.exists():
        stats["cached"] += 1
        return
    url = PYPI_JSON_URL.format(name=name)
    for attempt in range(SETTINGS.max_retries):
        try:
            async with sem, session.get(url) as resp:
                if resp.status == 404:
                    stats["missing"] += 1
                    return
                if resp.status in (429, 500, 502, 503, 504):
                    raise aiohttp.ClientResponseError(
                        resp.request_info, resp.history, status=resp.status)
                resp.raise_for_status()
                payload = await resp.read()
            # Strip the (large, unused) long description before caching.
            doc = json.loads(payload)
            doc.get("info", {}).pop("description", None)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as fh:
                json.dump(doc, fh)
            tmp.replace(path)
            stats["fetched"] += 1
            return
        except (TimeoutError, aiohttp.ClientError) as exc:
            backoff = (2 ** attempt) + random.random()
            log.debug("retry %s (%s) in %.1fs", name, exc, backoff)
            await asyncio.sleep(backoff)
    stats["failed"] += 1
    log.warning("giving up on %s", name)


async def _crawl(names: list[str]) -> dict:
    stats = {"cached": 0, "fetched": 0, "missing": 0, "failed": 0}
    sem = asyncio.Semaphore(SETTINGS.max_concurrency)
    ctx = ssl.create_default_context()
    timeout = aiohttp.ClientTimeout(total=120)
    headers = {"User-Agent": "keystone-portfolio-research/1.0 (+aiohttp)"}
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(ssl=ctx, limit=SETTINGS.max_concurrency),
        timeout=timeout, trust_env=True, headers=headers,
    ) as session:
        tasks = [_fetch_one(session, sem, n, stats) for n in names]
        for i, coro in enumerate(asyncio.as_completed(tasks), 1):
            await coro
            if i % 500 == 0:
                log.info("progress %d/%d %s", i, len(names), stats)
    return stats


def run(size: int = SETTINGS.universe_size) -> dict:
    universe = fetch_universe(size)
    stats = asyncio.run(_crawl([u["project"] for u in universe]))
    log.info("ingest complete: %s", stats)
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
