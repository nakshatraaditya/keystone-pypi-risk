"""Stage 2 - Parse.

Flattens the cached PyPI JSON documents into five tidy, typed tables written
as Parquet: packages, releases, dependencies, owners, vulnerabilities.
"""
from __future__ import annotations

import gzip
import json
import logging
import re
from collections import Counter

import pandas as pd
from packaging.markers import default_environment
from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version

from .config import PROCESSED
from .ingest import cache_path, fetch_universe

log = logging.getLogger(__name__)

_NORMALIZE = re.compile(r"[-_.]+")
_EXTRA_MARKER = re.compile(r"""extra\s*==\s*['"]([^'"]+)['"]""")
_CP_TAG = re.compile(r"-cp3(\d+)-")
_REPO_HOSTS = ("github.com", "gitlab.com", "bitbucket.org", "codeberg.org")


def normalize(name: str) -> str:
    """PEP 503 project-name normalisation."""
    return _NORMALIZE.sub("-", name).lower()


def parse_version(raw: str) -> dict:
    """Return structured version facts; tolerant of legacy version strings."""
    try:
        v = Version(raw)
    except InvalidVersion:
        return {"valid_version": False, "is_prerelease": False, "major": None,
                "minor": None, "micro": None, "is_calver": False}
    rel = v.release + (0, 0, 0)
    return {
        "valid_version": True,
        "is_prerelease": bool(v.is_prerelease or v.is_devrelease),
        "major": rel[0], "minor": rel[1], "micro": rel[2],
        # Calendar versioning (e.g. 2024.1.3) behaves differently in cadence terms.
        "is_calver": rel[0] >= 2000,
    }


def find_repo_url(info: dict) -> str | None:
    urls = list((info.get("project_urls") or {}).values()) + [info.get("home_page") or ""]
    for u in urls:
        if u and any(h in u for h in _REPO_HOSTS):
            return u.rstrip("/")
    return None


def dev_status(classifiers: list[str]) -> str | None:
    for c in classifiers or []:
        if c.startswith("Development Status ::"):
            return c.split("::")[1].strip()
    return None


# Supported CPython versions (3.10-3.15) x {Linux, Windows, macOS} x {x86-64,
# ARM64}: 36 environments. A dependency edge is "live" if its environment
# marker is true in any of them; e.g. `backports.zoneinfo; python_version <
# "3.9"` is dead weight today. PyPy-only and exotic-platform edges also drop
# out, which is intended: the graph models mainstream CPython installs.
_PLATFORMS = [("linux", "Linux", "posix", ("x86_64", "aarch64")),
              ("win32", "Windows", "nt", ("AMD64", "ARM64")),
              ("darwin", "Darwin", "posix", ("x86_64", "arm64"))]
SUPPORTED_ENVS = []
for _minor in range(10, 16):
    for _sys, _system, _os, _machines in _PLATFORMS:
        for _machine in _machines:
            _env = default_environment()
            _env.update({"python_version": f"3.{_minor}", "python_full_version": f"3.{_minor}.0",
                         "implementation_name": "cpython", "platform_python_implementation": "CPython",
                         "sys_platform": _sys, "platform_system": _system, "os_name": _os,
                         "platform_machine": _machine, "extra": ""})
            SUPPORTED_ENVS.append(_env)


def applies_to_supported_python(req: Requirement) -> bool:
    if req.marker is None:
        return True
    try:
        return any(req.marker.evaluate(env) for env in SUPPORTED_ENVS)
    except Exception:  # unknown marker variables: keep the edge, be conservative
        return True


def parse_requirement(raw: str) -> dict | None:
    try:
        req = Requirement(raw)
    except InvalidRequirement:
        return None
    marker = str(req.marker) if req.marker else ""
    extra = _EXTRA_MARKER.search(marker)
    return {
        "dependency": normalize(req.name),
        "specifier": str(req.specifier) or None,
        "marker": marker or None,
        "is_optional": extra is not None,
        "live_on_supported_python": applies_to_supported_python(req) if extra is None else None,
        "extra_name": extra.group(1) if extra else None,
    }


def _release_rows(pkg: str, releases: dict) -> list[dict]:
    rows = []
    for ver, files in releases.items():
        if not files:  # registered but never uploaded
            continue
        times = [f["upload_time_iso_8601"] for f in files if f.get("upload_time_iso_8601")]
        if not times:
            continue
        wheels = [f for f in files if f.get("packagetype") == "bdist_wheel"]
        platform_wheels = [w for w in wheels if not w["filename"].endswith("-none-any.whl")]
        cp_minors = [int(m.group(1)) for w in platform_wheels
                     if (m := _CP_TAG.search(w["filename"]))]
        rows.append({
            "package": pkg,
            "version": ver,
            "release_time": min(times),
            "n_files": len(files),
            "n_wheels": len(wheels),
            "n_platform_wheels": len(platform_wheels),
            "has_sdist": any(f.get("packagetype") == "sdist" for f in files),
            "total_bytes": sum(f.get("size") or 0 for f in files),
            "yanked": all(f.get("yanked") for f in files),
            # Newest CPython 3.x minor with a version-specific binary wheel.
            "max_cp_minor": max(cp_minors) if cp_minors else None,
            "has_abi3": any("-abi3-" in w["filename"] for w in platform_wheels),
            **parse_version(ver),
        })
    return rows


def run() -> dict[str, pd.DataFrame]:
    universe = fetch_universe()
    packages, releases, deps, owners, vulns = [], [], [], [], []
    missing = 0
    for u in universe:
        path = cache_path(u["project"])
        if not path.exists():
            missing += 1
            continue
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            doc = json.load(fh)
        info = doc["info"]
        pkg = normalize(info["name"])
        classifiers = info.get("classifiers") or []
        ownership = doc.get("ownership") or {}
        roles = ownership.get("roles") or []
        role_counts = Counter(r["role"] for r in roles)
        packages.append({
            "package": pkg,
            "display_name": info["name"],
            "download_rank": u["rank"],
            "downloads_30d": u["download_count"],
            "summary": (info.get("summary") or "")[:300],
            "latest_version": info.get("version"),
            "license": (info.get("license_expression") or info.get("license") or "")[:80] or None,
            "requires_python": info.get("requires_python"),
            "dev_status": dev_status(classifiers),
            "is_typed": "Typing :: Typed" in classifiers,
            "n_classifiers": len(classifiers),
            "repo_url": find_repo_url(info),
            "organization": ownership.get("organization"),
            "n_owners": role_counts.get("Owner", 0),
            "n_maintainers": role_counts.get("Maintainer", 0),
            "n_vulns_latest": len(doc.get("vulnerabilities") or []),
        })
        releases.extend(_release_rows(pkg, doc.get("releases") or {}))
        for raw in info.get("requires_dist") or []:
            parsed = parse_requirement(raw)
            if parsed and parsed["dependency"] != pkg:
                deps.append({"package": pkg, **parsed})
        owners.extend({"package": pkg, "user": r["user"], "role": r["role"]} for r in roles)
        for v in doc.get("vulnerabilities") or []:
            vulns.append({
                "package": pkg, "vuln_id": v.get("id"),
                "aliases": ",".join(v.get("aliases") or []),
                "fixed_in": ",".join(v.get("fixed_in") or []),
                "withdrawn": v.get("withdrawn") is not None,
                "summary": (v.get("summary") or v.get("details") or "")[:200],
            })

    tables = {
        "packages": pd.DataFrame(packages),
        "releases": pd.DataFrame(releases),
        "dependencies": pd.DataFrame(deps).drop_duplicates(["package", "dependency", "extra_name"]),
        "owners": pd.DataFrame(owners),
        "vulnerabilities": pd.DataFrame(vulns),
    }
    tables["releases"]["release_time"] = pd.to_datetime(
        tables["releases"]["release_time"], utc=True, format="ISO8601")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(PROCESSED / f"{name}.parquet", index=False)
        log.info("%-16s %8d rows", name, len(df))
    if missing:
        log.warning("%d universe projects had no cached document", missing)
    return tables


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
