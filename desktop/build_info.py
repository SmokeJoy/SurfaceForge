"""Build version & Git SHA discovery for dev and PyInstaller-frozen SurfaceForge Studio."""

from __future__ import annotations

import json
import subprocess
from functools import lru_cache
from pathlib import Path

from desktop import STUDIO_VERSION, __version__
from desktop.runtime_paths import get_bundle_root, resolve_resource_path


@lru_cache(maxsize=1)
def get_build_metadata() -> dict[str, str]:
    """Return core_version, studio_version, build_sha, build_sha_full, build_timestamp_utc, source."""
    meta: dict[str, str] = {
        "core_version": str(__version__),
        "studio_version": str(STUDIO_VERSION),
        "build_sha": "unknown",
        "build_sha_full": "unknown",
        "build_timestamp_utc": "",
        "source": "fallback",
    }

    meta_file = resolve_resource_path("desktop/_build_meta.json")
    if meta_file.is_file():
        try:
            raw = json.loads(meta_file.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                short_sha = str(raw.get("build_sha", "") or "").strip()
                full_sha = str(raw.get("build_sha_full", "") or "").strip()
                if short_sha:
                    meta["build_sha"] = short_sha
                    meta["build_sha_full"] = full_sha or short_sha
                    meta["build_timestamp_utc"] = str(raw.get("build_timestamp_utc", "") or "")
                    meta["source"] = "embedded_build_meta"
                    return meta
        except Exception:
            pass

    repo_root = get_bundle_root()
    if (repo_root / ".git").exists():
        try:
            full = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(repo_root),
                text=True,
                timeout=3,
                stderr=subprocess.DEVNULL,
            ).strip()
            short = full[:7] if full else "unknown"
            if short and short != "unknown":
                meta["build_sha"] = short
                meta["build_sha_full"] = full
                meta["source"] = "git_head"
                return meta
        except Exception:
            pass

    return meta
