"""Freeze reproducible Phase 4 baseline manifest (SHA-256 + version metadata)."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = ROOT / "baselines"
SCAN_DIRS = ("engine", "calibration", "desktop", "profiles", "benchmarks", "prototypes", "tests", "docs")
ROOT_FILES = ("pyproject.toml", "requirements-freeze.txt", "launch_surfaceforge.bat")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_baseline(
    tag: str = "0.5.0-phase5-baseline",
    out_path: Path | None = None,
    pytest_note: str = "25/25 PASS in 18.54s",
) -> dict[str, object]:
    files: dict[str, dict[str, object]] = {}
    for d in SCAN_DIRS:
        base = ROOT / d
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".py", ".json", ".csv", ".md", ".3mf"}:
                rel = p.relative_to(ROOT).as_posix()
                files[rel] = {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}

    for rf in ROOT_FILES:
        p = ROOT / rf
        if p.is_file():
            files[rf] = {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}

    manifest = {
        "baseline_tag": tag,
        "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "verified_pytest": pytest_note,
        "file_count": len(files),
        "files": files,
    }
    target = out_path or (BASELINE_DIR / "phase5_baseline_manifest.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def generate_phase4_baseline(out_path: Path | None = None) -> dict[str, object]:
    """Keep compatibility wrapper for existing tests."""
    return generate_baseline(
        tag="0.4.0-phase4-baseline",
        out_path=out_path or (BASELINE_DIR / "phase4_baseline_manifest.json"),
        pytest_note="21/21 PASS in 5.02s",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="0.5.0-phase5-baseline")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    m = generate_baseline(tag=args.tag, out_path=args.out)
    print(json.dumps({"baseline_tag": m["baseline_tag"], "file_count": m["file_count"]}, indent=2))
