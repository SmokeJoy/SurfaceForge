"""Build SurfaceForge_Phase6_Review_Bundle.zip with SHA-256 manifest, excluding venv/caches/large G-codes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
OUT_ZIP = ROOT / "SurfaceForge_Phase6_Review_Bundle.zip"

EXCLUDE_DIR_NAMES = {".venv", "research", "__pycache__", ".pytest_cache", ".git", ".mypy_cache"}
EXCLUDE_PREFIXES = ("_slice_", "_e2e_exports")
EXCLUDE_SUFFIXES = (".gcode", ".bgcode", ".zip", ".log")


def _should_include(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    for part in rel.parts:
        if part in EXCLUDE_DIR_NAMES or any(part.startswith(px) for px in EXCLUDE_PREFIXES):
            return False
    if p.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    # Exclude oversized exported STL/3MF full plates over 15 MB to keep bundle lean while preserving samples/evidence
    if p.suffix.lower() in {".3mf", ".stl"} and p.stat().st_size > 15_000_000:
        return False
    return True


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and _should_include(p))
    manifest_entries: list[dict[str, object]] = []

    if OUT_ZIP.exists():
        OUT_ZIP.unlink()

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            rel_str = p.relative_to(ROOT).as_posix()
            zf.write(p, rel_str)
            manifest_entries.append({
                "path": rel_str,
                "size_bytes": p.stat().st_size,
                "sha256": _sha256(p),
            })
        manifest = {
            "bundle_name": OUT_ZIP.name,
            "version": "0.6.0-alpha",
            "file_count": len(manifest_entries),
            "files": manifest_entries,
        }
        zf.writestr("MANIFEST_SHA256.json", json.dumps(manifest, indent=2))

    print(f"Created {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1_048_576:.2f} MB, {len(manifest_entries)} files)")


if __name__ == "__main__":
    main()
