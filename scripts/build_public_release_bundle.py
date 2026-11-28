"""Build clean public v0.2.0-alpha Evidence & Source Release Bundle + SHA-256 Manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "dist_release"
BUNDLE_PATH = OUT_DIR / "SurfaceForge_v0.2.0-alpha_Evidence_Bundle.zip"
MANIFEST_TXT = OUT_DIR / "MANIFEST_SHA256.txt"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Run public safety audit first to populate ci_artifacts/*.json and ensure zero leaks
    subprocess.run(["uv", "run", "python", "scripts/audit_public_release.py", "--strict"], cwd=ROOT, check=True)

    res = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    tracked = [ROOT / line.strip() for line in res.stdout.splitlines() if line.strip()]
    audit_files = [
        ROOT / "ci_artifacts" / "license_audit.json",
        ROOT / "ci_artifacts" / "security_audit.json",
    ]
    all_files = sorted({p for p in tracked + audit_files if p.is_file()}, key=lambda x: x.relative_to(ROOT).as_posix())

    if BUNDLE_PATH.exists():
        BUNDLE_PATH.unlink()

    manifest_entries = []
    txt_lines = ["# SurfaceForge v0.2.0-alpha Public Release Bundle — SHA-256 Manifest", ""]
    with zipfile.ZipFile(BUNDLE_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in all_files:
            rel = p.relative_to(ROOT).as_posix()
            digest = _sha256(p)
            zf.write(p, rel)
            manifest_entries.append({"path": rel, "size_bytes": p.stat().st_size, "sha256": digest})
            txt_lines.append(f"{digest}  {rel}")
        zf.writestr(
            "MANIFEST_SHA256.json",
            json.dumps({"release_tag": "v0.2.0-alpha", "file_count": len(manifest_entries), "files": manifest_entries}, indent=2),
        )

    txt_lines.append("")
    txt_lines.append(f"{_sha256(BUNDLE_PATH)}  {BUNDLE_PATH.name}")
    MANIFEST_TXT.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    print(f"Built {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size / 1_048_576:.2f} MB, {len(all_files)} files)")
    print(f"Built {MANIFEST_TXT}")


if __name__ == "__main__":
    main()
