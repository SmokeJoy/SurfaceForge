"""Public Repository Security, PII Path, Asset Hygiene & Dependency License Audit."""
from __future__ import annotations

import argparse
import importlib.metadata as im
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent

SECRET_PATTERNS = {
    "github_token": re.compile(r"\b(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|gho_[A-Za-z0-9]{20,})\b"),
    "openai_or_api_key": re.compile(r"\bsk-[A-Za-z0-9]{24,}\b"),
    "aws_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private_key_block": re.compile(r"-----BEGIN (?:RSA|OPENSSH|EC|DSA) PRIVATE KEY-----"),
}

PII_PATH_PATTERNS = {
    "windows_user_path": re.compile(r"C:[\\/]+Users[\\/]+[A-Za-z0-9._-]+|scamp", re.IGNORECASE),
    "private_cad_drive": re.compile(r"\b[JG]:[\\/]+(?:PlayStation_Fusion360|Antygravity)", re.IGNORECASE),
}

FORBIDDEN_PUBLIC_PREFIXES = (
    ".venv/",
    "research/",
    "local_private_cad/",
    "examples/ps5-gta-vi/",
    "evidence/phase3_multicolor/",
    "evidence/phase3_ps5_jason_lucia/",
    "evidence/phase4_full_cover/",
    "evidence/phase4_disc_study/",
    "evidence/phase5_disc_cover/",
    "evidence/prototype_02_portrait/",
    "evidence/studio_exports/",
    "fixtures/SurfaceForge_Jason_Lucia_test.png",
    "examples/demo_ps5_gtavi.sfproj.json",
    "examples/demo_ps5_dual_cover_gtavi.sfproj.json",
)

FORBIDDEN_SUFFIXES = (".gcode", ".bgcode", ".zip", ".log")

TEXT_EXTS = {".py", ".md", ".json", ".toml", ".txt", ".yml", ".yaml", ".bat", ".ps1", ".csv", ".ini"}

EXPECTED_RUNTIME_DEV_PKGS = [
    "numpy",
    "scipy",
    "pillow",
    "trimesh",
    "networkx",
    "lxml",
    "rtree",
    "manifold3d",
    "PySide6",
    "shiboken6",
    "pytest",
    "anyio",
]


def _iter_target_files(strict_git: bool) -> list[Path]:
    if strict_git:
        res = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True)
        files = [ROOT / line.strip() for line in res.stdout.splitlines() if line.strip()]
        return [p for p in files if p.is_file()]
    # Fallback on CI where git ls-files returns tracked files
    try:
        res = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
        files = [ROOT / line.strip() for line in res.stdout.splitlines() if line.strip()]
        if files:
            return [p for p in files if p.is_file()]
    except Exception:
        pass
    skip = {".venv", ".git", "research", "__pycache__", ".pytest_cache", "dist_release", "ci_artifacts"}
    return [p for p in sorted(ROOT.rglob("*")) if p.is_file() and not any(part in skip for part in p.parts)]


def audit_licenses() -> dict[str, object]:
    entries = []
    copyleft_alerts = []
    for pkg in EXPECTED_RUNTIME_DEV_PKGS:
        try:
            meta = im.metadata(pkg)
            lic_expr = meta.get("License-Expression") or meta.get("License") or ""
            classifiers = [c for c in meta.get_all("Classifier", []) if "License" in c]
            summary_lic = lic_expr.splitlines()[0].strip() if lic_expr else "; ".join(classifiers)
            entry = {"package": pkg, "version": meta["Version"], "license": summary_lic[:160]}
            entries.append(entry)
            low = summary_lic.lower()
            if "agpl" in low:
                copyleft_alerts.append(f"{pkg}: AGPL detected ({summary_lic})")
        except im.PackageNotFoundError:
            entries.append({"package": pkg, "version": "NOT_INSTALLED", "license": "unknown"})
    return {
        "packages": entries,
        "agpl_violations": copyleft_alerts,
        "pyside6_notice": "PySide6/shiboken6 LGPL-3.0-only dynamic linking obligations documented in LICENSING_OPTIONS.md",
        "license_audit_pass": len(copyleft_alerts) == 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true", help="Include staged + untracked non-ignored files via git")
    parser.add_argument("--ci", action="store_true", help="CI mode scanning committed git files")
    args = parser.parse_args()

    out_dir = ROOT / "ci_artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    files = _iter_target_files(strict_git=args.strict)
    secret_hits = []
    pii_hits = []
    asset_hits = []

    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        # Self-allowlist: this audit script defines the detection regexes themselves
        if rel == "scripts/audit_public_release.py":
            continue
        if any(rel.startswith(px) for px in FORBIDDEN_PUBLIC_PREFIXES) or p.suffix.lower() in FORBIDDEN_SUFFIXES:
            asset_hits.append(rel)
            continue
        if rel.endswith(".3mf") and ("phase6_ps5_nondestructive/" in rel or "phase6_disc_optimization/" in rel or "phase3_print_time/" in rel):
            asset_hits.append(rel)
            continue
        if p.suffix.lower() not in TEXT_EXTS:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for sname, rx in SECRET_PATTERNS.items():
            if rx.search(txt):
                secret_hits.append({"file": rel, "pattern": sname})
        for pname, rx in PII_PATH_PATTERNS.items():
            if rx.search(txt):
                pii_hits.append({"file": rel, "pattern": pname})

    lic_report = audit_licenses()
    sec_report = {
        "scanned_file_count": len(files),
        "secret_hits": secret_hits,
        "pii_or_private_path_hits": pii_hits,
        "forbidden_asset_hits": asset_hits,
        "security_audit_pass": len(secret_hits) == 0 and len(pii_hits) == 0 and len(asset_hits) == 0,
    }

    (out_dir / "license_audit.json").write_text(json.dumps(lic_report, indent=2), encoding="utf-8")
    (out_dir / "security_audit.json").write_text(json.dumps(sec_report, indent=2), encoding="utf-8")

    print(f"Scanned {len(files)} publishable files.")
    print(f"Secrets found: {len(secret_hits)} | Personal/Private paths: {len(pii_hits)} | Forbidden assets: {len(asset_hits)}")
    print(f"License audit pass: {lic_report['license_audit_pass']} | Packages checked: {len(lic_report['packages'])}")

    if not sec_report["security_audit_pass"] or not lic_report["license_audit_pass"]:
        print("AUDIT FAILED:", json.dumps({"security": sec_report, "license": lic_report}, indent=2), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
