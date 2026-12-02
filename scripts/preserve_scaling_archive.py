"""Preserve the four scaling checkpoints' metadata, reports, and SHA-256 weight/optimizer digests."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.evidence.ledger import sha256_file

SCALES: list[tuple[str, str]] = [
    ("slm-35m", "checkpoints/comparison-35m-real"),
    ("slm-100m", "checkpoints/comparison-100m-real"),
    ("slm-250m", "checkpoints/comparison-250m-real"),
    ("slm-500m", "checkpoints/comparison-500m-real"),
]

METADATA_FILES = (
    "comparison_report.json",
    "COMPARISON_REPORT.md",
    "manifest.json",
    "eval_results.json",
    "graph_audit.json",
    "policy.json",
    "config.json",
    "weight_manifest.json",
)


def main() -> None:
    archive_root = ROOT / "archives" / "scaling-study-v1"
    archive_root.mkdir(parents=True, exist_ok=True)

    for top_rel in ("SCALING_REPORT.md", "artifacts/scaling_study.json"):
        src = ROOT / top_rel
        if src.exists():
            shutil.copy2(src, archive_root / src.name)

    archive_manifest: dict[str, Any] = {"scales": {}}

    for preset, rel_dir in SCALES:
        ckpt_dir = ROOT / rel_dir
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Expected checkpoint directory missing: {ckpt_dir}")

        dst_dir = archive_root / ckpt_dir.name
        dst_dir.mkdir(parents=True, exist_ok=True)

        copied_meta: list[str] = []
        for fname in METADATA_FILES:
            fpath = ckpt_dir / fname
            if fpath.exists():
                shutil.copy2(fpath, dst_dir / fname)
                copied_meta.append(fname)

        binary_hashes: dict[str, dict[str, Any]] = {}
        for bin_path in sorted(list(ckpt_dir.glob("weights_*.safetensors")) + list(ckpt_dir.glob("opt_*.pt"))):
            binary_hashes[bin_path.name] = {
                "size_bytes": bin_path.stat().st_size,
                "sha256": sha256_file(bin_path),
            }

        archive_manifest["scales"][preset] = {
            "source_checkpoint_dir": rel_dir,
            "archived_metadata_files": copied_meta,
            "binary_artifacts": binary_hashes,
        }
        print(
            f"[PRESERVED] {preset}: {len(copied_meta)} metadata files archived, "
            f"{len(binary_hashes)} binary files hashed."
        )

    out_manifest = archive_root / "ARCHIVE_MANIFEST.json"
    out_manifest.write_text(json.dumps(archive_manifest, indent=2), encoding="utf-8")
    print(f"Saved archive manifest -> {out_manifest}")


if __name__ == "__main__":
    main()
