"""Copy the four existing source checkpoints into the release working directory."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from common import ROOT, sha256, write_json

NAMES = ("best_full.pth", "best_baseline.pth", "best_no_fuzzy.pth", "best_no_graph.pth")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, required=True)
    parser.add_argument("--to-dir", type=Path, default=ROOT / "ablation_results_aligned")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    files = [(args.from_dir / name, args.to_dir / name) for name in NAMES]
    for source, target in files:
        if not source.is_file():
            raise FileNotFoundError(source)
        if target.exists() and sha256(source) != sha256(target):
            raise ValueError(f"Refusing to overwrite a different checkpoint: {target}")
    if args.dry_run:
        print("Dry run: four checkpoint paths found; no copies made.")
        return
    args.to_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for source, target in files:
        if not target.exists():
            shutil.copy2(source, target)
        records.append({"filename": target.name, "bytes": target.stat().st_size, "sha256": sha256(target)})
    write_json(args.to_dir / "checkpoint_import.json", records)
    print("Copied/verified four checkpoints. This helper does not load or execute them.")


if __name__ == "__main__":
    main()
