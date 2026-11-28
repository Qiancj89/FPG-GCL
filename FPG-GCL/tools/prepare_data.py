"""Restore the retained image inventory without changing splits or dedup rules.

This is a new release helper, not the historical selection/preparation script.
Input images are read only. Existing destination images must match the manifest.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import shutil
import tempfile

from common import DATASETS, MANIFEST, ROOT, inside, load_manifest, read_pairs, relative_path, sha256, write_json


def copy_checked(source: Path, target: Path, row) -> str:
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.stat().st_size != int(row["file_size"]) or sha256(source) != row["sha256"]:
        raise ValueError(f"Source bytes do not match the paper inventory: {source}")
    if target.exists():
        if not target.is_file() or target.stat().st_size != int(row["file_size"]) or sha256(target) != row["sha256"]:
            raise ValueError(f"Refusing to overwrite a different destination: {target}")
        return "verified_existing"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".copy-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copy2(source, temporary)
        if sha256(temporary) != row["sha256"]:
            raise ValueError(f"Copied bytes do not match: {target}")
        # Exclusive creation also protects a destination created by another process.
        with temporary.open("rb") as inp, target.open("xb") as out:
            shutil.copyfileobj(inp, out)
        shutil.copystat(source, target)
    finally:
        temporary.unlink(missing_ok=True)
    return "copied"


def restore_pairs(rows, pairs_dir, out_root):
    expected = {r["copied_path"]: r for r in rows if r["dataset"] == "Kaggle"}
    output_dir = Path(out_root) / "Kaggle_multimodal_pairs_en"
    pending = []
    for split in ("train", "valid", "test"):
        items = read_pairs(Path(pairs_dir) / f"{split}_pairs.jsonl")
        seen = set()
        for item in items:
            rel = str(relative_path(item["image_rel_path"]))
            key = "Kaggle/" + rel
            if key not in expected or expected[key]["split"] != split or item["category"] != expected[key]["category"] or key in seen:
                raise ValueError(f"Description membership/category mismatch: {key}")
            if not str(item["description"]).strip():
                raise ValueError(f"Empty description: {key}")
            seen.add(key)
            item["image_abs_path"] = inside(out_root, key).as_posix()
        if seen != {k for k, row in expected.items() if row["split"] == split}:
            raise ValueError(f"Incomplete description inventory: {split}")
        content = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)
        target = output_dir / f"{split}_pairs.jsonl"
        if target.exists() and target.read_text(encoding="utf-8-sig") != content:
            raise ValueError(f"Refusing to replace existing descriptions: {target}; use a fresh output directory.")
        pending.append((target, content))
    for target, content in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-root", type=Path, help="Downloaded data root corresponding to source_relative_path.")
    source.add_argument("--prepared-root", type=Path, help="An existing Dataset_v2 root corresponding to copied_path.")
    parser.add_argument("--out-root", type=Path, default=ROOT / "Dataset_v2")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--pairs-dir", type=Path, default=ROOT / "metadata/source_descriptions")
    parser.add_argument("--images-only", action="store_true", help="Do not restore archived descriptions (for fresh Qwen generation).")
    parser.add_argument("--dry-run", action="store_true", help="Check paths and sizes; do not copy, hash images, or write files.")
    args = parser.parse_args()
    rows = [row for row in load_manifest(args.manifest) if row["dataset"] in args.datasets]
    source_root = (args.raw_root or args.prepared_root).resolve()
    key = "source_relative_path" if args.raw_root else "copied_path"
    status = collections.Counter()
    # Inspect every source before creating any output image.
    sources = [(inside(source_root, r[key]), inside(args.out_root, r["copied_path"]), r) for r in rows]
    missing = [str(p) for p, _, _ in sources if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} source files; first examples: {missing[:5]}")
    mismatches = [str(p) for p, _, r in sources if p.stat().st_size != int(r["file_size"])]
    if mismatches:
        raise ValueError(f"File size differs from the inventory: {mismatches[:5]}")
    if args.dry_run:
        print(json.dumps({"dry_run": True, "candidate_images": len(rows), "source_paths_and_sizes_match": True, "images_hashed": False}, indent=2))
        return
    for index, (src, dest, row) in enumerate(sources, 1):
        status[copy_checked(src, dest, row)] += 1
        if index % 500 == 0:
            print(f"Verified/restored {index}/{len(rows)} images", flush=True)
    if "Kaggle" in args.datasets and not args.images_only:
        restore_pairs(rows, args.pairs_dir, args.out_root)
    write_json(args.out_root / "release_restore_report.json", {
        "helper": "release inventory restorer; not historical preparation code",
        "manifest_sha256": sha256(args.manifest), "images": len(rows), "status": dict(status),
        "description_text_reused": "Kaggle" in args.datasets and not args.images_only,
        "new_deduplication_performed": False})
    print(json.dumps(dict(status), indent=2))


if __name__ == "__main__":
    main()
