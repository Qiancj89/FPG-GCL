"""Validate the retained inventory and captions without decoding images or loading models."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from common import IMAGE_EXTENSIONS, MANIFEST, ROOT, inside, load_manifest, read_json, read_pairs, relative_path, sha256, write_json


def validate(data_root, pairs_dir, manifest=MANIFEST, checksums=False):
    rows = load_manifest(manifest)
    labels = read_json(ROOT / "label_map.json")
    expected = {r["copied_path"]: r for r in rows}
    failures = []
    partitions = collections.Counter()
    for row in rows:
        partition = (row["dataset"], row["split"])
        partitions[partition] += 1
        path = inside(data_root, row["copied_path"])
        if row["category"] not in labels:
            failures.append("Unknown category: " + row["category"])
        if not path.is_file():
            failures.append("Missing image: " + row["copied_path"])
        elif path.stat().st_size != int(row["file_size"]):
            failures.append("Image size differs: " + row["copied_path"])
        elif checksums and sha256(path) != row["sha256"]:
            failures.append("Image SHA-256 differs: " + row["copied_path"])
    # Extra images would be silently included by the original external folder loaders.
    actual = set()
    for dataset in {r["dataset"] for r in rows}:
        folder = Path(data_root) / dataset
        if folder.exists():
            actual.update(p.relative_to(data_root).as_posix() for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    extras = sorted(actual - set(expected))
    if extras:
        failures.append(f"{len(extras)} unlisted images would change evaluation membership; examples: {extras[:5]}")
    overlaps = {}
    for field in ("sha256", "image_id", "group_id"):
        groups = collections.defaultdict(set)
        for row in rows:
            groups[row[field]].add((row["dataset"], row["split"]))
        hits = sum(len(values) > 1 for values in groups.values())
        overlaps[field] = hits
        if hits:
            failures.append(f"{field} appears in multiple dataset partitions: {hits} groups")
    caption_counts = {}
    for split in ("train", "valid", "test"):
        path = Path(pairs_dir) / (split + "_pairs.jsonl")
        if not path.is_file():
            failures.append("Missing description file: " + path.name)
            continue
        items, seen = read_pairs(path), set()
        for item in items:
            key = "Kaggle/" + str(relative_path(item["image_rel_path"]))
            if key in seen:
                failures.append("Repeated description row: " + key)
            seen.add(key)
            row = expected.get(key)
            if row is None or row["split"] != split or item["category"] != row["category"]:
                failures.append("Caption membership/category mismatch: " + key)
            if not str(item.get("description", "")).strip():
                failures.append("Empty description: " + key)
            raw_path = item.get("image_abs_path", "")
            candidate = Path(raw_path)
            if not raw_path or (candidate.exists() and not candidate.is_file()):
                failures.append("Invalid image_abs_path would prevent the original loader fallback: " + key)
            elif candidate.is_file() and candidate.resolve() != inside(data_root, key):
                failures.append("Caption points to a different prepared image location: " + key)
        if seen != {k for k, r in expected.items() if r["dataset"] == "Kaggle" and r["split"] == split}:
            failures.append("Caption coverage differs from inventory: " + split)
        caption_counts[split] = len(items)
    return {"ok": not failures, "image_count": len(rows), "checksum_verification": bool(checksums),
            "partitions": [{"dataset": d, "split": s, "images": n} for (d, s), n in sorted(partitions.items())],
            "description_rows": caption_counts, "cross_partition_inventory_overlaps": overlaps,
            "near_duplicate_check_performed": False, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "Dataset_v2")
    parser.add_argument("--pairs-dir", type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--checksums", action="store_true", help="Read every image to verify SHA-256; slower than the default size check.")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate(args.data_root.resolve(), args.pairs_dir or args.data_root / "Kaggle_multimodal_pairs_en", args.manifest, args.checksums)
    if args.report:
        write_json(args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
