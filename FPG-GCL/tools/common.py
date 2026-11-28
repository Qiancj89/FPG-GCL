"""Standard-library-only helpers. Importing this module never loads a model."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "metadata/image_index.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DATASETS = ("Kaggle", "WFD2020", "MSWDD2022", "Bangladesh")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(value: str) -> PurePosixPath:
    """Reject absolute, traversal, and drive-relative paths on every OS."""
    text = str(value).replace("\\", "/")
    path = PurePosixPath(text)
    if not text or str(path) == "." or path.is_absolute() or PureWindowsPath(text).drive or ".." in path.parts or ":" in text:
        raise ValueError(f"Expected a safe relative path: {value!r}")
    return path


def inside(root, relative):
    root = Path(root).resolve()
    target = (root / relative_path(str(relative))).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Path escapes its root: {relative!r}")
    return target


def load_manifest(path=MANIFEST):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("The image manifest is empty.")
    required = {"dataset", "split", "category", "group_id", "image_id", "copied_path", "source_relative_path", "file_size", "sha256"}
    if not required.issubset(rows[0]):
        raise ValueError(f"Missing manifest fields: {sorted(required - rows[0].keys())}")
    seen = set()
    for row in rows:
        dest = relative_path(row["copied_path"])
        relative_path(row["source_relative_path"])
        if row["dataset"] not in DATASETS or dest.parts[0] != row["dataset"]:
            raise ValueError(f"Dataset/path mismatch: {row['copied_path']}")
        if row["dataset"] == "Kaggle" and (row["split"] not in ("train", "valid", "test") or len(dest.parts) < 4 or dest.parts[1] != row["split"]):
            raise ValueError(f"Unexpected source split: {row['copied_path']}")
        if row["dataset"] != "Kaggle" and row["split"] != "external":
            raise ValueError(f"Unexpected external split: {row['copied_path']}")
        if str(dest).casefold() in seen:
            raise ValueError(f"Repeated destination: {dest}")
        seen.add(str(dest).casefold())
        if len(row["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in row["sha256"].lower()):
            raise ValueError(f"Invalid SHA-256: {dest}")
        if int(row["file_size"]) <= 0:
            raise ValueError(f"Invalid file size: {dest}")
    return rows


def read_pairs(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]
