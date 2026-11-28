"""Ordered entry points for unchanged archived experiment scripts.

--list and --dry-run use the standard library only and never import experiment code.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
from common import ROOT, read_json, sha256, write_json


def main():
    stages = read_json(ROOT / "configs/stages.json")["stages"]
    by_name = {stage["id"]: stage for stage in stages}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=list(by_name))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=ROOT, help="Working directory containing Dataset_v2, label_map.json and experiment outputs.")
    args = parser.parse_args()
    if args.list or not args.stage:
        for stage in stages:
            print(f"{stage['order']:02d}  {stage['id']:<18} {stage['script']}")
        return
    stage = by_name[args.stage]
    work = args.work_dir.resolve()
    source = ROOT / stage["script"]
    missing = [p for p in stage["requires"] if not (work / p).exists()]
    plan = {"stage": stage["id"], "script": stage["script"], "working_directory": str(work),
            "requires": stage["requires"], "missing": missing, "produces": stage["produces"],
            "runs_training": stage["training"], "runs_model_inference": True, "dry_run": args.dry_run}
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if missing:
        parser.error("Missing prerequisites: " + ", ".join(missing) + ". See docs/EXECUTION_ORDER.md.")
    if (work / "label_map.json").exists() and read_json(work / "label_map.json") != read_json(ROOT / "label_map.json"):
        parser.error("The work-directory label_map.json differs from the released source class order.")
    versions = {}
    for package in ("torch", "torchvision", "transformers", "timm", "numpy", "scikit-learn", "Pillow", "opencv-python", "tqdm", "bitsandbytes", "accelerate", "qwen-vl-utils"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log = work / "run_metadata" / f"{stamp}_{args.stage}.json"
    record = {**plan, "started_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
              "packages": versions, "source_sha256": sha256(source), "model_source_sha256": sha256(ROOT / "src/model_fpg_gcl.py"),
              "configuration_reference": "configs/experiment_protocol.json", "status": "running"}
    write_json(log, record)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        result = subprocess.run([sys.executable, str(source)], cwd=work, env=env, check=False)
        record["return_code"] = result.returncode
        record["status"] = "completed" if result.returncode == 0 else "failed"
        if result.returncode == 0:
            record["missing_expected_outputs"] = [p for p in stage["produces"] if not (work / p).is_file()]
            if record["missing_expected_outputs"]:
                record["status"] = "incomplete_outputs"
        code = result.returncode or (1 if record["status"] != "completed" else 0)
    except KeyboardInterrupt:
        record["status"] = "interrupted"
        code = 130
    except OSError as error:
        record["status"] = "launch_failed"
        record["error"] = str(error)
        code = 1
    finally:
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(log, record)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
