"""Package an extracted G1 submission directory into a contract-shaped zip."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mjlab_combat.submission import validate_submission_tree

EXCLUDE_DIRS = {"__pycache__", ".git", ".pytest_cache"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--dir", required=True, help="extracted submission directory containing policy.yaml")
  parser.add_argument("--out", required=True, help="output zip path")
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  root = Path(args.dir).expanduser().resolve()
  report = validate_submission_tree(root)
  out = Path(args.out).expanduser().resolve()
  out.parent.mkdir(parents=True, exist_ok=True)
  with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(root.rglob("*")):
      if not path.is_file():
        continue
      rel = path.relative_to(root)
      if any(part in EXCLUDE_DIRS for part in rel.parts):
        continue
      if path.suffix.lower() in EXCLUDE_SUFFIXES:
        continue
      zf.write(path, rel.as_posix())
  print({
    "input": str(root),
    "output": str(out),
    "files": report["file_count"],
    "uncompressed_bytes": report["total_bytes"],
    "zip_bytes": out.stat().st_size,
  })


if __name__ == "__main__":
  main()
