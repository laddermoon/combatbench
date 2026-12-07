"""Summarize expansion-pilot evaluation directories as a compact table."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def read_summary(path: Path) -> dict | None:
  file = path / "summary.json"
  if not file.exists():
    return None
  return json.loads(file.read_text())


def main() -> None:
  root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs")
  rows = []
  for directory in sorted(root.glob("expansion_*")):
    if not directory.is_dir():
      continue
    summary = read_summary(directory)
    if not summary:
      rows.append((directory.name, "running/incomplete", "", "", ""))
      continue
    for mode, data in sorted(summary.items()):
      rows.append(
        (
          directory.name,
          mode,
          f"{data['successes']}/{data['motion_count']}",
          f"{data['mean_completion']:.4f}",
          f"{data['normalized_return']:.4f}",
        )
      )
  widths = [max(len(str(row[i])) for row in rows + [("run", "mode", "success", "completion", "return")]) for i in range(5)]
  print(" ".join(word.ljust(widths[i]) for i, word in enumerate(("run", "mode", "success", "completion", "return"))))
  for row in rows:
    print(" ".join(str(word).ljust(widths[i]) for i, word in enumerate(row)))


if __name__ == "__main__":
  main()
