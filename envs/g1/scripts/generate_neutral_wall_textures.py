"""Generate neutral, unbranded wall textures for the G1 circular arena."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

WIDTH = 170
HEIGHT = 1024


def generate(path: Path, variant: int) -> None:
  img = Image.new("RGB", (WIDTH, HEIGHT), (238, 238, 232))
  draw = ImageDraw.Draw(img)

  for y, color, width in (
    (668, (184, 193, 205), 3),
    (672, (226, 229, 229), 1),
    (906, (184, 193, 205), 2),
    (910, (226, 229, 229), 1),
  ):
    draw.rectangle((0, y, WIDTH, min(HEIGHT, y + width)), fill=color)

  phase = (variant * 37) % WIDTH
  for x in ((phase, phase + 84) if phase + 84 < WIDTH else (phase,)):
    draw.line((x, 0, x, HEIGHT), fill=(232, 232, 226), width=1)

  for y in range(128, 640, 128):
    draw.line((0, y, WIDTH, y), fill=(232, 232, 226), width=1)

  path.parent.mkdir(parents=True, exist_ok=True)
  img.save(path)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "textures")
  args = parser.parse_args()
  for variant in range(6):
    out = args.out_dir / f"wall_neutral_{variant}.png"
    generate(out, variant)
    print(out)


if __name__ == "__main__":
  main()
