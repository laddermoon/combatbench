"""G1 submission loading and batch-policy validation helpers.

The submission contract mirrors the Humanoid21-era PolicyBlueprint YAML
conventions for entry-point resolution, but the runtime protocol is the
G1-specific ``infer_batch(obs, reset)`` batch interface. No EnvRuntime or
Policy ABC is involved.
"""

from __future__ import annotations

import shutil
import stat
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import numpy as np

OBS_DIM = 152
ACTION_DIM = 29
MAX_SUBMISSION_BYTES = 256 * 1024 * 1024
FORBIDDEN_SUFFIXES = {".so", ".dll", ".dylib", ".exe"}
POLICY_BLUEPRINT_VERSION = 1


class SubmissionError(RuntimeError):
  """Submission packaging, loading, or interface validation failure."""


class PolicyOutputError(SubmissionError):
  """A policy returned an invalid batch action."""


@dataclass(frozen=True)
class SubmissionBlueprint:
  """Minimal G1 submission blueprint: ``version`` + ``cls`` + ``config``."""

  cls: str
  config: dict[str, Any] = field(default_factory=dict)
  version: int = POLICY_BLUEPRINT_VERSION


def _load_yaml_or_json(text: str) -> Mapping[str, Any]:
  try:
    import yaml

    data = yaml.safe_load(text)
  except ImportError:
    import json

    data = json.loads(text)
  if not isinstance(data, Mapping):
    raise SubmissionError("policy.yaml must contain a mapping at top level")
  return data


def load_submission_blueprint(path: str | Path) -> SubmissionBlueprint:
  """Load the narrow ``policy.yaml`` blueprint used by G1 submissions."""
  path = Path(path)
  raw = path.read_text(encoding="utf-8")
  raw = raw.replace("${DIR}", str(path.parent.resolve()))
  data = _load_yaml_or_json(raw)
  version = int(data.get("version", POLICY_BLUEPRINT_VERSION))
  if version != POLICY_BLUEPRINT_VERSION:
    raise SubmissionError(f"Unsupported policy blueprint version {version}; expected 1")
  if data.get("parameters"):
    raise SubmissionError("Parameterized policy blueprints are not part of the G1 submission contract")
  if "cls" not in data:
    raise SubmissionError("policy.yaml missing required 'cls' key")
  config = data.get("config") or {}
  if not isinstance(config, Mapping):
    raise SubmissionError("policy.yaml 'config' must be a mapping")
  return SubmissionBlueprint(cls=str(data["cls"]), config=dict(config), version=version)


def resolve_submission_class(entry: str) -> type:
  """Resolve ``package.module:Class`` or ``file:/path/to/file.py:Class``."""
  if ":" not in entry:
    raise SubmissionError(
      "policy.yaml cls must be 'package.module:Class' or "
      f"'file:/path/to/file.py:Class', got {entry!r}"
    )
  if entry.startswith("file:"):
    file_text, qualname = entry[5:].split(":", 1)
    file_path = Path(file_text.strip()).resolve()
    if not file_path.exists():
      raise SubmissionError(f"Policy file not found: {file_path}")
    import importlib.util

    module_name = f"_g1_policy_{abs(hash(str(file_path)))}"
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
      raise SubmissionError(f"Failed to load policy module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
  else:
    import importlib

    module_path, qualname = entry.split(":", 1)
    module = importlib.import_module(module_path.strip())

  obj: Any = module
  try:
    for part in qualname.strip().split("."):
      obj = getattr(obj, part)
  except AttributeError as exc:
    raise SubmissionError(f"Class {qualname!r} not found for policy entry {entry!r}") from exc
  if not isinstance(obj, type):
    raise SubmissionError(f"Resolved policy entry {entry!r} is not a class")
  return obj


@dataclass
class LoadedSubmission:
  """A loaded submission with its backing extraction directory."""

  policy: Any
  blueprint: SubmissionBlueprint
  source: Path
  root: Path
  _tempdir: tempfile.TemporaryDirectory | None = None

  def close(self) -> None:
    if self._tempdir is not None:
      self._tempdir.cleanup()
      self._tempdir = None

  def __enter__(self) -> "LoadedSubmission":
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
    self.close()
    return False


def _iter_tree_files(root: Path) -> list[Path]:
  return sorted(p for p in root.rglob("*") if p.is_file())


def validate_submission_tree(root: Path) -> dict[str, Any]:
  """Validate static packaging rules for an extracted submission directory."""
  root = Path(root)
  if not root.is_dir():
    raise SubmissionError(f"Submission directory does not exist: {root}")
  policy_yaml = root / "policy.yaml"
  if not policy_yaml.is_file():
    raise SubmissionError(f"Submission missing required policy.yaml: {root}")

  files = _iter_tree_files(root)
  total_bytes = 0
  forbidden: list[str] = []
  symlinks: list[str] = []
  for path in root.rglob("*"):
    if path.is_symlink():
      symlinks.append(str(path.relative_to(root)))
    if not path.is_file():
      continue
    total_bytes += path.stat().st_size
    if path.suffix.lower() in FORBIDDEN_SUFFIXES:
      forbidden.append(str(path.relative_to(root)))
  if symlinks:
    raise SubmissionError(f"Submission contains symlinks, which are not supported: {symlinks}")
  if forbidden:
    raise SubmissionError(f"Submission contains forbidden binary file types: {forbidden}")
  if total_bytes > MAX_SUBMISSION_BYTES:
    raise SubmissionError(
      f"Submission uncompressed size {total_bytes} exceeds {MAX_SUBMISSION_BYTES} bytes"
    )
  return {
    "file_count": len(files),
    "total_bytes": total_bytes,
    "policy_yaml": str(policy_yaml),
  }


def _validate_zip_member_name(name: str) -> None:
  path = PurePosixPath(name)
  if path.is_absolute() or ".." in path.parts:
    raise SubmissionError(f"Unsafe path in submission zip: {name!r}")


def _extract_zip_safely(zip_path: Path, dest: Path) -> None:
  with zipfile.ZipFile(zip_path) as zf:
    total_uncompressed = sum(int(info.file_size) for info in zf.infolist())
    if total_uncompressed > MAX_SUBMISSION_BYTES:
      raise SubmissionError(
        f"Submission zip uncompressed size {total_uncompressed} exceeds {MAX_SUBMISSION_BYTES} bytes"
      )
    for info in zf.infolist():
      _validate_zip_member_name(info.filename)
      mode = (info.external_attr >> 16) & 0o170000
      if mode == stat.S_IFLNK:
        raise SubmissionError(f"Submission zip contains unsupported symlink: {info.filename!r}")
      if info.is_dir():
        (dest / info.filename).mkdir(parents=True, exist_ok=True)
        continue
      target = dest / info.filename
      target.parent.mkdir(parents=True, exist_ok=True)
      with zf.open(info) as src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst)


def _prepare_submission_root(source: str | Path) -> tuple[Path, tempfile.TemporaryDirectory | None]:
  source = Path(source).expanduser().resolve()
  if source.is_dir():
    return source, None
  if not source.is_file():
    raise SubmissionError(f"Submission path does not exist: {source}")
  if not zipfile.is_zipfile(source):
    raise SubmissionError(f"Submission must be a directory or zip file: {source}")
  tempdir = tempfile.TemporaryDirectory(prefix="g1_submission_")
  try:
    _extract_zip_safely(source, Path(tempdir.name))
  except Exception:
    tempdir.cleanup()
    raise
  return Path(tempdir.name), tempdir


def load_submission(source: str | Path) -> LoadedSubmission:
  """Load a G1 submission zip or extracted directory.

  The returned object must be closed when the caller is done if it was loaded
  from a zip, because the zip is extracted to a temporary directory.
  """
  root, tempdir = _prepare_submission_root(source)
  try:
    validate_submission_tree(root)
    blueprint = load_submission_blueprint(root / "policy.yaml")

    # file: entry points are preferred, but package.module entry points and
    # sibling imports are common in submissions. Add the extraction root while
    # instantiating and keep it available for policy-local dynamic imports.
    root_str = str(root)
    if root_str not in sys.path:
      sys.path.insert(0, root_str)

    cls = resolve_submission_class(blueprint.cls)
    if not hasattr(cls, "infer_batch"):
      raise SubmissionError(
        f"{blueprint.cls} does not define infer_batch(obs, reset); "
        "the Humanoid21 act() protocol is not a G1 submission"
      )
    policy = cls(**dict(blueprint.config))
    if not callable(getattr(policy, "infer_batch", None)):
      raise SubmissionError(f"{type(policy).__name__}.infer_batch is not callable")
    if not callable(getattr(policy, "reset_seed", None)):
      raise SubmissionError(f"{type(policy).__name__} must define reset_seed(seed)")
    return LoadedSubmission(
      policy=policy,
      blueprint=blueprint,
      source=Path(source).expanduser().resolve(),
      root=root,
      _tempdir=tempdir,
    )
  except Exception:
    if tempdir is not None:
      tempdir.cleanup()
    raise


def validate_action_batch(action: Any, batch_size: int, *, side: str = "policy") -> np.ndarray:
  """Validate and return a contract-compliant ``float32 (B,29)`` action batch.

  The runner intentionally enforces the strict submission boundary rather than
  silently coercing invalid outputs. No clipping or squashing is performed.
  """
  label = side
  if not isinstance(action, np.ndarray):
    raise PolicyOutputError(
      f"{label} returned {type(action).__name__}, expected numpy.ndarray"
    )
  if action.shape != (batch_size, ACTION_DIM):
    raise PolicyOutputError(
      f"{label} returned shape {action.shape}, expected {(batch_size, ACTION_DIM)}"
    )
  if action.dtype != np.float32:
    raise PolicyOutputError(f"{label} returned dtype {action.dtype}, expected float32")
  if not bool(np.isfinite(action).all()):
    raise PolicyOutputError(f"{label} returned NaN/Inf action")
  return action


def infer_validated(policy: Any, obs: np.ndarray, reset: np.ndarray, *, side: str) -> np.ndarray:
  """Call ``policy.infer_batch`` and strictly validate its output."""
  if obs.ndim != 2 or obs.shape[1] != OBS_DIM or obs.dtype != np.float32:
    raise ValueError(f"obs must be float32 shape (B,{OBS_DIM}), got {obs.shape} {obs.dtype}")
  if reset.shape != (obs.shape[0],) or reset.dtype != np.bool_:
    raise ValueError(f"reset must be bool shape (B,), got {reset.shape} {reset.dtype}")
  action = policy.infer_batch(obs, reset)
  return validate_action_batch(action, obs.shape[0], side=side)
