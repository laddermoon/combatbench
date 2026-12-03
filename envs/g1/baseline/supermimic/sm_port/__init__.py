"""SuperMimic reproduction on the CombatBench G1 (mjlab) environment.

Vendor code lives in ``vendor/supermimic_mjlab`` (git submodule, pristine
upstream). This package injects the CombatBench-side environment and the
frozen 97-dim proprioception observation into the upstream seams at import
time — no vendored source is modified.
"""
