"""DynaBPTT — BPTT imagination training as a PPO-backend accelerator.

A PPO experiment's spec (jobs, trajectories-as-labels, eval, export)
is consumed unchanged; the PPO updates are replaced by Dyna-style
world-model BPTT updates.  See
``baseline/framework/dynabptt/DYNABPTT_DESIGN.md`` for the design.
"""
