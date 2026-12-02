"""Comparison baselines for Geo-ADMM-RL.

Includes:
- ``baselines.classical_3d``: Uncontrolled, BlueSky MVP-3D, and 3D Velocity Obstacle (VO-3D / ORCA-3D).
- ``baselines.sarl_evaluator``: ICML 2026 SARL (Gu et al.) SparseActor, PERG obs builder, and official KSS shield.
- ``baselines/sarl/``: Full audited reproduction sub-project of SARL (ICML 2026).
"""

from baselines.classical_3d import mvp_3d_commands, uncontrolled_commands, vo_3d_commands

__all__ = ["mvp_3d_commands", "uncontrolled_commands", "vo_3d_commands"]
