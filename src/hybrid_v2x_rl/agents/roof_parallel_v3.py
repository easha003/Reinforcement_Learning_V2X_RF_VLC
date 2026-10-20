"""Load the declared 10-ms parallel optical-chain feasibility profile."""

from __future__ import annotations

from pathlib import Path

from hybrid_v2x_rl.config.loader import exploratory_ppo_config_layers, load_config
from hybrid_v2x_rl.config.models import ProjectConfig
from hybrid_v2x_rl.config.validation import validate_project_config
from hybrid_v2x_rl.mean_field.optical_execution import validate_optical_execution


def load_parallel_profile(root: Path) -> ProjectConfig:
    config = load_config(
        (*exploratory_ppo_config_layers(root), root / "configs/channel/vlc_roof_parallel_v3.yaml"),
        project_root=root,
    )
    validate_project_config(config)
    validate_optical_execution(config)
    if config.vlc.execution_profile != "roof-eight-parallel-v3":
        raise ValueError("roof parallel v3 configuration did not bind its execution profile")
    return config
