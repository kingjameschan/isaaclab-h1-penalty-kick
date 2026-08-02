from __future__ import annotations

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

parser = argparse.ArgumentParser(description="Smoke-test the H1 penalty-kick environment.")
parser.add_argument("--num-envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=120)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch

from penalty_agent.penalty_env import PenaltyKickEnv, PenaltyKickEnvCfg


def main() -> None:
    cfg = PenaltyKickEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device or "cuda:0"
    env = PenaltyKickEnv(cfg)
    obs, _ = env.reset()
    assert obs["policy"].shape == (args.num_envs, cfg.observation_space)

    for _ in range(args.steps):
        actions = torch.zeros((args.num_envs, cfg.action_space), device=env.device)
        obs, rewards, terminated, truncated, _ = env.step(actions)
        assert torch.isfinite(obs["policy"]).all()
        assert torch.isfinite(rewards).all()
        assert terminated.dtype == torch.bool
        assert truncated.dtype == torch.bool

    print(
        f"SMOKE_OK envs={args.num_envs} steps={args.steps} "
        f"obs={tuple(obs['policy'].shape)} device={env.device} stage={env.curriculum_stage}"
    )
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
