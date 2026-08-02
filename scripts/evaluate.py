from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

parser = argparse.ArgumentParser(description="Evaluate a penalty-kick checkpoint on complete deterministic episodes.")
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--num-envs", type=int, default=512)
parser.add_argument("--episodes", type=int, default=4096)
parser.add_argument("--stage", type=int, choices=(0, 1, 2), default=2)
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--output", type=Path)
parser.add_argument("--fix-root", action="store_true")
parser.add_argument("--goal-x", type=float, default=5.5)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from penalty_agent.penalty_env import PenaltyKickEnv, PenaltyKickEnvCfg
from penalty_agent.ppo_cfg import PenaltyKickPPORunnerCfg


def main() -> None:
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    env_cfg = PenaltyKickEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.forced_stage = args.stage
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device or "cuda:0"
    env_cfg.goal_x = args.goal_x
    env_cfg.robot.spawn.articulation_props.fix_root_link = args.fix_root

    agent_cfg = PenaltyKickPPORunnerCfg()
    agent_cfg.device = args.device or "cuda:0"
    env = PenaltyKickEnv(env_cfg)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=env.device)

    obs = wrapped.get_observations()
    with torch.inference_mode():
        while int(env.completed_episodes.item()) < args.episodes:
            actions = policy(obs)
            obs, _, _, _ = wrapped.step(actions)

    completed = int(env.completed_episodes.item())
    result = {
        "checkpoint": str(checkpoint),
        "stage": args.stage,
        "seed": args.seed,
        "fix_root": args.fix_root,
        "goal_x": args.goal_x,
        "requested_episodes": args.episodes,
        "completed_episodes": completed,
        "goals": int(env.completed_goals.item()),
        "goal_rate": float(env.completed_goals.item() / completed),
        "kicks": int(env.completed_kicks.item()),
        "kick_rate": float(env.completed_kicks.item() / completed),
        "goal_line_crossings": int(env.completed_goal_line_crossings.item()),
        "goal_line_crossing_rate": float(env.completed_goal_line_crossings.item() / completed),
        "falls": int(env.completed_falls.item()),
        "fall_rate": float(env.completed_falls.item() / completed),
        "misses_wide": int(env.completed_misses_wide.item()),
        "miss_wide_rate": float(env.completed_misses_wide.item() / completed),
        "misses_high": int(env.completed_misses_high.item()),
        "miss_high_rate": float(env.completed_misses_high.item() / completed),
    }
    output = args.output or checkpoint.with_name(f"{checkpoint.stem}_stage{args.stage}_evaluation.json")
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))
    wrapped.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
