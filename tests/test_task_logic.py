from __future__ import annotations

import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from penalty_agent.task_logic import goal_crossing, shot_alignment_reward


def test_goal_requires_crossing_inside_frame() -> None:
    origins = torch.zeros((3, 3))
    previous = torch.tensor([[5.6, 0.0, 0.11], [5.6, 2.0, 0.11], [5.6, 0.0, 2.05]])
    current = torch.tensor([[5.7, 0.0, 0.11], [5.7, 2.0, 0.11], [5.7, 0.0, 2.05]])
    scored, crossed = goal_crossing(previous, current, origins, 5.5, 1.6, 2.1, 0.11)
    assert crossed.tolist() == [True, True, True]
    assert scored.tolist() == [True, False, False]


def test_goal_uses_environment_local_coordinates() -> None:
    origins = torch.tensor([[18.0, -9.0, 0.0]])
    previous = torch.tensor([[23.6, -8.7, 0.4]])
    current = torch.tensor([[23.7, -8.7, 0.4]])
    scored, _ = goal_crossing(previous, current, origins, 5.5, 1.6, 2.1, 0.11)
    assert scored.item() is True


def test_ground_rolling_ball_counts_with_contact_tolerance() -> None:
    origins = torch.zeros((1, 3))
    previous = torch.tensor([[5.60, 0.0, 0.105]])
    current = torch.tensor([[5.62, 0.0, 0.105]])
    scored, crossed = goal_crossing(previous, current, origins, 5.5, 1.6, 2.1, 0.11)
    assert crossed.item() is True
    assert scored.item() is True


def test_aligned_shot_scores_better_than_lateral_shot() -> None:
    ball = torch.tensor([[1.0, 0.0, 0.11], [1.0, 0.0, 0.11]])
    target = torch.tensor([[5.5, 0.0, 0.42], [5.5, 0.0, 0.42]])
    velocity = torch.tensor([[6.0, 0.0, 0.4], [4.0, 4.0, 0.4]])
    speed, accuracy = shot_alignment_reward(ball, velocity, target)
    assert speed[0] > speed[1]
    assert accuracy[0] > accuracy[1]
