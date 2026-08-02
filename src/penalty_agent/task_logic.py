from __future__ import annotations

import torch


def goal_crossing(
    previous_ball_pos: torch.Tensor,
    ball_pos: torch.Tensor,
    env_origins: torch.Tensor,
    goal_x: float,
    goal_half_width: float,
    goal_height: float,
    ball_radius: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return masks for a valid goal and any forward goal-line crossing."""
    crossing_x = goal_x + ball_radius
    previous_x = previous_ball_pos[:, 0] - env_origins[:, 0]
    local_pos = ball_pos - env_origins
    crossed = (previous_x < crossing_x) & (local_pos[:, 0] >= crossing_x)
    inside_width = torch.abs(local_pos[:, 1]) <= goal_half_width - ball_radius
    # Ground contact permits millimeter-scale solver penetration; only the crossbar needs a full-ball margin.
    inside_height = (local_pos[:, 2] >= 0.0) & (local_pos[:, 2] <= goal_height - ball_radius)
    return crossed & inside_width & inside_height, crossed


def shot_alignment_reward(
    ball_pos: torch.Tensor,
    ball_velocity: torch.Tensor,
    target_pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Measure forward shot speed and predicted goal-plane accuracy."""
    to_target = target_pos - ball_pos
    target_direction = to_target / torch.linalg.norm(to_target, dim=1, keepdim=True).clamp_min(1.0e-6)
    directed_speed = torch.sum(ball_velocity * target_direction, dim=1).clamp(min=0.0, max=12.0)

    forward_speed = ball_velocity[:, 0].clamp_min(0.05)
    time_to_target = (to_target[:, 0] / forward_speed).clamp(min=0.0, max=3.0)
    predicted_y = ball_pos[:, 1] + ball_velocity[:, 1] * time_to_target
    lateral_error = predicted_y - target_pos[:, 1]
    predicted_z = ball_pos[:, 2] + ball_velocity[:, 2] * time_to_target - 0.5 * 9.81 * torch.square(time_to_target)
    vertical_error = predicted_z - target_pos[:, 2]
    accuracy = torch.exp(-torch.square(lateral_error) / 0.45 - torch.square(vertical_error) / 0.30)
    return directed_speed, accuracy
