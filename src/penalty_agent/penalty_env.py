from __future__ import annotations

from collections.abc import Sequence

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_rotate_inverse

from isaaclab_assets import H1_MINIMAL_CFG

from .task_logic import goal_crossing, shot_alignment_reward


@configclass
class PenaltyKickEnvCfg(DirectRLEnvCfg):
    episode_length_s = 7.0
    decimation = 4
    action_space = 19
    observation_space = 84
    state_space = 0

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="max",
            static_friction=0.9,
            dynamic_friction=0.8,
            restitution=0.05,
        ),
    )
    viewer: ViewerCfg = ViewerCfg(
        eye=(-3.2, -5.5, 2.4),
        lookat=(2.2, 0.0, 0.9),
        resolution=(1280, 720),
        origin_type="env",
        env_index=0,
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=8192,
        env_spacing=9.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    robot: ArticulationCfg = H1_MINIMAL_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    ball: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Ball",
        spawn=sim_utils.SphereCfg(
            radius=0.11,
            mass_props=sim_utils.MassPropertiesCfg(mass=0.43),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                linear_damping=0.04,
                angular_damping=0.04,
                max_linear_velocity=35.0,
                max_angular_velocity=720.0,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=2,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.01,
                rest_offset=0.0,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="average",
                restitution_combine_mode="max",
                static_friction=0.55,
                dynamic_friction=0.45,
                restitution=0.48,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.96, 0.96, 0.96),
                roughness=0.72,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.78, -0.08, 0.11)),
    )

    action_scale = 0.55
    joint_velocity_scale = 0.08
    goal_x = 5.5
    goal_half_width = 1.6
    goal_height = 2.1
    ball_radius = 0.11
    fall_height = 0.62
    field_half_width = 3.4
    max_ball_x = 7.2
    success_hold_s = 0.0
    failure_hold_s = 0.0

    stage_one_control_steps = 3_200
    stage_two_control_steps = 8_000
    curriculum_step_offset = 0
    forced_stage: int | None = None


class PenaltyKickEnv(DirectRLEnv):
    cfg: PenaltyKickEnvCfg

    def __init__(self, cfg: PenaltyKickEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        if self._robot.num_joints != self.cfg.action_space:
            raise RuntimeError(
                f"H1 joint count changed: expected {self.cfg.action_space}, got {self._robot.num_joints}"
            )

        self._right_foot_id = self._robot.find_bodies("right_ankle_link")[0][0]
        self._left_foot_id = self._robot.find_bodies("left_ankle_link")[0][0]
        self._actions = torch.zeros((self.num_envs, self.cfg.action_space), device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)
        self._joint_targets = self._robot.data.default_joint_pos.clone()

        self._target_pos_w = torch.zeros((self.num_envs, 3), device=self.device)
        self._previous_ball_pos_w = self._ball.data.root_pos_w.clone()
        self._step_ball_dx = torch.zeros(self.num_envs, device=self.device)
        self._previous_strike_distance = torch.full((self.num_envs,), -1.0, device=self.device)
        self._has_kicked = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._new_kick = torch.zeros_like(self._has_kicked)
        self._scored = torch.zeros_like(self._has_kicked)
        self._crossed_line = torch.zeros_like(self._has_kicked)
        self._fallen = torch.zeros_like(self._has_kicked)
        self._new_fall = torch.zeros_like(self._has_kicked)
        self._goal_achieved = torch.zeros_like(self._has_kicked)
        self._miss_wide = torch.zeros_like(self._has_kicked)
        self._miss_high = torch.zeros_like(self._has_kicked)
        self._failure_latched = torch.zeros_like(self._has_kicked)
        self._post_goal_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._post_failure_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.completed_episodes = torch.zeros((), dtype=torch.long, device=self.device)
        self.completed_goals = torch.zeros((), dtype=torch.long, device=self.device)
        self.completed_kicks = torch.zeros((), dtype=torch.long, device=self.device)
        self.completed_goal_line_crossings = torch.zeros((), dtype=torch.long, device=self.device)
        self.completed_falls = torch.zeros((), dtype=torch.long, device=self.device)
        self.completed_misses_wide = torch.zeros((), dtype=torch.long, device=self.device)
        self.completed_misses_high = torch.zeros((), dtype=torch.long, device=self.device)

        keys = (
            "alive",
            "upright",
            "support",
            "foot_approach",
            "foot_drive",
            "contact",
            "ball_progress",
            "shot_speed",
            "accuracy",
            "goal",
            "miss",
            "hesitation",
            "fall",
            "action_rate",
        )
        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float32, device=self.device) for key in keys
        }

    def _spawn_goal(self) -> None:
        white = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.93, 0.95, 0.96), roughness=0.45)
        post_cfg = sim_utils.CuboidCfg(
            size=(0.12, 0.12, self.cfg.goal_height),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            visual_material=white,
        )
        crossbar_cfg = post_cfg.copy()
        crossbar_cfg.size = (0.12, 2.0 * self.cfg.goal_half_width + 0.12, 0.12)
        for side, y in (("Left", self.cfg.goal_half_width), ("Right", -self.cfg.goal_half_width)):
            post_cfg.func(
                f"/World/envs/env_.*/Goal{side}",
                post_cfg,
                translation=(self.cfg.goal_x, y, self.cfg.goal_height / 2.0),
            )
        crossbar_cfg.func(
            "/World/envs/env_.*/GoalCrossbar",
            crossbar_cfg,
            translation=(self.cfg.goal_x, 0.0, self.cfg.goal_height),
        )

    def _setup_scene(self) -> None:
        self._robot = Articulation(self.cfg.robot)
        self._ball = RigidObject(self.cfg.ball)
        spawn_ground_plane(
            prim_path="/World/ground",
            cfg=GroundPlaneCfg(
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    friction_combine_mode="multiply",
                    restitution_combine_mode="max",
                    static_friction=1.0,
                    dynamic_friction=0.9,
                    restitution=0.04,
                )
            ),
        )
        self._spawn_goal()
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/ground"])
        self.scene.articulations["robot"] = self._robot
        self.scene.rigid_objects["ball"] = self._ball

        sim_utils.DomeLightCfg(intensity=2300.0, color=(0.80, 0.82, 0.86)).func(
            "/World/DomeLight", sim_utils.DomeLightCfg(intensity=2300.0, color=(0.80, 0.82, 0.86))
        )
        sim_utils.DistantLightCfg(intensity=1600.0, color=(1.0, 0.96, 0.88)).func(
            "/World/KeyLight", sim_utils.DistantLightCfg(intensity=1600.0, color=(1.0, 0.96, 0.88))
        )

    @property
    def curriculum_stage(self) -> int:
        if self.cfg.forced_stage is not None:
            return int(self.cfg.forced_stage)
        curriculum_steps = self.cfg.curriculum_step_offset + self.common_step_counter
        if curriculum_steps >= self.cfg.stage_two_control_steps:
            return 2
        if curriculum_steps >= self.cfg.stage_one_control_steps:
            return 1
        return 0

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._previous_actions.copy_(self._actions)
        self._actions = actions.clamp(-1.0, 1.0)
        self._joint_targets = self._robot.data.default_joint_pos + self.cfg.action_scale * self._actions
        limits = self._robot.data.soft_joint_pos_limits
        self._joint_targets.clamp_(limits[..., 0], limits[..., 1])

    def _apply_action(self) -> None:
        self._robot.set_joint_position_target(self._joint_targets)

    def _task_state(self) -> None:
        ball_pos = self._ball.data.root_pos_w
        self._step_ball_dx = ball_pos[:, 0] - self._previous_ball_pos_w[:, 0]
        ball_speed = torch.linalg.norm(self._ball.data.root_lin_vel_w, dim=1)
        moved = torch.linalg.norm(ball_pos - self._previous_ball_pos_w, dim=1) > 0.006
        self._new_kick = (~self._has_kicked) & moved & (ball_speed > 0.22)
        self._has_kicked |= self._new_kick
        self._scored, self._crossed_line = goal_crossing(
            self._previous_ball_pos_w,
            ball_pos,
            self.scene.env_origins,
            self.cfg.goal_x,
            self.cfg.goal_half_width,
            self.cfg.goal_height,
            self.cfg.ball_radius,
        )
        self._goal_achieved |= self._scored
        local_ball = ball_pos - self.scene.env_origins
        missed = self._crossed_line & (~self._scored)
        self._miss_wide = missed & (torch.abs(local_ball[:, 1]) > self.cfg.goal_half_width - self.cfg.ball_radius)
        self._miss_high = missed & (local_ball[:, 2] > self.cfg.goal_height - self.cfg.ball_radius)
        self._post_goal_steps += self._goal_achieved.long()
        self._previous_ball_pos_w.copy_(ball_pos)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        root_pos = self._robot.data.root_pos_w
        root_quat = self._robot.data.root_quat_w
        ball_rel_b = quat_rotate_inverse(root_quat, self._ball.data.root_pos_w - root_pos)
        ball_vel_b = quat_rotate_inverse(root_quat, self._ball.data.root_lin_vel_w)
        target_rel_ball = (self._target_pos_w - self._ball.data.root_pos_w) / 6.0
        right_foot_rel_ball = (
            self._robot.data.body_pos_w[:, self._right_foot_id] - self._ball.data.root_pos_w
        )
        left_foot_rel_root = self._robot.data.body_pos_w[:, self._left_foot_id] - root_pos
        phase = self.episode_length_buf.float() / float(self.max_episode_length)
        phase_features = torch.stack((torch.sin(2.0 * torch.pi * phase), torch.cos(2.0 * torch.pi * phase)), dim=1)

        obs = torch.cat(
            (
                self._robot.data.root_lin_vel_b,
                self._robot.data.root_ang_vel_b,
                self._robot.data.projected_gravity_b,
                self._robot.data.joint_pos - self._robot.data.default_joint_pos,
                self._robot.data.joint_vel * self.cfg.joint_velocity_scale,
                self._actions,
                ball_rel_b,
                ball_vel_b,
                target_rel_ball,
                right_foot_rel_ball,
                left_foot_rel_root,
                phase_features,
                self._has_kicked.float().unsqueeze(1),
            ),
            dim=1,
        )
        return {"policy": obs.clamp(-10.0, 10.0)}

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._task_state()
        local_ball = self._ball.data.root_pos_w - self.scene.env_origins
        fallen_now = self._robot.data.root_pos_w[:, 2] < self.cfg.fall_height
        self._new_fall = fallen_now & (~self._failure_latched)
        self._failure_latched |= fallen_now
        self._fallen = self._failure_latched
        self._post_failure_steps += self._failure_latched.long()
        ball_out = (
            (torch.abs(local_ball[:, 1]) > self.cfg.field_half_width)
            | (local_ball[:, 0] > self.cfg.max_ball_x)
            | (local_ball[:, 0] < -1.5)
        )
        success_hold_steps = int(round(self.cfg.success_hold_s / self.step_dt))
        failure_hold_steps = int(round(self.cfg.failure_hold_s / self.step_dt))
        success_done = self._goal_achieved & (self._post_goal_steps > success_hold_steps)
        failure_done = self._failure_latched & (self._post_failure_steps > failure_hold_steps)
        missed_goal = self._crossed_line & (~self._scored)
        finished = success_done | failure_done | missed_goal | (ball_out & (~self._goal_achieved))
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return finished, time_out

    def _get_rewards(self) -> torch.Tensor:
        root_pos = self._robot.data.root_pos_w
        ball_pos = self._ball.data.root_pos_w
        right_foot = self._robot.data.body_pos_w[:, self._right_foot_id]
        left_foot = self._robot.data.body_pos_w[:, self._left_foot_id]

        desired_strike_pos = ball_pos + torch.tensor([-0.16, 0.0, 0.01], device=self.device)
        strike_distance = torch.linalg.norm(right_foot - desired_strike_pos, dim=1)
        strike_direction = desired_strike_pos - right_foot
        strike_direction = strike_direction / torch.linalg.norm(strike_direction, dim=1, keepdim=True).clamp_min(1.0e-6)
        right_foot_velocity = self._robot.data.body_lin_vel_w[:, self._right_foot_id]
        foot_drive_speed = torch.sum(right_foot_velocity * strike_direction, dim=1).clamp(min=0.0, max=3.0)
        valid_previous_distance = self._previous_strike_distance >= 0.0
        approach_progress = torch.where(
            valid_previous_distance,
            self._previous_strike_distance - strike_distance,
            torch.zeros_like(strike_distance),
        ).clamp(min=-0.08, max=0.08)
        self._previous_strike_distance.copy_(strike_distance.detach())
        left_support_height = torch.abs(left_foot[:, 2] - self.cfg.ball_radius)
        upright = torch.square(self._robot.data.projected_gravity_b[:, 2].clamp(max=0.0))
        directed_speed, accuracy = shot_alignment_reward(ball_pos, self._ball.data.root_lin_vel_w, self._target_pos_w)
        phase = self.episode_length_buf.float() / float(self.max_episode_length)

        rewards = {
            "alive": torch.ones(self.num_envs, device=self.device) * 0.10,
            "upright": 0.40 * upright,
            "support": 0.15 * torch.exp(-torch.square(left_support_height) / 0.012),
            "foot_approach": 0.12 * torch.exp(-torch.square(strike_distance) / 0.45) * (~self._has_kicked),
            "foot_drive": (8.0 * approach_progress + 0.03 * foot_drive_speed) * (~self._has_kicked),
            "contact": 25.0 * self._new_kick.float(),
            "ball_progress": 25.0 * self._step_ball_dx.clamp(min=0.0, max=0.20),
            "shot_speed": 0.30 * directed_speed * self._has_kicked.float(),
            "accuracy": 1.00 * directed_speed * accuracy * self._has_kicked.float(),
            "goal": 500.0 * self._scored.float(),
            "miss": -150.0 * (self._crossed_line & (~self._scored)).float(),
            "hesitation": -0.15 * ((phase > 0.35) & (~self._has_kicked)).float(),
            "fall": -15.0 * self._new_fall.float(),
            "action_rate": -0.010 * torch.mean(torch.square(self._actions - self._previous_actions), dim=1),
        }
        for key, value in rewards.items():
            self._episode_sums[key] += value
        return torch.stack(tuple(rewards.values())).sum(dim=0)

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        completed = self.episode_length_buf[env_ids] > 0
        if torch.any(completed):
            completed_ids = env_ids[completed]
            self.completed_episodes += completed_ids.numel()
            self.completed_goals += self._goal_achieved[completed_ids].sum()
            self.completed_kicks += self._has_kicked[completed_ids].sum()
            self.completed_goal_line_crossings += self._crossed_line[completed_ids].sum()
            self.completed_falls += self._fallen[completed_ids].sum()
            self.completed_misses_wide += self._miss_wide[completed_ids].sum()
            self.completed_misses_high += self._miss_high[completed_ids].sum()

        self.extras["log"] = {}
        if len(env_ids) > 0:
            for key, values in self._episode_sums.items():
                self.extras["log"][f"Episode_Reward/{key}"] = values[env_ids].mean().item()
                values[env_ids] = 0.0
            self.extras["log"]["Metrics/goal_rate"] = self._scored[env_ids].float().mean().item()
            self.extras["log"]["Metrics/kick_rate"] = self._has_kicked[env_ids].float().mean().item()
            self.extras["log"]["Curriculum/stage"] = float(self.curriculum_stage)

        self._robot.reset(env_ids)
        self._ball.reset(env_ids)
        super()._reset_idx(env_ids)

        stage = self.curriculum_stage
        count = len(env_ids)
        origins = self.scene.env_origins[env_ids]

        root_state = self._robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += origins
        if stage >= 1:
            root_state[:, 0] += torch.empty(count, device=self.device).uniform_(-0.08, 0.04)
            root_state[:, 1] += torch.empty(count, device=self.device).uniform_(-0.05, 0.05)
        joint_pos = self._robot.data.default_joint_pos[env_ids].clone()
        if stage >= 1:
            joint_pos += torch.empty_like(joint_pos).uniform_(-0.025, 0.025)
        joint_vel = torch.zeros_like(joint_pos)
        self._robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        ball_state = self._ball.data.default_root_state[env_ids].clone()
        ball_state[:, :3] += origins
        if stage == 0:
            ball_state[:, 0] = origins[:, 0] + 0.28
            ball_state[:, 1] = origins[:, 1] - 0.20
        elif stage == 1:
            ball_state[:, 0] = origins[:, 0] + torch.empty(count, device=self.device).uniform_(0.32, 0.46)
            ball_state[:, 1] = origins[:, 1] + torch.empty(count, device=self.device).uniform_(-0.24, -0.12)
        else:
            ball_state[:, 0] = origins[:, 0] + torch.empty(count, device=self.device).uniform_(0.45, 0.62)
            ball_state[:, 1] = origins[:, 1] + torch.empty(count, device=self.device).uniform_(-0.25, -0.10)
        ball_state[:, 2] = self.cfg.ball_radius + 0.003
        ball_state[:, 7:] = 0.0
        self._ball.write_root_pose_to_sim(ball_state[:, :7], env_ids)
        self._ball.write_root_velocity_to_sim(ball_state[:, 7:], env_ids)

        target_y_range = 0.0 if stage == 0 else (0.55 if stage == 1 else 1.15)
        self._target_pos_w[env_ids, 0] = origins[:, 0] + self.cfg.goal_x
        self._target_pos_w[env_ids, 1] = origins[:, 1]
        if target_y_range > 0.0:
            self._target_pos_w[env_ids, 1] += torch.empty(count, device=self.device).uniform_(
                -target_y_range, target_y_range
            )
        self._target_pos_w[env_ids, 2] = 0.42

        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self._joint_targets[env_ids] = joint_pos
        self._has_kicked[env_ids] = False
        self._new_kick[env_ids] = False
        self._scored[env_ids] = False
        self._crossed_line[env_ids] = False
        self._fallen[env_ids] = False
        self._new_fall[env_ids] = False
        self._goal_achieved[env_ids] = False
        self._miss_wide[env_ids] = False
        self._miss_high[env_ids] = False
        self._failure_latched[env_ids] = False
        self._post_goal_steps[env_ids] = 0
        self._post_failure_steps[env_ids] = 0
        self._previous_ball_pos_w[env_ids] = ball_state[:, :3]
        self._step_ball_dx[env_ids] = 0.0
        self._previous_strike_distance[env_ids] = -1.0
