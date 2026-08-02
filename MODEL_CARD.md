# Model Card

## Model

- Task: 3D humanoid penalty kick
- Robot: Unitree H1
- Policy: feed-forward PPO actor, `84 -> 512 -> 256 -> 128 -> 19`
- Controlled joints: 19
- Simulator: Isaac Lab 2.3.2 / Isaac Sim 5.1.0
- Checkpoint iteration: 745
- Training batch: 8,192 environments x 32 steps per policy update

## Curriculum

1. Learn a close kick with the floating base fixed.
2. Remove the fixed-base assistance.
3. Randomize the ball position and move the goal to 4.0 m.
4. Increase the goal distance to 5.5 m and widen target randomization.

## Evaluation

The released checkpoint was evaluated deterministically with seed 2026 at the final stage:

| Metric | Result |
| --- | ---: |
| Completed episodes | 4,109 |
| Goals | 4,109 |
| Goal rate | 100.0% |
| Kicks | 4,109 |
| Full-ball goal-line crossings | 4,109 |
| Falls | 0 |

The count exceeds the requested 4,096 episodes because multiple GPU environments can finish during the final vectorized simulation step.

## Limitations

- The policy is validated in simulation, not on physical hardware.
- Evaluation covers the configured final-stage distribution, not arbitrary ball or goal placements.
- The environment has no goalkeeper, defenders, wind, turf variation, or actuator latency model.
- A perfect deterministic result on this seed is not evidence of universal robustness.
- Sim-to-real transfer would require domain randomization, safety constraints, actuator modeling, and hardware validation.

## Intended Use

This checkpoint is intended for simulation research, education, and reproducible demonstrations. It is not a controller for deployment on a physical humanoid.
