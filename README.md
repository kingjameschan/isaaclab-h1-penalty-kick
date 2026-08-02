# H1 Penalty Kick in Isaac Lab

A GPU-parallel reinforcement-learning task that teaches a 3D Unitree H1 humanoid to kick a physics ball through a regulation-style goal frame.

## Highlights

- NVIDIA Isaac Lab 2.3.2 and Isaac Sim 5.1.0
- Unitree H1 with 19 actively controlled joints
- 84-dimensional policy observation and 19-dimensional action
- GPU-parallel PPO with 8,192 environments per update
- Physical 0.43 kg ball, posts, crossbar, and full-ball goal-line validation
- Staged curriculum: fixed-root kick, free-root kick, randomized ball placement, and a 5.5 m final goal
- Released checkpoint: 4,109 goals in 4,109 deterministic evaluation episodes, with zero falls

## Repository Layout

```text
src/penalty_agent/       Environment, task logic, and PPO configuration
scripts/train.py         GPU-parallel training entry point
scripts/evaluate.py      Complete-episode deterministic evaluation
scripts/smoke_env.py     Environment smoke test
tests/                   Pure task-logic tests
pretrained/              Released policy checkpoint
results/                 Sanitized evaluation result
```

## Requirements

- Windows or Linux with a CUDA-capable NVIDIA GPU
- Isaac Lab 2.3.2
- Isaac Sim 5.1.0
- Python 3.11 from the Isaac Lab environment
- PyTorch 2.7 with CUDA 12.8 for the tested setup

Install Isaac Lab first, then clone this repository and run all commands with the Python interpreter from that Isaac Lab environment. NVIDIA and Unitree assets are not redistributed here.

## Test

```powershell
python -m pytest tests -q
python scripts/smoke_env.py --headless --num-envs 64 --steps 120
```

## Evaluate the Released Policy

```powershell
python scripts/evaluate.py pretrained/h1_penalty_policy.pt `
  --headless `
  --num-envs 4096 `
  --episodes 4096 `
  --stage 2 `
  --goal-x 5.5 `
  --seed 2026 `
  --output results/evaluation_seed2026.json
```

## Train

The default configuration uses 8,192 parallel environments on `cuda:0`:

```powershell
python scripts/train.py --headless --num-envs 8192 --max-iterations 1200
```

The released checkpoint used staged curriculum runs. `train.py` exposes `--resume`, `--forced-stage`, `--fix-root`, `--goal-x`, and `--curriculum-step-offset` so each stage can be reproduced or modified explicitly.

## Success Definition

A goal is counted only when the full ball crosses the goal line, remains inside both posts with ball-radius margins, and stays below the crossbar with the same margin. A separate numerical tolerance permits legal ground-rolling contact without weakening the post or crossbar checks.

See [MODEL_CARD.md](MODEL_CARD.md) for evaluation scope and limitations.

## License

The original code in this repository is released under the MIT License. Isaac Lab, Isaac Sim, NVIDIA assets, and Unitree assets retain their respective licenses.
