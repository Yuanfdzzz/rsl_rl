# RSL-RL V1 Monorepo

This repository is organized as a single workspace that contains the RL library,
Unitree training environments, deployment utilities, robot resources, and setup
scripts.

## Layout

- `rsl_rl/`: PPO and HIM/PPO learning code.
- `unitree_rl_gym/`: Unitree environments, robot assets, deployment scripts, and task configs.
- `scripts/`: Host setup helpers for MJLab, NVIDIA driver, and CUDA.
- `licenses/`: Third-party dependency license notices.
- `TRAINING_HIMLOCO.md`: HIMLoco/G1 training notes.

## Repository Policy

- Source code, configs, robot descriptions, and deployment scripts are tracked in
  the top-level Git repository.
- Generated training logs, checkpoints, caches, virtual environments, and local
  machine files are ignored by `.gitignore`.
- Large robot assets and model artifacts are marked as binary in `.gitattributes`
  to avoid unreadable diffs.
- The old nested `unitree_rl_gym/.git` directory was moved to
  `.embedded_git_backups/` during monorepo conversion and is ignored by Git.

## First Commands

```bash
git status --short
git add -A
git commit -m "Create monorepo workspace"
```

Review the staged file list before committing, especially large assets under
`unitree_rl_gym/resources/` and pretrained policies under
`unitree_rl_gym/deploy/pre_train/`.
