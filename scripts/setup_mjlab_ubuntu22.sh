#!/usr/bin/env bash
set -Eeuo pipefail

# One-shot mjlab setup for Ubuntu 22.04.
#
# Default:
#   bash scripts/setup_mjlab_ubuntu22.sh
#
# Useful options:
#   MJLAB_MODE=pypi bash scripts/setup_mjlab_ubuntu22.sh
#   MJLAB_WORKSPACE=$HOME/mjlab_ws MJLAB_RUN_DEMO=0 bash scripts/setup_mjlab_ubuntu22.sh
#   MJLAB_EXTRA=cu128 bash scripts/setup_mjlab_ubuntu22.sh
#
# Modes:
#   source: clone https://github.com/mujocolab/mjlab.git and run "uv sync"
#   pypi:   create a small uv project and add "mjlab" from PyPI

MJLAB_MODE="${MJLAB_MODE:-source}"
MJLAB_WORKSPACE="${MJLAB_WORKSPACE:-$HOME/mjlab_ws}"
MJLAB_PROJECT_NAME="${MJLAB_PROJECT_NAME:-my_mjlab_project}"
MJLAB_RUN_DEMO="${MJLAB_RUN_DEMO:-1}"
MJLAB_EXTRA="${MJLAB_EXTRA:-}"

log() {
  printf '\n\033[1;34m[mjlab-setup]\033[0m %s\n' "$*"
}

warn() {
  printf '\n\033[1;33m[mjlab-setup warning]\033[0m %s\n' "$*" >&2
}

die() {
  printf '\n\033[1;31m[mjlab-setup error]\033[0m %s\n' "$*" >&2
  exit 1
}

require_ubuntu() {
  if [[ ! -r /etc/os-release ]]; then
    warn "Cannot detect OS from /etc/os-release. Continuing anyway."
    return
  fi

  # shellcheck disable=SC1091
  source /etc/os-release
  if [[ "${ID:-}" != "ubuntu" || "${VERSION_ID:-}" != "22.04" ]]; then
    warn "This script targets Ubuntu 22.04, detected ${PRETTY_NAME:-unknown}. Continuing anyway."
  fi
}

install_system_deps() {
  log "Installing Ubuntu packages"
  sudo apt-get update
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    ca-certificates \
    curl \
    git \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    python3 \
    python3-pip \
    python3-venv \
    libglfw3 \
    libglfw3-dev \
    libglew-dev \
    libgl1-mesa-dev \
    libegl1 \
    libegl1-mesa-dev \
    libosmesa6-dev \
    libx11-6 \
    libxrandr2 \
    libxinerama1 \
    libxcursor1 \
    libxi6 \
    libxxf86vm1 \
    mesa-utils
}

install_uv() {
  if command -v uv >/dev/null 2>&1; then
    log "uv already installed: $(uv --version)"
    return
  fi

  log "Installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh

  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    die "uv was installed but is not on PATH. Open a new shell or add ~/.local/bin to PATH."
  fi
}

check_gpu() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    log "NVIDIA GPU detected"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
  else
    warn "nvidia-smi was not found. mjlab training expects Linux + NVIDIA GPU; CPU/evaluation may still work."
  fi

  if command -v nvcc >/dev/null 2>&1; then
    log "CUDA compiler detected: $(nvcc --version | tail -n 1)"
  else
    warn "nvcc was not found. That is okay if PyTorch/CUDA wheels provide runtime support, but CUDA 12.4+ is recommended for training."
  fi
}

dependency_name() {
  if [[ -n "$MJLAB_EXTRA" ]]; then
    printf 'mjlab[%s]' "$MJLAB_EXTRA"
  else
    printf 'mjlab'
  fi
}

setup_source_mode() {
  mkdir -p "$MJLAB_WORKSPACE"
  cd "$MJLAB_WORKSPACE"

  if [[ -d mjlab/.git ]]; then
    log "mjlab source already exists at $MJLAB_WORKSPACE/mjlab"
  else
    log "Cloning mjlab source"
    git clone https://github.com/mujocolab/mjlab.git
  fi

  cd "$MJLAB_WORKSPACE/mjlab"
  log "Synchronizing mjlab uv environment"
  uv sync

  if [[ "$MJLAB_RUN_DEMO" == "1" ]]; then
    log "Running mjlab demo"
    uv run demo
  fi
}

setup_pypi_mode() {
  mkdir -p "$MJLAB_WORKSPACE"
  cd "$MJLAB_WORKSPACE"

  if [[ ! -d "$MJLAB_PROJECT_NAME" ]]; then
    log "Creating uv project $MJLAB_PROJECT_NAME"
    uv init --package "$MJLAB_PROJECT_NAME"
  fi

  cd "$MJLAB_WORKSPACE/$MJLAB_PROJECT_NAME"
  local dep
  dep="$(dependency_name)"
  log "Adding dependency: $dep"
  uv add "$dep"

  if [[ "$MJLAB_RUN_DEMO" == "1" ]]; then
    log "Running mjlab demo"
    uv run demo
  fi
}

write_env_helper() {
  mkdir -p "$MJLAB_WORKSPACE"
  cat > "$MJLAB_WORKSPACE/mjlab_env.sh" <<'EOF'
# Source this file before headless mjlab runs if rendering complains.
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONUNBUFFERED=1
EOF
  log "Wrote optional environment helper: $MJLAB_WORKSPACE/mjlab_env.sh"
}

main() {
  require_ubuntu
  install_system_deps
  install_uv
  check_gpu

  case "$MJLAB_MODE" in
    source)
      setup_source_mode
      ;;
    pypi)
      setup_pypi_mode
      ;;
    *)
      die "Unknown MJLAB_MODE=$MJLAB_MODE. Use source or pypi."
      ;;
  esac

  write_env_helper
  log "Finished. Workspace: $MJLAB_WORKSPACE"
}

main "$@"
