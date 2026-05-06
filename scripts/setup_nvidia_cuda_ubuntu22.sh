#!/usr/bin/env bash
set -Eeuo pipefail

# NVIDIA driver + CUDA Toolkit setup for Ubuntu 22.04.
#
# Safe default: dry-run only.
#
# Preview:
#   bash scripts/setup_nvidia_cuda_ubuntu22.sh
#
# Install recommended desktop/workstation driver + CUDA Toolkit 12.4:
#   APPLY=1 bash scripts/setup_nvidia_cuda_ubuntu22.sh
#
# Install server/compute driver recommended by ubuntu-drivers:
#   APPLY=1 DRIVER_MODE=server bash scripts/setup_nvidia_cuda_ubuntu22.sh
#
# Install a specific Ubuntu driver branch:
#   APPLY=1 DRIVER_BRANCH=550 bash scripts/setup_nvidia_cuda_ubuntu22.sh
#   APPLY=1 DRIVER_MODE=server DRIVER_BRANCH=550-server bash scripts/setup_nvidia_cuda_ubuntu22.sh
#
# Install latest CUDA Toolkit from NVIDIA repo instead of CUDA 12.4:
#   APPLY=1 CUDA_PACKAGE=cuda-toolkit bash scripts/setup_nvidia_cuda_ubuntu22.sh
#
# Install CUDA only or driver only:
#   APPLY=1 INSTALL_DRIVER=0 bash scripts/setup_nvidia_cuda_ubuntu22.sh
#   APPLY=1 INSTALL_CUDA=0 bash scripts/setup_nvidia_cuda_ubuntu22.sh

APPLY="${APPLY:-0}"
INSTALL_DRIVER="${INSTALL_DRIVER:-1}"
INSTALL_CUDA="${INSTALL_CUDA:-1}"
DRIVER_MODE="${DRIVER_MODE:-desktop}"   # desktop | server | cuda-repo
DRIVER_BRANCH="${DRIVER_BRANCH:-}"      # e.g. 550, 550-server, 580, 580-open
CUDA_PACKAGE="${CUDA_PACKAGE:-cuda-toolkit-12-4}"
SET_CUDA_ENV="${SET_CUDA_ENV:-1}"
REBOOT="${REBOOT:-ask}"                 # ask | now | no

CUDA_DISTRO="${CUDA_DISTRO:-ubuntu2204}"
CUDA_ARCH="${CUDA_ARCH:-x86_64}"
CUDA_REPO_URL="https://developer.download.nvidia.com/compute/cuda/repos/${CUDA_DISTRO}/${CUDA_ARCH}"

log() {
  printf '\n\033[1;34m[nvidia-cuda-setup]\033[0m %s\n' "$*"
}

warn() {
  printf '\n\033[1;33m[nvidia-cuda-setup warning]\033[0m %s\n' "$*" >&2
}

die() {
  printf '\n\033[1;31m[nvidia-cuda-setup error]\033[0m %s\n' "$*" >&2
  exit 1
}

run() {
  if [[ "$APPLY" == "1" ]]; then
    "$@"
  else
    printf 'DRY-RUN:'
    printf ' %q' "$@"
    printf '\n'
  fi
}

run_bash() {
  local cmd="$1"
  if [[ "$APPLY" == "1" ]]; then
    bash -lc "$cmd"
  else
    printf 'DRY-RUN: bash -lc %q\n' "$cmd"
  fi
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

require_apply_confirmation() {
  if [[ "$APPLY" != "1" ]]; then
    cat <<EOF

This was a dry run. To actually install NVIDIA driver/CUDA, run:

  APPLY=1 bash scripts/setup_nvidia_cuda_ubuntu22.sh

Common variants:

  APPLY=1 DRIVER_MODE=server bash scripts/setup_nvidia_cuda_ubuntu22.sh
  APPLY=1 CUDA_PACKAGE=cuda-toolkit bash scripts/setup_nvidia_cuda_ubuntu22.sh

EOF
    return
  fi

  sudo -v
}

print_system_info() {
  log "System information"
  hostnamectl || true

  log "NVIDIA PCI devices"
  if command -v lspci >/dev/null 2>&1; then
    lspci | grep -i nvidia || warn "No NVIDIA PCI device found via lspci."
  else
    warn "lspci not found yet."
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then
    log "Existing NVIDIA driver"
    nvidia-smi || true
  else
    warn "nvidia-smi not found; driver is probably not installed or not loaded."
  fi

  if command -v mokutil >/dev/null 2>&1; then
    log "Secure Boot status"
    mokutil --sb-state || true
    warn "If Secure Boot is enabled, Ubuntu may ask you to enroll a MOK key during driver installation."
  fi
}

install_base_packages() {
  log "Installing base packages"
  run sudo apt-get update
  run sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    ca-certificates \
    curl \
    wget \
    gnupg \
    lsb-release \
    pciutils \
    ubuntu-drivers-common \
    build-essential \
    dkms \
    linux-headers-"$(uname -r)"
}

show_available_drivers() {
  log "Available Ubuntu NVIDIA drivers"
  if [[ "$DRIVER_MODE" == "server" ]]; then
    run sudo ubuntu-drivers list --gpgpu
  else
    run sudo ubuntu-drivers list
  fi
}

install_driver() {
  [[ "$INSTALL_DRIVER" == "1" ]] || {
    log "Skipping driver installation"
    return
  }

  show_available_drivers
  log "Installing NVIDIA driver; mode=$DRIVER_MODE branch=${DRIVER_BRANCH:-auto}"

  case "$DRIVER_MODE" in
    desktop)
      if [[ -n "$DRIVER_BRANCH" ]]; then
        run sudo ubuntu-drivers install "nvidia:${DRIVER_BRANCH}"
      else
        run sudo ubuntu-drivers install
      fi
      ;;
    server)
      if [[ -n "$DRIVER_BRANCH" ]]; then
        run sudo ubuntu-drivers install --gpgpu "nvidia:${DRIVER_BRANCH}"
      else
        run sudo ubuntu-drivers install --gpgpu
      fi
      ;;
    cuda-repo)
      if [[ -n "$DRIVER_BRANCH" ]]; then
        run sudo apt-get install -y "cuda-drivers-${DRIVER_BRANCH}"
      else
        run sudo apt-get install -y cuda-drivers
      fi
      ;;
    *)
      die "Unknown DRIVER_MODE=$DRIVER_MODE. Use desktop, server, or cuda-repo."
      ;;
  esac
}

install_cuda_keyring() {
  log "Enabling NVIDIA CUDA APT repository: ${CUDA_DISTRO}/${CUDA_ARCH}"

  local tmp_dir="/tmp/nvidia-cuda-keyring.$$"
  run mkdir -p "$tmp_dir"
  run wget -O "$tmp_dir/cuda-keyring_1.1-1_all.deb" \
    "${CUDA_REPO_URL}/cuda-keyring_1.1-1_all.deb"
  run sudo dpkg -i "$tmp_dir/cuda-keyring_1.1-1_all.deb"
  run rm -rf "$tmp_dir"
  run sudo apt-get update
}

install_cuda() {
  [[ "$INSTALL_CUDA" == "1" ]] || {
    log "Skipping CUDA Toolkit installation"
    return
  }

  install_cuda_keyring
  log "Installing CUDA package: $CUDA_PACKAGE"
  run sudo DEBIAN_FRONTEND=noninteractive apt-get install -y "$CUDA_PACKAGE"
}

write_cuda_env() {
  [[ "$SET_CUDA_ENV" == "1" ]] || {
    log "Skipping CUDA environment file"
    return
  }

  log "Writing /etc/profile.d/cuda.sh"
  run_bash "cat >/tmp/cuda.sh <<'EOF'
if [ -d /usr/local/cuda/bin ]; then
  export PATH=/usr/local/cuda/bin:\${PATH}
fi
if [ -d /usr/local/cuda/lib64 ]; then
  export LD_LIBRARY_PATH=/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}
fi
EOF
sudo mv /tmp/cuda.sh /etc/profile.d/cuda.sh
sudo chmod 0644 /etc/profile.d/cuda.sh"
}

verify_installation() {
  log "Verification commands"
  run_bash "command -v nvidia-smi >/dev/null && nvidia-smi || true"
  run_bash "command -v nvcc >/dev/null && nvcc --version || true"

  cat <<'EOF'

After reboot, verify with:

  nvidia-smi
  nvcc --version

For PyTorch/MJLab also verify inside your Python environment:

  python - <<'PY'
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')
print(torch.version.cuda)
PY

EOF
}

maybe_reboot() {
  [[ "$APPLY" == "1" ]] || return

  case "$REBOOT" in
    now)
      log "Rebooting now"
      sudo reboot
      ;;
    no)
      warn "Reboot skipped. NVIDIA driver usually will not load until reboot."
      ;;
    ask)
      printf '\nDriver/CUDA installation finished. Reboot now? [y/N] '
      read -r answer
      if [[ "$answer" =~ ^[Yy]$ ]]; then
        sudo reboot
      else
        warn "Reboot skipped. Please reboot before training."
      fi
      ;;
    *)
      die "Unknown REBOOT=$REBOOT. Use ask, now, or no."
      ;;
  esac
}

main() {
  require_ubuntu
  require_apply_confirmation
  print_system_info
  install_base_packages
  install_driver
  install_cuda
  write_cuda_env
  verify_installation
  maybe_reboot
}

main "$@"
