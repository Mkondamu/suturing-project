#!/usr/bin/env bash
# =============================================================================
# setup.sh - AMBF 3.0 + Surgical Robotics Challenge (SRC) on Ubuntu 24.04 / ROS 2 Jazzy
#
# Assembled from the commands that worked on Manjunath's laptop (2026-10-15).
# NOT yet tested from start to finish on a clean machine: do that before using
# it as midterm evidence (check 1 in the proposal).
#
# Sources followed:
#   - AMBF wiki "Installing AMBF"      https://github.com/WPI-AIM/ambf/wiki/Installing-AMBF
#   - SRC README + scripts/README.md   https://github.com/surgical-robotics-ai/surgical_robotics_challenge
#
# Usage:   bash setup.sh
# Override locations (optional):
#   AMBF_WS=~/ros_ambf_ws SRC_DIR=~/surgical_robotics_challenge VENV_DIR=~/venv_src bash setup.sh
# =============================================================================

# -e: stop at the first failing command. -u: error on unset variables.
# -o pipefail: a pipeline fails if any command in it fails.
set -euo pipefail

ROS_DISTRO_NAME="jazzy"
AMBF_WS="${AMBF_WS:-$HOME/ros_ambf_ws}"
SRC_DIR="${SRC_DIR:-$HOME/surgical_robotics_challenge}"
VENV_DIR="${VENV_DIR:-$HOME/venv_src}"

say() { printf '\n==> %s\n' "$*"; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# ROS and venv setup scripts read variables that may be unset, which would trip
# "set -u". These helpers turn that check off just while sourcing.
source_ros() { set +u; source "/opt/ros/${ROS_DISTRO_NAME}/setup.bash"; set -u; }

# -----------------------------------------------------------------------------
say "0/6 Pre-flight checks"
# -----------------------------------------------------------------------------
. /etc/os-release
[[ "${VERSION_ID}" == "24.04" ]] || fail "Ubuntu 24.04 expected, found ${VERSION_ID}"
[[ -f "/opt/ros/${ROS_DISTRO_NAME}/setup.bash" ]] || fail "ROS 2 ${ROS_DISTRO_NAME} not found in /opt/ros. Install it first: https://docs.ros.org/en/jazzy/Installation.html"
command -v colcon >/dev/null || fail "colcon not found. Try: sudo apt install ros-dev-tools"
command -v git >/dev/null || fail "git not found. Try: sudo apt install git"
# Conda changes which Python and libraries the build sees; refuse to run inside it.
[[ -z "${CONDA_DEFAULT_ENV:-}" ]] || fail "A conda env is active (${CONDA_DEFAULT_ENV}). Run 'conda deactivate' and retry."

# -----------------------------------------------------------------------------
say "1/6 System libraries (AMBF wiki Step 1) + python3-venv"
# -----------------------------------------------------------------------------
sudo apt update
sudo apt install -y libasound2-dev libgl1-mesa-dev xorg-dev python3-venv

# -----------------------------------------------------------------------------
say "2/6 Clone AMBF (branch ambf-3.0) into ${AMBF_WS}/src"
# -----------------------------------------------------------------------------
mkdir -p "${AMBF_WS}/src"
if [[ ! -d "${AMBF_WS}/src/ambf/.git" ]]; then
  git clone -b ambf-3.0 https://github.com/WPI-AIM/ambf.git "${AMBF_WS}/src/ambf"
else
  echo "AMBF already cloned, skipping."
fi
# The repo has submodules (ambf_addon, urdf_2_ambf). Not in the wiki, but harmless.
git -C "${AMBF_WS}/src/ambf" submodule update --init --recursive

# -----------------------------------------------------------------------------
say "3/6 Build AMBF with colcon (takes about a minute on a 24-core machine)"
# -----------------------------------------------------------------------------
source_ros
# colcon must run from the workspace root; it creates build/ install/ log/ there.
( cd "${AMBF_WS}" && colcon build )
# 'ros2 pkg list' will NOT list the AMBF package itself (it is a catkin-style
# package with no ament index entry). The simulator is still installed:
[[ -x "${AMBF_WS}/install/AMBF/bin/ambf_simulator" ]] || fail "ambf_simulator was not built. See ${AMBF_WS}/log/latest_build"

# -----------------------------------------------------------------------------
say "4/6 Clone Surgical Robotics Challenge into ${SRC_DIR}"
# -----------------------------------------------------------------------------
if [[ ! -d "${SRC_DIR}/.git" ]]; then
  git clone https://github.com/surgical-robotics-ai/surgical_robotics_challenge.git "${SRC_DIR}"
else
  echo "SRC already cloned, skipping."
fi

# -----------------------------------------------------------------------------
say "5/6 Python venv + SRC package (editable install)"
# -----------------------------------------------------------------------------
# --system-site-packages lets the venv see apt-installed packages (ROS Python
# deps). It must use the system Python 3.12 that ROS Jazzy uses, not conda's.
python3 -m venv "${VENV_DIR}" --system-site-packages
# PYTHONNOUSERSITE=1 keeps packages in ~/.local (for example a different PyTorch)
# out of this venv. No 'activate' needed: call the venv's python directly.
( cd "${SRC_DIR}/scripts" && PYTHONNOUSERSITE=1 "${VENV_DIR}/bin/python" -m pip install -e . )

# -----------------------------------------------------------------------------
say "6/6 Shell shortcuts (loadambf / loadsrc)"
# -----------------------------------------------------------------------------
# Appends once to the rc file of each shell that is installed. Re-running is safe.
add_alias() {  # $1 = rc file, $2 = ext (zsh|bash)
  local rc="$1" ext="$2"
  [[ -f "$rc" ]] || return 0
  if ! grep -q "alias loadambf=" "$rc"; then
    echo "alias loadambf='source /opt/ros/${ROS_DISTRO_NAME}/setup.${ext} && source ${AMBF_WS}/install/setup.${ext}'" >> "$rc"
  fi
  if ! grep -q "alias loadsrc=" "$rc"; then
    echo "alias loadsrc='source /opt/ros/${ROS_DISTRO_NAME}/setup.${ext} && source ${AMBF_WS}/install/setup.${ext} && source ${VENV_DIR}/bin/activate && export PYTHONNOUSERSITE=1'" >> "$rc"
  fi
  echo "Aliases ensured in $rc"
}
add_alias "$HOME/.zshrc" zsh
add_alias "$HOME/.bashrc" bash

# -----------------------------------------------------------------------------
say "Verification"
# -----------------------------------------------------------------------------
set +u; source "${AMBF_WS}/install/setup.bash"; set -u
missing="$(ldd "${AMBF_WS}/install/AMBF/bin/ambf_simulator" | grep 'not found' || true)"
[[ -z "${missing}" ]] || fail "Missing shared libraries:"$'\n'"${missing}"
echo "ambf_simulator: all shared libraries found"
PYTHONNOUSERSITE=1 "${VENV_DIR}/bin/python" -c "import rclpy, surgical_robotics_challenge; print('python: rclpy and surgical_robotics_challenge import OK')"

cat <<EOF

Done. Open a NEW terminal, then:

  Terminal 1 (simulator):
    loadambf
    cd ${SRC_DIR}
    ./run_env_3D_MED_STRAIGHT_LND_420006.sh

  Terminal 2 (arm control GUI):
    loadsrc
    cd ${SRC_DIR}/scripts/surgical_robotics_challenge/examples
    python3 gui_based_control.py

Tip: if the arms are out of view, set the 'ecm j2' slider to its minimum.
EOF
