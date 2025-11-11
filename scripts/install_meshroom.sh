
#!/usr/bin/env bash
set -euo pipefail

# Simple Meshroom installer for Linux (x86_64). Adjust version as needed.
MESHROOM_VERSION="2019.2.0"
DL_URL="https://github.com/alicevision/meshroom/releases/download/v${MESHROOM_VERSION}/Meshroom-${MESHROOM_VERSION}-linux.tar.gz"

ROOT_DIR="${1:-$PWD/meshroom}"
mkdir -p "${ROOT_DIR}"
cd "${ROOT_DIR}"

echo "[*] Downloading Meshroom ${MESHROOM_VERSION}..."
wget -q --show-progress -N "${DL_URL}"

echo "[*] Extracting..."
tar xzf "Meshroom-${MESHROOM_VERSION}-linux.tar.gz"

BIN="${ROOT_DIR}/Meshroom-${MESHROOM_VERSION}/meshroom_photogrammetry"
echo "[*] Installed meshroom_photogrammetry at: ${BIN}"
echo "Add to your PATH or call it directly."
