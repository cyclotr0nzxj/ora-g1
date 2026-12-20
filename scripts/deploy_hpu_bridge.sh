#!/usr/bin/env bash
set -euo pipefail

# Sync g1_ora/hpu_bridge/ and g1_ora/config/g1_station.json to Galbot G1 HPU,
# check for conflicting camera server processes, and print the --readonly launch command.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HPU_HOST="hpu"
REMOTE_DIR='~/ora_g1_bridge'
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HPU_HOST="$2"
      shift 2
      ;;
    --dest)
      REMOTE_DIR="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--host hpu] [--dest '~/ora_g1_bridge'] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

BRIDGE_SRC="${REPO_ROOT}/g1_ora/hpu_bridge"
CONFIG_SRC="${REPO_ROOT}/g1_ora/config/g1_station.json"

if [[ ! -d "${BRIDGE_SRC}" ]]; then
  echo "ERROR: missing ${BRIDGE_SRC}" >&2
  exit 1
fi
if [[ ! -f "${CONFIG_SRC}" ]]; then
  echo "ERROR: missing ${CONFIG_SRC}" >&2
  exit 1
fi

echo "==> Target: ${HPU_HOST}:${REMOTE_DIR}"
echo "==> Source: ${BRIDGE_SRC}"
echo "==> Config: ${CONFIG_SRC}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] Would create ${REMOTE_DIR}/g1_ora/hpu_bridge and ${REMOTE_DIR}/g1_ora/config on ${HPU_HOST}"
  echo "[dry-run] Would sync g1_ora/hpu_bridge/ and g1_ora/config/g1_station.json"
  echo "[dry-run] Would check for /home/galbot/galbot-camera-shots/robot_server.py on ${HPU_HOST}"
else
  ssh "${HPU_HOST}" "mkdir -p ${REMOTE_DIR}/g1_ora/hpu_bridge ${REMOTE_DIR}/g1_ora/config && touch ${REMOTE_DIR}/g1_ora/__init__.py"

  if command -v rsync >/dev/null 2>&1; then
    rsync -avz --delete --exclude '__pycache__' --exclude '*.pyc' \
      "${BRIDGE_SRC}/" "${HPU_HOST}:${REMOTE_DIR}/g1_ora/hpu_bridge/"
    rsync -avz "${CONFIG_SRC}" "${HPU_HOST}:${REMOTE_DIR}/g1_ora/config/g1_station.json"
  else
    scp -r "${BRIDGE_SRC}/." "${HPU_HOST}:${REMOTE_DIR}/g1_ora/hpu_bridge/"
    scp "${CONFIG_SRC}" "${HPU_HOST}:${REMOTE_DIR}/g1_ora/config/g1_station.json"
  fi

  echo "==> Checking for conflicting camera processes on ${HPU_HOST}..."
  if ssh "${HPU_HOST}" "pgrep -af '/home/galbot/galbot-camera-shots/robot_server.py' || true" | grep -q "robot_server.py"; then
    echo "WARNING: /home/galbot/galbot-camera-shots/robot_server.py is running on ${HPU_HOST}."
    echo "         Stop it before starting HPU Bridge to avoid camera/CPU contention:"
    echo "         ssh ${HPU_HOST} \"pkill -f '/home/galbot/galbot-camera-shots/robot_server.py'\""
  else
    echo "OK: no conflicting robot_server.py process detected."
  fi
fi

cat <<EOF

==> Exact --readonly launch command on ${HPU_HOST}:
ssh ${HPU_HOST} 'cd ${REMOTE_DIR} && LD_LIBRARY_PATH=/data/galbot/lib:\${LD_LIBRARY_PATH:-} PYTHONPATH=${REMOTE_DIR}:/data/galbot/lib:\${PYTHONPATH:-} python3 -m g1_ora.hpu_bridge.bridge_server --host 192.168.1.88 --port 8780 --readonly --track track2 --config ${REMOTE_DIR}/g1_ora/config/g1_station.json'
EOF
