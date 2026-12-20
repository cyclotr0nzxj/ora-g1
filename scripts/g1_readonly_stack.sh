#!/usr/bin/env bash
# Manage the detached, session-independent Galbot G1 strictly --readonly live stack:
#   1. HPU readonly bridge  (192.168.1.88:8780)
#   2. Local galbot_g1站    (ws://127.0.0.1:8790, Viser :8791, idle_preview_hz=10.0)
#   3. Local Playground UI  (http://127.0.0.1:8770)
#
# Usage: bash scripts/g1_readonly_stack.sh {start|stop|status|restart}

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ORA_ROOT="${REPO_ROOT}/Ora"
PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"

HPU_HOST="192.168.1.88"
HPU_PORT="8780"
HPU_SSH="hpu"

STATION_HOST="127.0.0.1"
STATION_PORT="8790"
VIEW_PORT="8791"
IDLE_PREVIEW_HZ="10.0"

UI_HOST="127.0.0.1"
UI_PORT="8770"

STATION_LOG="/tmp/ora_g1_station.log"
STATION_PID="/tmp/ora_g1_station.pid"
UI_LOG="/tmp/ora_playground_ui.log"
UI_PID="/tmp/ora_playground_ui.pid"
HPU_LOG="/tmp/ora_hpu_bridge.log"
HPU_PID="/tmp/ora_hpu_bridge.pid"

tcp_open() {
  python3 -c "import socket, sys; s=socket.create_connection((sys.argv[1], int(sys.argv[2])), 1.0); s.close()" "$1" "$2" >/dev/null 2>&1
}

http_ok() {
  python3 -c "import urllib.request, sys; r=urllib.request.urlopen(sys.argv[1], timeout=1.5); sys.exit(0 if r.status == 200 else 1)" "$1" >/dev/null 2>&1
}

wait_tcp() {
  local host="$1" port="$2" timeout_s="$3" label="$4"
  local i=0
  local max_tries=$((timeout_s * 2))
  while [ "$i" -lt "$max_tries" ]; do
    if tcp_open "$host" "$port"; then
      return 0
    fi
    sleep 0.5
    i=$((i + 1))
  done
  echo "[ERROR] Timed out waiting for ${label} at ${host}:${port} (${timeout_s}s)" >&2
  return 1
}

wait_http() {
  local url="$1" timeout_s="$2" label="$3"
  local i=0
  local max_tries=$((timeout_s * 2))
  while [ "$i" -lt "$max_tries" ]; do
    if http_ok "$url"; then
      return 0
    fi
    sleep 0.5
    i=$((i + 1))
  done
  echo "[ERROR] Timed out waiting for ${label} at ${url} (${timeout_s}s)" >&2
  return 1
}

start_hpu_bridge() {
  if tcp_open "$HPU_HOST" "$HPU_PORT"; then
    echo "[ok] HPU readonly bridge already listening on ${HPU_HOST}:${HPU_PORT}"
    return 0
  fi
  echo "[start] Launching detached HPU readonly bridge on ${HPU_HOST}:${HPU_PORT}..."
  ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$HPU_SSH" \
    "cd ~/ora_g1_bridge && nohup env LD_LIBRARY_PATH=/data/galbot/lib:\${LD_LIBRARY_PATH:-} PYTHONPATH=~/ora_g1_bridge:/data/galbot/lib:\${PYTHONPATH:-} python3 -u -m g1_ora.hpu_bridge.bridge_server --host ${HPU_HOST} --port ${HPU_PORT} --readonly --track track2 --config ~/ora_g1_bridge/g1_ora/config/g1_station.json >${HPU_LOG} 2>&1 </dev/null & echo \$! >${HPU_PID}"
  wait_tcp "$HPU_HOST" "$HPU_PORT" 15 "HPU bridge"
  echo "[ok] HPU readonly bridge ready at tcp://${HPU_HOST}:${HPU_PORT}"
}

start_station() {
  if tcp_open "$STATION_HOST" "$STATION_PORT"; then
    echo "[ok] Local galbot_g1 station already listening on ${STATION_HOST}:${STATION_PORT}"
    return 0
  fi
  echo "[start] Launching detached galbot_g1 readonly station on ws://${STATION_HOST}:${STATION_PORT} (idle_preview_hz=${IDLE_PREVIEW_HZ})..."
  setsid -f env \
    MUJOCO_GL=egl \
    PYTHONPATH="${ORA_ROOT}:${REPO_ROOT}" \
    "$PYTHON_BIN" "${REPO_ROOT}/scripts/run_g1_station.py" \
    --station-adapter galbot_g1 \
    --hpu-url "tcp://${HPU_HOST}:${HPU_PORT}" \
    --readonly \
    --host "$STATION_HOST" \
    --port "$STATION_PORT" \
    --view-port "$VIEW_PORT" \
    --idle-preview-hz "$IDLE_PREVIEW_HZ" \
    >"$STATION_LOG" 2>&1 </dev/null
  wait_tcp "$STATION_HOST" "$STATION_PORT" 25 "galbot_g1 station"
  local pid
  pid="$(pgrep -fn '[s]cripts/run_g1_station\.py' || true)"
  [ -n "$pid" ] && echo "$pid" >"$STATION_PID" || true
  echo "[ok] Local galbot_g1 station ready (Viser :${VIEW_PORT}, log: ${STATION_LOG})"
}

start_ui() {
  if http_ok "http://${UI_HOST}:${UI_PORT}/"; then
    echo "[ok] Playground UI already serving http://${UI_HOST}:${UI_PORT}/"
    return 0
  fi
  echo "[start] Launching detached Playground UI on http://${UI_HOST}:${UI_PORT}/..."
  setsid -f bash "${REPO_ROOT}/scripts/run_companion_playground.sh" \
    --host "$UI_HOST" \
    --port "$UI_PORT" \
    --station "ws://${STATION_HOST}:${STATION_PORT}" \
    --view-port "$VIEW_PORT" \
    --task tabletop_pick_place \
    >"$UI_LOG" 2>&1 </dev/null
  wait_http "http://${UI_HOST}:${UI_PORT}/" 15 "Playground UI"
  local pid
  pid="$(pgrep -fn '[o]ra/playground/server\.py' || true)"
  [ -n "$pid" ] && echo "$pid" >"$UI_PID" || true
  echo "[ok] Playground UI ready at http://${UI_HOST}:${UI_PORT}/ (log: ${UI_LOG})"
}

stop_all() {
  echo "[stop] Stopping Playground UI..."
  pkill -f '[o]ra/playground/server\.py' 2>/dev/null || true
  pkill -f '[r]un_companion_playground\.sh' 2>/dev/null || true
  rm -f "$UI_PID"

  echo "[stop] Stopping local galbot_g1 station..."
  pkill -f '[s]cripts/run_g1_station\.py' 2>/dev/null || true
  rm -f "$STATION_PID"

  echo "[stop] Stopping HPU readonly bridge..."
  ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$HPU_SSH" \
    "pkill -f '[g]1_ora.hpu_bridge.bridge_server' || true; rm -f ${HPU_PID}" 2>/dev/null || true
  sleep 0.5
  echo "[ok] Stack stopped."
}

print_status() {
  local hpu_pid hpu_state st_pid st_state ui_pid ui_state
  hpu_pid="$(ssh -n -o BatchMode=yes -o ConnectTimeout=3 "$HPU_SSH" "pgrep -f '[g]1_ora.hpu_bridge.bridge_server' | head -n 1" 2>/dev/null || true)"
  if tcp_open "$HPU_HOST" "$HPU_PORT"; then
    hpu_state="UP (pid=${hpu_pid:-?}, tcp://${HPU_HOST}:${HPU_PORT})"
  else
    hpu_state="DOWN"
  fi

  st_pid="$(pgrep -f '[s]cripts/run_g1_station\.py' | head -n 1 || true)"
  if tcp_open "$STATION_HOST" "$STATION_PORT"; then
    st_state="UP (pid=${st_pid:-?}, ws://${STATION_HOST}:${STATION_PORT}, viser=:${VIEW_PORT})"
  else
    st_state="DOWN"
  fi

  ui_pid="$(pgrep -f '[o]ra/playground/server\.py' | head -n 1 || true)"
  if http_ok "http://${UI_HOST}:${UI_PORT}/"; then
    ui_state="UP (pid=${ui_pid:-?}, http://${UI_HOST}:${UI_PORT}/)"
  else
    ui_state="DOWN"
  fi

  echo "HPU bridge (readonly): ${hpu_state}"
  echo "galbot_g1 station    : ${st_state}"
  echo "Playground UI        : ${ui_state}"
}

cmd="${1:-status}"
case "$cmd" in
  start)
    start_hpu_bridge
    start_station
    start_ui
    echo ""
    print_status
    ;;
  stop)
    stop_all
    ;;
  restart)
    stop_all
    start_hpu_bridge
    start_station
    start_ui
    echo ""
    print_status
    ;;
  reset-ui)
    echo "[reset-ui] Restarting Playground UI only to clear stale 45s tab leases..."
    pkill -f '[o]ra/playground/server\.py' 2>/dev/null || true
    pkill -f '[r]un_companion_playground\.sh' 2>/dev/null || true
    rm -f "$UI_PID"
    sleep 0.3
    start_ui
    echo ""
    print_status
    ;;
  status)
    print_status
    ;;
  *)
    echo "Usage: $0 {start|stop|status|restart|reset-ui}" >&2
    exit 2
    ;;
esac
