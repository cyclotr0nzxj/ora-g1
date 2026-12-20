#!/usr/bin/env bash
# Launch the Ora Playground Web UI (:8770) on the Companion PC (CPU-only),
# wired to remote Google Colab Policy Server and Voice Worker (:8779) URLs
# (plus optional local Galbot G1 station adapter WebSocket).
#
# Verified upstream entrypoint & flags:
#   Ora/ora/playground/server.py
#     --host 127.0.0.1 --port 8770
#     --model <ws(s)://...> [--model-headers <file.json>]
#     --voice <ws(s)://...>
#     [--station <ws://127.0.0.1:8790>] [--view-port <8791>]
#     [--task <name>] [--diagnostics <file.jsonl>]
#     [--whisper-cli <path>] [--whisper-model <path>]
#
# Examples:
#   # Connect to Google Colab cloudflared quick tunnels (https:// is auto-converted to wss://):
#   ./scripts/run_companion_playground.sh \
#     --model wss://<policy-tunnel>.trycloudflare.com \
#     --voice wss://<voice-tunnel>.trycloudflare.com
#
#   # Connect to local SSH-forwarded ports + local G1 station server:
#   ./scripts/run_companion_playground.sh \
#     --model ws://127.0.0.1:18371 \
#     --voice ws://127.0.0.1:8779 \
#     --station ws://127.0.0.1:8790
#
#   # Local UI smoke test (no remote model/voice):
#   ./scripts/run_companion_playground.sh --port 8770
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORKSPACE_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
ORA_DIR=${ORA_DIR:-$WORKSPACE_ROOT/Ora}
PYTHON_BIN=${COMPANION_PYTHON:-$WORKSPACE_ROOT/.venv/bin/python}

HOST=${PLAYGROUND_HOST:-127.0.0.1}
PORT=${PLAYGROUND_PORT:-8770}
MODELS=()
STATIONS=()
VIEW_PORTS=()
DIAGNOSTICS=()
EXTRA_ARGS=()
MODEL_HEADERS=${ORA_MODEL_HEADERS:-}
VOICE=${ORA_VOICE_URL:-}
TASK=${ORA_TASK:-}
WHISPER_CLI=${YAM_WHISPER_CLI:-}
WHISPER_MODEL=${YAM_WHISPER_MODEL:-}

if [[ -n ${ORA_MODEL_URL:-} ]]; then
  MODELS+=("$ORA_MODEL_URL")
fi
if [[ -n ${ORA_STATION_URL:-} ]]; then
  STATIONS+=("$ORA_STATION_URL")
fi
if [[ -n ${ORA_VIEW_PORT:-} ]]; then
  VIEW_PORTS+=("$ORA_VIEW_PORT")
fi

usage() {
  cat <<'EOF'
Usage: scripts/run_companion_playground.sh [options] [-- extra server.py args]

Launch the Ora Playground Web UI on this CPU-only Companion PC and wire it
to remote Google Colab Policy Server and Voice Worker (:8779) URLs.

Options:
  --model URL            Remote Ora Policy Server WebSocket URL (ws:// or wss://;
                         https:// and http:// are normalized to wss:// and ws://).
                         Repeatable. Env: ORA_MODEL_URL
  --model-headers FILE   Optional JSON file of WebSocket handshake headers for --model.
                         Env: ORA_MODEL_HEADERS
  --voice URL            Remote Ora Voice Worker WebSocket URL (ws:// or wss://,
                         default port 8779 on Colab). Env: ORA_VOICE_URL
  --station URL          Local/remote station_server.py WebSocket URL (e.g. ws://127.0.0.1:8790).
                         Repeatable. Env: ORA_STATION_URL
  --view-port PORT       Loopback viser 3D view port paired with --station (e.g. 8791).
                         Repeatable. Env: ORA_VIEW_PORT
  --task NAME            Default task name for new UI sessions. Env: ORA_TASK
  --diagnostics FILE     Diagnostics JSONL file to tail in the UI. Repeatable.
  --host HOST            Bind address for Playground Web UI (default: 127.0.0.1).
                         Env: PLAYGROUND_HOST
  --port PORT            Bind port for Playground Web UI (default: 8770).
                         Env: PLAYGROUND_PORT
  --whisper-cli PATH     Optional local whisper.cpp whisper-cli fallback.
  --whisper-model PATH   Optional local ggml Whisper model fallback.
  --python PATH          Python interpreter (default: <workspace>/.venv/bin/python).
                         Env: COMPANION_PYTHON
  --ora-dir DIR          Path to amazon-far/Ora checkout (default: <workspace>/Ora).
                         Env: ORA_DIR
  -h, --help             Show this help message and exit.
EOF
}

normalize_ws_url() {
  local url=$1
  url=${url%/}
  case "$url" in
    https://*) printf 'wss://%s' "${url#https://}" ;;
    http://*)  printf 'ws://%s' "${url#http://}" ;;
    ws://*|wss://*) printf '%s' "$url" ;;
    *)
      echo "[error] expected ws://, wss://, http://, or https:// URL, got: $url" >&2
      exit 2
      ;;
  esac
}

require_arg() {
  if (($# < 2)) || [[ -z ${2:-} ]]; then
    echo "[error] option $1 requires a value" >&2
    exit 2
  fi
}

while (($#)); do
  case $1 in
    --model)         require_arg "$@"; MODELS+=("$2"); shift 2 ;;
    --model-headers) require_arg "$@"; MODEL_HEADERS=$2; shift 2 ;;
    --voice)         require_arg "$@"; VOICE=$2; shift 2 ;;
    --station)       require_arg "$@"; STATIONS+=("$2"); shift 2 ;;
    --view-port)     require_arg "$@"; VIEW_PORTS+=("$2"); shift 2 ;;
    --task)          require_arg "$@"; TASK=$2; shift 2 ;;
    --diagnostics)   require_arg "$@"; DIAGNOSTICS+=("$2"); shift 2 ;;
    --host)          require_arg "$@"; HOST=$2; shift 2 ;;
    --port)          require_arg "$@"; PORT=$2; shift 2 ;;
    --whisper-cli)   require_arg "$@"; WHISPER_CLI=$2; shift 2 ;;
    --whisper-model) require_arg "$@"; WHISPER_MODEL=$2; shift 2 ;;
    --python)        require_arg "$@"; PYTHON_BIN=$2; shift 2 ;;
    --ora-dir)       require_arg "$@"; ORA_DIR=$2; shift 2 ;;
    --)              shift; EXTRA_ARGS+=("$@"); break ;;
    -h|--help)       usage; exit 0 ;;
    *)
      echo "[error] unknown option: $1 (see --help)" >&2
      exit 2
      ;;
  esac
done

SERVER_PY="$ORA_DIR/ora/playground/server.py"
if [[ ! -f "$SERVER_PY" ]]; then
  echo "[error] Ora Playground server not found at: $SERVER_PY" >&2
  exit 1
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[error] Companion Python not executable: $PYTHON_BIN" >&2
  echo "        Run uv venv setup in $WORKSPACE_ROOT/.venv or pass --python PATH." >&2
  exit 1
fi

if ((${#MODELS[@]} == 0)); then
  if ((${#STATIONS[@]} > 0)); then
    PLACEHOLDER_MODEL=${ORA_PLACEHOLDER_MODEL_URL:-ws://127.0.0.1:18371}
    MODELS+=("$PLACEHOLDER_MODEL")
    echo "[info] No --model URL set with --station; using offline placeholder ($PLACEHOLDER_MODEL) so Playground UI mounts the station cameras and 3D view immediately. Pass --model wss://<colab-policy-tunnel> when Colab is ready." >&2
  else
    echo "[info] Starting Playground Web UI without --model (UI-only / local smoke-test mode)." >&2
  fi
fi

ARGS=(--host "$HOST" --port "$PORT")

for m in "${MODELS[@]}"; do
  norm=$(normalize_ws_url "$m")
  ARGS+=(--model "$norm")
done

if [[ -n "$MODEL_HEADERS" ]]; then
  ARGS+=(--model-headers "$MODEL_HEADERS")
fi

if [[ -n "$VOICE" ]]; then
  norm_voice=$(normalize_ws_url "$VOICE")
  ARGS+=(--voice "$norm_voice")
fi

for s in "${STATIONS[@]}"; do
  norm_st=$(normalize_ws_url "$s")
  ARGS+=(--station "$norm_st")
done

for vp in "${VIEW_PORTS[@]}"; do
  ARGS+=(--view-port "$vp")
done

if [[ -n "$TASK" ]]; then
  ARGS+=(--task "$TASK")
fi

for d in "${DIAGNOSTICS[@]}"; do
  ARGS+=(--diagnostics "$d")
done

if [[ -n "$WHISPER_CLI" ]]; then
  ARGS+=(--whisper-cli "$WHISPER_CLI")
fi

if [[ -n "$WHISPER_MODEL" ]]; then
  ARGS+=(--whisper-model "$WHISPER_MODEL")
fi

if ((${#EXTRA_ARGS[@]})); then
  ARGS+=("${EXTRA_ARGS[@]}")
fi

if [[ -z "$VOICE" ]]; then
  echo "[info] No --voice URL set (pass --voice wss://<colab-voice-tunnel> for Colab faster-whisper + Kokoro)." >&2
fi

echo "[info] Launching Ora Playground Web UI: http://${HOST}:${PORT}" >&2
echo "[info] Python: $PYTHON_BIN" >&2
echo "[info] Server: $SERVER_PY ${ARGS[*]}" >&2

export PYTHONUNBUFFERED=1
export PYTHONPATH="$ORA_DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON_BIN" "$SERVER_PY" "${ARGS[@]}"
