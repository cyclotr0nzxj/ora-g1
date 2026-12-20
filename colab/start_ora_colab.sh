#!/usr/bin/env bash
# Launch amazon-far/Ora Policy Server (--preset real, SGLang) and official English
# Voice Worker (envs/voice, faster-whisper + Kokoro-82M, :8779) on Google Colab
# (A100 40/80GB BF16 preferred, L4 24GB FP8 fallback; aborts on T4 / <22 GB VRAM)
# and expose both HTTP/WebSocket services to the Galbot G1 Companion PC.
#
# Grounded in amazon-far/Ora source:
#   - Setup (model + SGLang, no sim assets):
#       scripts/playground_setup.sh --server-only --sglang --precision bf16|fp8 [--skip-drafter]
#   - Setup (envs/voice only, avoiding SIM=1 asset downloads):
#       uv sync --project envs/voice --python 3.12 --frozen --no-dev
#   - Policy Server (:18371, HTTP /health + MsgPack v6 WebSocket via omni_yam.front):
#       scripts/playground.sh --preset real --engine sglang --precision bf16|fp8 \
#         --gpus 0 --stations 0 --no-prewarm --model-port 18371 --max-clients 1 \
#         --context <ctx> [--drafter none] -- --mem-fraction <f> --prefill-graph <mode>
#   - Voice Worker (:8779, WebSocket-only JSON + binary WAV/audio):
#       envs/voice/.venv/bin/python ora/playground/voice_worker.py \
#         --host 127.0.0.1 --port 8779 --device cuda|cpu --language en
set -euo pipefail

# ---------------------------------------------------------------------------
# Configurable defaults (override via env vars or CLI flags)
# ---------------------------------------------------------------------------
ORA_REPO_URL=${ORA_REPO_URL:-https://github.com/amazon-far/Ora.git}
ORA_BRANCH=${ORA_BRANCH:-main}
ORA_DIR=${ORA_DIR:-/content/Ora}
DRIVE_CACHE_DIR=${DRIVE_CACHE_DIR:-}
MODELS_DIR_LOCAL=${MODELS_DIR_LOCAL:-}

PREFIX=${ORA_PREFIX:-ora-g1}
MODEL_PORT=${ORA_MODEL_PORT:-18371}
VOICE_PORT=${ORA_VOICE_PORT:-8779}
MAX_CLIENTS=${ORA_MAX_CLIENTS:-1}

# Overrides ("auto" = auto-detect from nvidia-smi)
PRECISION_OVERRIDE=${ORA_PRECISION:-auto}       # auto | bf16 | fp8
DRAFTER_OVERRIDE=${ORA_DRAFTER:-auto}           # auto | enabled | none
CONTEXT_OVERRIDE=${ORA_CONTEXT:-auto}           # auto | integer (e.g. 16384, 65536, 131072)
MEM_FRACTION_OVERRIDE=${ORA_MEM_FRACTION:-auto} # auto | float (e.g. 0.68, 0.72)
PREFILL_GRAPH_OVERRIDE=${ORA_PREFILL_GRAPH:-auto} # auto | breakable | off
ATTN_BACKEND_OVERRIDE=${ORA_ATTENTION_BACKEND:-auto} # auto | fa3 | flashinfer | triton

ENABLE_VOICE=${ORA_ENABLE_VOICE:-1}             # 1 | 0
VOICE_EXPLICIT=0
LOW_LATENCY=${ORA_LOW_LATENCY:-0}               # 1 = default --drafter none --no-voice
VOICE_DEVICE=${ORA_VOICE_DEVICE:-cuda}          # cuda | cpu
VOICE_STT=${ORA_VOICE_STT:-large-v3-turbo}
VOICE_COMPUTE=${ORA_VOICE_COMPUTE:-int8_float16}
VOICE_LANGUAGE=${ORA_VOICE_LANGUAGE:-en}
VOICE_TTS=${ORA_VOICE_TTS:-kokoro}
VOICE_NAME=${ORA_VOICE_NAME:-af_heart}

TUNNEL_MODE=${ORA_TUNNEL:-cloudflared}          # cloudflared | ngrok | none
SKIP_CLONE=${ORA_SKIP_CLONE:-0}
SKIP_SETUP=${ORA_SKIP_SETUP:-0}
SETUP_ONLY=0
DETECT_ONLY=0
ACTION=start                                    # start | stop | status

usage() {
  cat <<'EOF'
Usage: colab/start_ora_colab.sh [options]

Auto-detect Colab GPU (A100 BF16 / L4 FP8 / abort <22 GB), optionally sync checkpoints
with Google Drive, install/start amazon-far/Ora Policy Server (--preset real) +
envs/voice (:8779), and open tunnels for the Galbot G1 Companion PC.

Actions:
  --start                  Full setup + launch + tunnel (default)
  --setup-only             Clone/setup Ora + voice + cache sync without starting servers
  --detect-gpu             Print detected GPU tier and resolved Ora flags, then exit
  --status                 Show running tmux sessions, local listeners, and tunnel URLs
  --stop                   Stop Ora tmux sessions (model + voice) and tunnel processes

Options:
  --ora-dir DIR            Ora checkout directory (default: /content/Ora)
  --drive-cache DIR        Google Drive cache root (e.g. /content/drive/MyDrive/ora_g1_cache)
                           Stores flat checkpoint copies + HF_HOME across Colab restarts.
  --precision MODE         auto | bf16 | fp8 (default: auto; A100->bf16, L4->fp8)
  --drafter MODE           auto | enabled | none (default: auto; A100->enabled, L4->none)
  --context N              Context length tokens (default: auto; A100-80G->131072,
                           A100-40G->65536, L4-24G->16384)
  --mem-fraction FLOAT     SGLang --mem-fraction (default: auto; A100->0.72, L4->0.68)
  --prefill-graph MODE     auto | breakable | off (default: auto; A100->breakable, L4->off)
  --attention-backend B    auto | fa3 | flashinfer | triton (default: auto)
  --max-clients N          SGLang --max-clients (default: 1)
  --model-port PORT        Policy Server loopback port (default: 18371)
  --voice-port PORT        Voice Worker loopback port (default: 8779)
  --voice-device DEV       cuda | cpu (default: cuda)
  --voice                  Force-enable envs/voice worker (overrides --low-latency)
  --no-voice               Disable envs/voice worker
  --low-latency            Low-latency action preset: defaults --drafter none and --no-voice
                           (saves ~36-40 ms per action turn even on A100; keeps text chat active)
  --tunnel MODE            cloudflared | ngrok | none (default: cloudflared)
  --prefix NAME            tmux session prefix (default: ora-g1)
  --skip-clone             Do not git clone/pull Ora (use existing --ora-dir)
  --skip-setup             Skip playground_setup.sh and envs/voice uv sync
  -h, --help               Show this help message and exit
EOF
}

require_arg() {
  if (($# < 2)) || [[ -z ${2:-} ]]; then
    echo "[error] option $1 requires a value" >&2
    exit 2
  fi
}

while (($#)); do
  case $1 in
    --start)             ACTION=start; shift ;;
    --stop)              ACTION=stop; shift ;;
    --status)            ACTION=status; shift ;;
    --setup-only)        SETUP_ONLY=1; shift ;;
    --detect-gpu)        DETECT_ONLY=1; shift ;;
    --ora-dir)           require_arg "$@"; ORA_DIR=$2; shift 2 ;;
    --drive-cache)       require_arg "$@"; DRIVE_CACHE_DIR=$2; shift 2 ;;
    --precision)         require_arg "$@"; PRECISION_OVERRIDE=$2; shift 2 ;;
    --drafter)           require_arg "$@"; DRAFTER_OVERRIDE=$2; shift 2 ;;
    --context)           require_arg "$@"; CONTEXT_OVERRIDE=$2; shift 2 ;;
    --mem-fraction)      require_arg "$@"; MEM_FRACTION_OVERRIDE=$2; shift 2 ;;
    --prefill-graph)     require_arg "$@"; PREFILL_GRAPH_OVERRIDE=$2; shift 2 ;;
    --attention-backend) require_arg "$@"; ATTN_BACKEND_OVERRIDE=$2; shift 2 ;;
    --max-clients)       require_arg "$@"; MAX_CLIENTS=$2; shift 2 ;;
    --model-port)        require_arg "$@"; MODEL_PORT=$2; shift 2 ;;
    --voice-port)        require_arg "$@"; VOICE_PORT=$2; shift 2 ;;
    --voice-device)      require_arg "$@"; VOICE_DEVICE=$2; shift 2 ;;
    --voice)             ENABLE_VOICE=1; VOICE_EXPLICIT=1; shift ;;
    --no-voice)          ENABLE_VOICE=0; VOICE_EXPLICIT=1; shift ;;
    --low-latency)       LOW_LATENCY=1; shift ;;
    --tunnel)            require_arg "$@"; TUNNEL_MODE=$2; shift 2 ;;
    --prefix)            require_arg "$@"; PREFIX=$2; shift 2 ;;
    --skip-clone)        SKIP_CLONE=1; shift ;;
    --skip-setup)        SKIP_SETUP=1; shift ;;
    -h|--help)           usage; exit 0 ;;
    *)
      echo "[error] unknown option: $1 (see --help)" >&2
      exit 2
      ;;
  esac
done

export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"

log()  { printf '[ora-colab] %s\n' "$*"; }
warn() { printf '[ora-colab][WARN] %s\n' "$*" >&2; }
die()  { printf '[ora-colab][ERROR] %s\n' "$*" >&2; exit 1; }

LOGS_DIR="${AGENT_UI_LOGS:-$ORA_DIR/logs}"

# ---------------------------------------------------------------------------
# Stop / Status actions
# ---------------------------------------------------------------------------
stop_services() {
  log "Stopping tunnels and Ora tmux sessions (prefix=$PREFIX)..."
  for sess in "${PREFIX}-tunnel-policy" "${PREFIX}-tunnel-voice" "${PREFIX}-voice"; do
    if command -v tmux >/dev/null 2>&1 && tmux has-session -t "$sess" 2>/dev/null; then
      tmux send-keys -t "$sess" C-c 2>/dev/null || true
      sleep 1
      tmux kill-session -t "$sess" 2>/dev/null || true
      log "Stopped tmux session: $sess"
    fi
  done
  if [[ -x "$ORA_DIR/scripts/playground.sh" ]]; then
    "$ORA_DIR/scripts/playground.sh" --stop --prefix "$PREFIX" || true
  fi
  log "Done."
}

extract_tunnel_url() {
  local logfile=$1
  [[ -f "$logfile" ]] || return 0
  grep -Eo 'https://[a-zA-Z0-9.-]+\.(trycloudflare\.com|ngrok-free\.app|ngrok-free\.dev|ngrok\.io)' "$logfile" | head -n 1 || true
}

show_status() {
  echo "=== tmux sessions (prefix=$PREFIX) ==="
  if command -v tmux >/dev/null 2>&1; then
    tmux ls -F '#S' 2>/dev/null | grep -E "^${PREFIX}-" || echo "(none)"
  else
    echo "(tmux not installed)"
  fi
  echo ""
  echo "=== Local health checks ==="
  if curl -fsS --max-time 2 "http://127.0.0.1:${MODEL_PORT}/health" >/dev/null 2>&1; then
    echo "Policy Server (127.0.0.1:${MODEL_PORT}/health): OK"
  else
    echo "Policy Server (127.0.0.1:${MODEL_PORT}/health): NOT READY"
  fi
  if grep -q "VOICE_READY" "$LOGS_DIR/${PREFIX}-voice.log" 2>/dev/null; then
    echo "Voice Worker  (127.0.0.1:${VOICE_PORT}): $(grep 'VOICE_READY' "$LOGS_DIR/${PREFIX}-voice.log" | tail -n 1)"
  else
    echo "Voice Worker  (127.0.0.1:${VOICE_PORT}): NOT READY / DISABLED"
  fi
  echo ""
  echo "=== Tunnel URLs ==="
  local p_url v_url
  p_url=$(extract_tunnel_url "$LOGS_DIR/${PREFIX}-tunnel-policy.log")
  v_url=$(extract_tunnel_url "$LOGS_DIR/${PREFIX}-tunnel-voice.log")
  echo "Policy tunnel: ${p_url:-<not running>}"
  echo "Voice tunnel:  ${v_url:-<not running>}"
}

if [[ "$ACTION" == "stop" ]]; then
  stop_services
  exit 0
fi

if [[ "$ACTION" == "status" ]]; then
  show_status
  exit 0
fi

# ---------------------------------------------------------------------------
# 1. GPU detection & profile selection (A100 BF16 / L4 FP8 / abort <22 GB)
# ---------------------------------------------------------------------------
detect_gpu_profile() {
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found. In Google Colab, switch Runtime -> Change runtime type -> A100 (preferred) or L4 GPU."

  local gpu_line driver_ver
  gpu_line=$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -n 1)
  driver_ver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | xargs)
  [[ -n "$gpu_line" ]] || die "nvidia-smi returned no GPU."

  IFS=',' read -r GPU_NAME GPU_VRAM_MIB GPU_CC <<<"$gpu_line"
  GPU_NAME=$(echo "$GPU_NAME" | xargs)
  GPU_VRAM_MIB=$(echo "$GPU_VRAM_MIB" | xargs)
  GPU_CC=$(echo "$GPU_CC" | xargs)
  GPU_VRAM_GB=$(awk -v m="$GPU_VRAM_MIB" 'BEGIN { printf "%.1f", m / 1024.0 }')

  log "Detected GPU: ${GPU_NAME} | VRAM: ${GPU_VRAM_MIB} MiB (${GPU_VRAM_GB} GiB) | Compute Cap: SM ${GPU_CC} | Driver: ${driver_ver}"
  local drv_major=${driver_ver%%.*}
  if [[ "$drv_major" =~ ^[0-9]+$ ]] && (( drv_major < 580 )); then
    warn "NVIDIA driver ${driver_ver} < 580: Ora envs/sglang pins torch==2.14.1 (cu130, CUDA 13.0). If CUDA init fails, switch to a newer Colab GPU runtime or install CUDA 13 forward-compat libs."
  fi

  # Minimum VRAM gate: T4 (15360 MiB) / P100 (16384 MiB) / <22 GB cannot run Ora 9B + voice reliably.
  if (( GPU_VRAM_MIB < 22000 )); then
    die "Unsupported GPU: ${GPU_NAME} (${GPU_VRAM_MIB} MiB / ${GPU_VRAM_GB} GiB < 22 GiB minimum).
T4 (16 GB, SM 7.5) lacks BF16/FP8 Tensor Cores and VRAM for Ora 9B + Voice Worker (~2.5 GB).
Please switch Colab Runtime -> Change runtime type -> A100 (40/80 GB, preferred) or L4 (24 GB, fallback)."
  fi

  # Auto-select tier by GPU model & VRAM
  if (( GPU_VRAM_MIB >= 70000 )); then
    GPU_TIER="A100_80GB_CLASS"
    AUTO_PRECISION="bf16"
    AUTO_DRAFTER="enabled"
    AUTO_CONTEXT="131072"
    AUTO_MEM_FRACTION="0.72"
    AUTO_PREFILL_GRAPH="breakable"
  elif (( GPU_VRAM_MIB >= 38000 )) || [[ "$GPU_NAME" =~ A100|H100|H200|B200|L40|A6000 ]]; then
    GPU_TIER="A100_40GB_CLASS"
    AUTO_PRECISION="bf16"
    AUTO_DRAFTER="enabled"
    AUTO_CONTEXT="65536"
    AUTO_MEM_FRACTION="0.72"
    AUTO_PREFILL_GRAPH="breakable"
  else
    # 22–37 GB class: Google Colab L4 (23034 MiB, SM 8.9)
    GPU_TIER="L4_24GB_CLASS"
    AUTO_PRECISION="fp8"
    AUTO_DRAFTER="none"
    AUTO_CONTEXT="16384"
    AUTO_MEM_FRACTION="0.68"
    AUTO_PREFILL_GRAPH="off"
  fi

  # Attention backend grounded in Ora serving/sglang/serve.py:929-960 & sglang_serving.py:99:
  #   - SglangServingCfg accepts OMNI_ATTENTION_BACKEND in ("fa3", "flashinfer").
  #   - FA3 targets SM90 (Hopper); on SM80 (A100) and SM89 (L4), flashinfer is cross-arch safe
  #     (and user can override to "fa3" or "triton" via --attention-backend).
  if [[ "$ATTN_BACKEND_OVERRIDE" == "auto" ]]; then
    case "$GPU_CC" in
      9.*)          RESOLVED_ATTN="fa3" ;;
      10.*|11.*|12.*) RESOLVED_ATTN="default_blackwell" ;;
      8.0|8.6|8.9)  RESOLVED_ATTN="flashinfer" ;;
      *)            RESOLVED_ATTN="triton" ;;
    esac
  else
    RESOLVED_ATTN="$ATTN_BACKEND_OVERRIDE"
  fi

  PRECISION=$([[ "$PRECISION_OVERRIDE" == "auto" ]] && echo "$AUTO_PRECISION" || echo "$PRECISION_OVERRIDE")
  if (( LOW_LATENCY )); then
    if [[ "$DRAFTER_OVERRIDE" == "auto" ]]; then
      DRAFTER_OVERRIDE="none"
    fi
    if (( ! VOICE_EXPLICIT )); then
      ENABLE_VOICE=0
    fi
  fi
  DRAFTER_MODE=$([[ "$DRAFTER_OVERRIDE" == "auto" ]] && echo "$AUTO_DRAFTER" || echo "$DRAFTER_OVERRIDE")
  CONTEXT_TOKENS=$([[ "$CONTEXT_OVERRIDE" == "auto" ]] && echo "$AUTO_CONTEXT" || echo "$CONTEXT_OVERRIDE")
  MEM_FRACTION=$([[ "$MEM_FRACTION_OVERRIDE" == "auto" ]] && echo "$AUTO_MEM_FRACTION" || echo "$MEM_FRACTION_OVERRIDE")
  PREFILL_GRAPH=$([[ "$PREFILL_GRAPH_OVERRIDE" == "auto" ]] && echo "$AUTO_PREFILL_GRAPH" || echo "$PREFILL_GRAPH_OVERRIDE")

  [[ "$PRECISION" =~ ^(bf16|fp8)$ ]] || die "--precision must be bf16 or fp8 (got '$PRECISION')"
  [[ "$DRAFTER_MODE" =~ ^(enabled|none)$ ]] || die "--drafter must be enabled or none (got '$DRAFTER_MODE')"
  [[ "$PREFILL_GRAPH" =~ ^(breakable|off|full)$ ]] || die "--prefill-graph must be breakable, off, or full"
  [[ "$RESOLVED_ATTN" =~ ^(fa3|flashinfer|triton|default_blackwell)$ ]] || die "--attention-backend must be auto, fa3, flashinfer, or triton"

  # Check CUDA toolkit / driver advisory (Ora envs/sglang pins torch==2.14.1 cu130)
  if [[ -z "${CUDA_HOME:-}" ]]; then
    if [[ -x /usr/local/cuda-13.0/bin/nvcc ]]; then
      export CUDA_HOME=/usr/local/cuda-13.0
    elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
      export CUDA_HOME=/usr/local/cuda
    fi
  fi
  if [[ -n "${CUDA_HOME:-}" && -x "$CUDA_HOME/bin/nvcc" ]]; then
    log "CUDA_HOME=${CUDA_HOME} ($("$CUDA_HOME/bin/nvcc" --version | tail -n 1))"
  else
    warn "nvcc not found under CUDA_HOME; SGLang JIT kernels may require CUDA toolkit."
  fi

  log "Resolved profile: tier=${GPU_TIER} precision=${PRECISION} drafter=${DRAFTER_MODE} context=${CONTEXT_TOKENS} max_clients=${MAX_CLIENTS} mem_fraction=${MEM_FRACTION} prefill_graph=${PREFILL_GRAPH} attn=${RESOLVED_ATTN} voice=${ENABLE_VOICE}(${VOICE_DEVICE})"
}

detect_gpu_profile

if (( DETECT_ONLY )); then
  exit 0
fi

# ---------------------------------------------------------------------------
# 2. Clone / verify amazon-far/Ora
# ---------------------------------------------------------------------------
if (( ! SKIP_CLONE )); then
  if [[ ! -d "$ORA_DIR/.git" ]]; then
    log "Cloning ${ORA_REPO_URL} (branch ${ORA_BRANCH}) into ${ORA_DIR}..."
    git clone --depth 1 --branch "$ORA_BRANCH" "$ORA_REPO_URL" "$ORA_DIR"
  else
    log "Using existing Ora checkout at ${ORA_DIR} (HEAD $(git -C "$ORA_DIR" rev-parse --short HEAD))"
  fi
fi

[[ -f "$ORA_DIR/scripts/playground.sh" ]] || die "Ora checkout not found at $ORA_DIR"
LOGS_DIR="${AGENT_UI_LOGS:-$ORA_DIR/logs}"
mkdir -p "$LOGS_DIR"

# ---------------------------------------------------------------------------
# 3. Local MODELS_DIR + Google Drive cache integration
#    IMPORTANT: scripts/playground_models.py uses POSIX hardlink_to() + symlink_to() + fcntl.flock()
#    inside MODELS_DIR. Google Drive FUSE (/content/drive/MyDrive) does NOT support POSIX hardlinks
#    and has slow random mmap I/O. Therefore we ALWAYS keep MODELS_DIR on fast local SSD and sync
#    flat checkpoint directories to/from DRIVE_CACHE_DIR/models/<component>.
#    HF_HOME (used by envs/voice for faster-whisper + Kokoro-82M) can point directly to Drive cache.
# ---------------------------------------------------------------------------
MODELS_DIR="${MODELS_DIR_LOCAL:-$ORA_DIR/.cache/models}"
export MODELS_DIR
mkdir -p "$MODELS_DIR"

if [[ "$PRECISION" == "fp8" ]]; then
  POLICY_COMP="policy-fp8"
  DRAFTER_COMP="dflash2-fp8"
else
  POLICY_COMP="policy"
  DRAFTER_COMP="dflash2"
fi

COMPONENTS=("$POLICY_COMP")
if [[ "$DRAFTER_MODE" != "none" ]]; then
  COMPONENTS+=("$DRAFTER_COMP")
fi

if [[ -n "$DRIVE_CACHE_DIR" ]]; then
  mkdir -p "$DRIVE_CACHE_DIR/models" "$DRIVE_CACHE_DIR/hf_home"
  export HF_HOME="$DRIVE_CACHE_DIR/hf_home"
  export HF_HUB_DISABLE_SYMLINKS_WARNING=1
  log "Google Drive cache active: $DRIVE_CACHE_DIR (HF_HOME=$HF_HOME)"

  for comp in "${COMPONENTS[@]}"; do
    src="$DRIVE_CACHE_DIR/models/$comp"
    dst="$MODELS_DIR/$comp"
    if [[ -f "$src/.complete" && -s "$src/model.safetensors" && -s "$src/config.json" ]]; then
      if [[ ! -s "$dst/model.safetensors" ]]; then
        log "Restoring cached checkpoint '${comp}' from Google Drive -> ${dst}..."
        rm -rf "$dst"
        mkdir -p "$dst"
        cp -a "$src/." "$dst/"
        touch "$dst/.complete"
      else
        log "Local checkpoint '${comp}' already present at ${dst}."
      fi
    fi
  done
else
  export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
  mkdir -p "$HF_HOME"
fi

sync_models_to_drive() {
  [[ -n "$DRIVE_CACHE_DIR" ]] || return 0
  for comp in "${COMPONENTS[@]}"; do
    src="$MODELS_DIR/$comp"
    dst="$DRIVE_CACHE_DIR/models/$comp"
    if [[ -s "$src/model.safetensors" && -s "$src/config.json" && ! -f "$dst/.complete" ]]; then
      log "Saving resolved checkpoint '${comp}' -> Google Drive (${dst}) for fast future restarts..."
      rm -rf "$dst.tmp"
      mkdir -p "$dst.tmp"
      # -L dereferences playground_models.py symlinks into portable plain files on Drive FUSE
      cp -rL "$src/." "$dst.tmp/"
      touch "$dst.tmp/.complete"
      rm -rf "$dst"
      mv "$dst.tmp" "$dst"
      log "Cached '${comp}' to Google Drive."
    fi
  done
}

# ---------------------------------------------------------------------------
# 4. Install Ora SGLang runtime + models (--server-only, skips ABC sim assets)
#    and install envs/voice directly via uv sync (playground_setup.sh forbids
#    combining --server-only with --voice, and --voice alone would install sim).
# ---------------------------------------------------------------------------
if (( ! SKIP_SETUP )); then
  # Self-heal stale pinned HF commit SHAs in cloned Ora/scripts/playground_models.py
  python3 - "$ORA_DIR/scripts/playground_models.py" "${COMPONENTS[@]}" <<'PY'
import json, re, sys, urllib.error, urllib.request
from pathlib import Path

models_py = Path(sys.argv[1])
targets = set(sys.argv[2:])
if models_py.is_file():
    text = models_py.read_text()
    entries = re.findall(r'"([^"]+)":\s*\("([^"]+)",\s*"([a-f0-9]{40})"\)', text)
    for comp, repo, sha in entries:
        if comp not in targets:
            continue
        rev_url = f"https://huggingface.co/api/models/{repo}/revision/{sha}"
        try:
            urllib.request.urlopen(rev_url, timeout=10).close()
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                print(f"[ora-colab][WARN] HF check for {repo}@{sha} returned HTTP {exc.code}; keeping pinned SHA.")
                continue
            with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=10) as resp:
                live_sha = json.loads(resp.read().decode()).get("sha", "")
            if re.fullmatch(r"[a-f0-9]{40}", live_sha):
                text = text.replace(sha, live_sha)
                print(f"[ora-colab][WARN] Updated stale Hugging Face SHA for {comp} ({repo}): {sha} -> {live_sha}")
            else:
                print(f"[ora-colab][WARN] Live SHA lookup for {repo} returned invalid sha={live_sha!r}")
        except Exception as exc:
            print(f"[ora-colab][WARN] HF revision precheck skipped for {repo}: {exc}")
    models_py.write_text(text)
PY

  setup_args=(--server-only --sglang --precision "$PRECISION")
  if [[ "$DRAFTER_MODE" == "none" ]]; then
    setup_args+=(--skip-drafter)
  fi
  log "Running Ora SGLang + model setup: scripts/playground_setup.sh ${setup_args[*]}"
  (cd "$ORA_DIR" && MODELS_DIR="$MODELS_DIR" ./scripts/playground_setup.sh "${setup_args[@]}")

  sync_models_to_drive

  if (( ENABLE_VOICE )); then
    log "Installing envs/voice (faster-whisper + Kokoro-82M) via uv sync..."
    export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$(dirname "$ORA_DIR")/.uv-python}"
    env -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT -u UV_NO_CONFIG \
      uv sync --project "$ORA_DIR/envs/voice" --python 3.12 --frozen --no-dev
    "$ORA_DIR/envs/voice/.venv/bin/python" -c \
      "import faster_whisper, kokoro; print('[ora-colab] voice env ok: faster-whisper', faster_whisper.__version__, '+ kokoro')"
  fi
fi

if (( SETUP_ONLY )); then
  log "Setup complete (--setup-only). Exiting without starting servers."
  exit 0
fi

# ---------------------------------------------------------------------------
# 5. Start Ora Policy Server (--preset real, SGLang, loopback :18371)
# ---------------------------------------------------------------------------
stop_services

ENGINE_ENV_PARTS=()
ENGINE_JSON_PARTS=()
case "$RESOLVED_ATTN" in
  fa3)
    ENGINE_ENV_PARTS+=("OMNI_ATTENTION_BACKEND=fa3")
    ;;
  flashinfer)
    # Validated in SglangServingCfg (ora/rl/rollout/sglang_serving.py:99)
    ENGINE_ENV_PARTS+=("OMNI_ATTENTION_BACKEND=flashinfer" "OMNI_VISION_GRAPH=0")
    ;;
  triton)
    # Must override via PLAYGROUND_ENGINE_JSON (not OMNI_ATTENTION_BACKEND) per sglang_serving.py:99 & playground.sh:304
    ENGINE_ENV_PARTS+=("OMNI_VISION_GRAPH=0")
    ENGINE_JSON_PARTS+=('"attention_backend":"triton"')
    ;;
  default_blackwell)
    ;;
esac

if [[ -n "${PLAYGROUND_ENGINE_ENV:-}" ]]; then
  ENGINE_ENV_PARTS+=("$PLAYGROUND_ENGINE_ENV")
fi
if [[ -n "${PLAYGROUND_ENGINE_JSON:-}" ]]; then
  ENGINE_JSON_PARTS+=("$PLAYGROUND_ENGINE_JSON")
fi

COMBINED_ENGINE_ENV=""
if (( ${#ENGINE_ENV_PARTS[@]} )); then
  COMBINED_ENGINE_ENV="${ENGINE_ENV_PARTS[*]}"
fi
COMBINED_ENGINE_JSON=""
if (( ${#ENGINE_JSON_PARTS[@]} )); then
  COMBINED_ENGINE_JSON=$(IFS=,; echo "${ENGINE_JSON_PARTS[*]}")
fi

pg_args=(
  --preset real
  --engine sglang
  --precision "$PRECISION"
  --gpus 0
  --stations 0
  --no-prewarm
  --model-port "$MODEL_PORT"
  --max-clients "$MAX_CLIENTS"
  --context "$CONTEXT_TOKENS"
  --prefix "$PREFIX"
)
if [[ "$DRAFTER_MODE" == "none" ]]; then
  pg_args+=(--drafter none)
fi
pg_args+=(-- --mem-fraction "$MEM_FRACTION" --prefill-graph "$PREFILL_GRAPH")

log "Starting Ora Policy Server on 127.0.0.1:${MODEL_PORT}..."
log "Command: scripts/playground.sh ${pg_args[*]}"
[[ -n "$COMBINED_ENGINE_ENV" ]] && log "PLAYGROUND_ENGINE_ENV=${COMBINED_ENGINE_ENV}"
[[ -n "$COMBINED_ENGINE_JSON" ]] && log "PLAYGROUND_ENGINE_JSON=${COMBINED_ENGINE_JSON}"

(
  cd "$ORA_DIR"
  MODELS_DIR="$MODELS_DIR" \
  AGENT_UI_LOGS="$LOGS_DIR" \
  PLAYGROUND_ENGINE_ENV="$COMBINED_ENGINE_ENV" \
  PLAYGROUND_ENGINE_JSON="$COMBINED_ENGINE_JSON" \
  ./scripts/playground.sh "${pg_args[@]}"
)

# Verify Policy Server HTTP /health locally
if ! curl -fsS --max-time 5 "http://127.0.0.1:${MODEL_PORT}/health" | grep -q "ok"; then
  die "Policy Server started but http://127.0.0.1:${MODEL_PORT}/health did not return 'ok'. See $LOGS_DIR/${PREFIX}-model.log"
fi
log "Policy Server healthy: http://127.0.0.1:${MODEL_PORT}/health -> ok"

# ---------------------------------------------------------------------------
# 6. Start Ora Voice Worker (envs/voice, loopback :8779, WebSocket-only)
# ---------------------------------------------------------------------------
if (( ENABLE_VOICE )); then
  VOICE_PY="$ORA_DIR/envs/voice/.venv/bin/python"
  [[ -x "$VOICE_PY" ]] || die "Voice venv missing at $VOICE_PY"
  VOICE_LOG="$LOGS_DIR/${PREFIX}-voice.log"
  : > "$VOICE_LOG"

  log "Starting Ora Voice Worker on 127.0.0.1:${VOICE_PORT} (device=${VOICE_DEVICE}, stt=${VOICE_STT}, tts=${VOICE_TTS})..."
  CUDA_DEV_ENV=$([[ "$VOICE_DEVICE" == "cuda" ]] && echo "CUDA_VISIBLE_DEVICES=0" || echo "CUDA_VISIBLE_DEVICES=")
  tmux new-session -d -s "${PREFIX}-voice" \
    "cd $(printf %q "$ORA_DIR") && ${CUDA_DEV_ENV} HF_HOME=$(printf %q "$HF_HOME") HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
     $(printf %q "$VOICE_PY") ora/playground/voice_worker.py \
       --host 127.0.0.1 --port ${VOICE_PORT} \
       --device $(printf %q "$VOICE_DEVICE") \
       --stt $(printf %q "$VOICE_STT") \
       --compute $(printf %q "$VOICE_COMPUTE") \
       --language $(printf %q "$VOICE_LANGUAGE") \
       --tts $(printf %q "$VOICE_TTS") \
       --voice $(printf %q "$VOICE_NAME") \
     2>&1 | tee $(printf %q "$VOICE_LOG")"

  voice_ready=0
  for ((i = 0; i < 300; i++)); do
    if grep -q "VOICE_READY" "$VOICE_LOG" 2>/dev/null; then
      voice_ready=1
      break
    fi
    if ! tmux has-session -t "${PREFIX}-voice" 2>/dev/null; then
      tail -n 30 "$VOICE_LOG" >&2 || true
      die "Voice Worker exited unexpectedly (see $VOICE_LOG). On tight VRAM GPUs, retry with --voice-device cpu or --no-voice."
    fi
    sleep 1
  done
  (( voice_ready )) || { tail -n 30 "$VOICE_LOG" >&2 || true; die "Voice Worker timed out after 300s (see $VOICE_LOG)"; }
  log "$(grep 'VOICE_READY' "$VOICE_LOG" | tail -n 1)"
fi

# ---------------------------------------------------------------------------
# 7. Expose both HTTP/WebSocket services via tunnel (default: cloudflared)
#    Policy Server (:18371) = HTTP/1.1 + MsgPack WebSocket
#    Voice Worker  (:8779)  = WebSocket only
#    Both tunnel natively over HTTPS/WSS via zero-signup cloudflared quick tunnels.
# ---------------------------------------------------------------------------
ensure_cloudflared() {
  if command -v cloudflared >/dev/null 2>&1; then
    return 0
  fi
  local bin_dir="/usr/local/bin"
  [[ -w "$bin_dir" ]] || { bin_dir="$HOME/.local/bin"; mkdir -p "$bin_dir"; }
  log "Downloading cloudflared binary -> ${bin_dir}/cloudflared..."
  curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
    -o "${bin_dir}/cloudflared"
  chmod +x "${bin_dir}/cloudflared"
}

start_cloudflared_tunnel() {
  local name=$1 port=$2 logfile=$3
  : > "$logfile"
  tmux new-session -d -s "${PREFIX}-tunnel-${name}" \
    "cloudflared tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:${port} 2>&1 | tee $(printf %q "$logfile")"
  local url=""
  for ((i = 0; i < 60; i++)); do
    url=$(extract_tunnel_url "$logfile")
    if [[ -n "$url" ]]; then
      echo "$url"
      return 0
    fi
    sleep 1
  done
  tail -n 20 "$logfile" >&2 || true
  die "cloudflared tunnel for ${name} (:${port}) failed to obtain trycloudflare.com URL"
}

start_ngrok_tunnel() {
  local name=$1 port=$2 logfile=$3
  command -v ngrok >/dev/null 2>&1 || die "ngrok CLI not found. Install ngrok or use --tunnel cloudflared."
  [[ -n "${NGROK_AUTHTOKEN:-}" ]] && ngrok config add-authtoken "$NGROK_AUTHTOKEN" >/dev/null 2>&1 || true
  : > "$logfile"
  tmux new-session -d -s "${PREFIX}-tunnel-${name}" \
    "ngrok http 127.0.0.1:${port} --log=stdout --log-format=logfmt 2>&1 | tee $(printf %q "$logfile")"
  local url=""
  for ((i = 0; i < 30; i++)); do
    url=$(extract_tunnel_url "$logfile")
    if [[ -n "$url" ]]; then
      echo "$url"
      return 0
    fi
    sleep 1
  done
  tail -n 20 "$logfile" >&2 || true
  die "ngrok tunnel for ${name} (:${port}) failed to obtain public URL"
}

POLICY_PUBLIC_HTTPS=""
VOICE_PUBLIC_HTTPS=""
POLICY_WSS="ws://127.0.0.1:${MODEL_PORT}"
VOICE_WSS="ws://127.0.0.1:${VOICE_PORT}"

case "$TUNNEL_MODE" in
  cloudflared)
    ensure_cloudflared
    log "Opening cloudflared quick tunnel for Policy Server (127.0.0.1:${MODEL_PORT})..."
    POLICY_PUBLIC_HTTPS=$(start_cloudflared_tunnel policy "$MODEL_PORT" "$LOGS_DIR/${PREFIX}-tunnel-policy.log")
    POLICY_WSS="wss://${POLICY_PUBLIC_HTTPS#https://}"
    if (( ENABLE_VOICE )); then
      log "Opening cloudflared quick tunnel for Voice Worker (127.0.0.1:${VOICE_PORT})..."
      VOICE_PUBLIC_HTTPS=$(start_cloudflared_tunnel voice "$VOICE_PORT" "$LOGS_DIR/${PREFIX}-tunnel-voice.log")
      VOICE_WSS="wss://${VOICE_PUBLIC_HTTPS#https://}"
    fi
    ;;
  ngrok)
    log "Opening ngrok HTTP/WS tunnel for Policy Server (127.0.0.1:${MODEL_PORT})..."
    POLICY_PUBLIC_HTTPS=$(start_ngrok_tunnel policy "$MODEL_PORT" "$LOGS_DIR/${PREFIX}-tunnel-policy.log")
    POLICY_WSS="wss://${POLICY_PUBLIC_HTTPS#https://}"
    if (( ENABLE_VOICE )); then
      log "Opening ngrok HTTP/WS tunnel for Voice Worker (127.0.0.1:${VOICE_PORT})..."
      VOICE_PUBLIC_HTTPS=$(start_ngrok_tunnel voice "$VOICE_PORT" "$LOGS_DIR/${PREFIX}-tunnel-voice.log")
      VOICE_WSS="wss://${VOICE_PUBLIC_HTTPS#https://}"
    fi
    ;;
  none)
    log "Tunnel mode 'none': services remain bound to 127.0.0.1:${MODEL_PORT} and 127.0.0.1:${VOICE_PORT}."
    ;;
  *)
    die "Unknown --tunnel mode '$TUNNEL_MODE' (expected cloudflared, ngrok, or none)"
    ;;
esac

# Save endpoints for programmatic inspection (e.g. notebook status cell)
cat > "$LOGS_DIR/${PREFIX}-endpoints.env" <<EOF
POLICY_LOCAL=ws://127.0.0.1:${MODEL_PORT}
POLICY_WSS=${POLICY_WSS}
POLICY_HTTPS=${POLICY_PUBLIC_HTTPS:-http://127.0.0.1:${MODEL_PORT}}
VOICE_ENABLED=${ENABLE_VOICE}
VOICE_LOCAL=ws://127.0.0.1:${VOICE_PORT}
VOICE_WSS=${VOICE_WSS}
VOICE_HTTPS=${VOICE_PUBLIC_HTTPS:-http://127.0.0.1:${VOICE_PORT}}
GPU_NAME="${GPU_NAME}"
GPU_TIER="${GPU_TIER}"
PRECISION="${PRECISION}"
DRAFTER_MODE="${DRAFTER_MODE}"
CONTEXT_TOKENS="${CONTEXT_TOKENS}"
EOF

# ---------------------------------------------------------------------------
# 8. Print exact copy-paste Companion PC commands
# ---------------------------------------------------------------------------
echo ""
echo "========================================================================"
echo "  Ora 9B Policy Server + Voice Worker READY on Colab (${GPU_NAME})"
echo "========================================================================"
echo "  Profile       : ${GPU_TIER} | precision=${PRECISION} | drafter=${DRAFTER_MODE} | ctx=${CONTEXT_TOKENS}"
echo "  Policy Server : ${POLICY_WSS}"
if (( ENABLE_VOICE )); then
  echo "  Voice Worker  : ${VOICE_WSS}"
else
  echo "  Voice Worker  : (disabled)"
fi
echo ""
echo "--- Copy & run on Companion PC (/home/galbot/文档/ora-g1) ---"
echo ""
echo "# 1) Smoke-test connectivity, handshakes & RTT:"
if (( ENABLE_VOICE )); then
  cat <<EOF
.venv/bin/python scripts/test_remote_ora.py \\
  --model ${POLICY_WSS} \\
  --voice ${VOICE_WSS}
EOF
else
  cat <<EOF
.venv/bin/python scripts/test_remote_ora.py \\
  --model ${POLICY_WSS}
EOF
fi
echo ""
echo "# 2) Start Companion PC Playground Web UI (http://127.0.0.1:8770):"
if (( ENABLE_VOICE )); then
  cat <<EOF
./scripts/run_companion_playground.sh \\
  --model ${POLICY_WSS} \\
  --voice ${VOICE_WSS}
EOF
else
  cat <<EOF
./scripts/run_companion_playground.sh \\
  --model ${POLICY_WSS}
EOF
fi
echo ""
echo "# (Phase 2/3 with local Galbot G1 station adapter, append: --station ws://127.0.0.1:8790)"
echo "# Tip: over WAN/Colab tunnels, start run_g1_station.py with --max-speed-scale 0.5,"
echo "#      set UI Settings -> Control -> Playback Speed to 0.35-0.5 (0.25 if e2e > 360 ms),"
echo "#      and verify latency/underflows with: .venv/bin/python scripts/analyze_mcap.py recordings/*.mcap"
echo "========================================================================"
