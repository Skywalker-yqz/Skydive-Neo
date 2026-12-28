#!/usr/bin/env bash
# Skydive-Neo single-host launch using the original Skydive-4T live service.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$SCRIPT_DIR/.." && pwd)"
export SKYDIVE_MODEL="${SKYDIVE_MODEL:-$repo/../../Model}"
tp=8
mode=native
k=""
# Initialize every flag here so common shell variables cannot override a launch.
ckpt="" mtp_ckpt="" host="127.0.0.1" port=18086 protocol=v3
master_port="${MASTER_PORT:-29500}"
audio_dir="" vlm_dir="" vision_dir="" cam_weights=""
max_seq_len=131072
print_only=0
check_only=0
precompile=0
extra=()
p2p_choice=""

usage() {
    cat <<'HELP'
Usage: python serve.py --arch internal [options]
  --model-dir DIR            Model repository root (or set SKYDIVE_MODEL)
  --audio-dir DIR            Private audio bundle (or use SKYDIVE_PRIVATE_AUDIO)
  --cam-weights FILE         CAM++ file (default AUDIO/campplus.bin)
  --vlm-dir DIR              Q8 language weights and tokenizer (default MODEL/internal/vlm)
  --vision-dir DIR           Vision weights and config (default --vlm-dir)
  --max-seq-len N            Live KV cache capacity (default 131072)
  --tp 2|4|8                 Number of local CUDA GPUs (default 8)
  --mtp native|distilled     Choose one draft head (default native)
  --mtp-draft-k K            Draft depth 1..7 (default 3 for TP2, 6 for TP4/8)
  --ckpt FILE                Override the bridge checkpoint
  --mtp-ckpt PATH            Override the draft head path
  --protocol auto|v1|v2|v3   Prompt protocol (default v3)
  --host ADDRESS             Bind address (default 127.0.0.1)
  --port PORT                HTTP port (default 18086)
  --master-port PORT         Local torchrun rendezvous port (default 29500)
  --use-p2p-engine           Select the general TP engine even for TP2
  --disable-p2p              Use the collective fallback in the general engine
  --precompile-only          Build the CUDA extensions once and exit
  --check                    Check files and arguments without starting CUDA or a server
  --print-command            Show the launch command without starting the service
  -h, --help                 Show this help
HELP
}
fail() { printf '%s\n' "$1" >&2; exit 2; }
while (( $# )); do
    case "$1" in
        --model-dir|--audio-dir|--m15-dir|--vlm-dir|--vision-dir|--qwen38-dir|--cam-weights|--tp|--mtp|--mtp-draft-k|--ckpt|--mtp-ckpt|--native-mtp-path|--mtp-path|--host|--port|--master-port|--protocol|--max-seq-len)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "Missing value for $1"
            case "$1" in
                --model-dir) export SKYDIVE_MODEL="$2" ;;
                --audio-dir|--m15-dir) audio_dir="$2" ;;
                --vlm-dir) vlm_dir="$2" ;;
                --vision-dir|--qwen38-dir) vision_dir="$2" ;;
                --cam-weights) cam_weights="$2" ;;
                --max-seq-len) max_seq_len="$2" ;;
                --tp) tp="$2" ;;
                --mtp) mode="$2" ;;
                --mtp-draft-k) k="$2" ;;
                --ckpt) ckpt="$2" ;;
                --mtp-ckpt|--native-mtp-path|--mtp-path) mtp_ckpt="$2" ;;
                --host) host="$2" ;;
                --port) port="$2" ;;
                --master-port) master_port="$2" ;;
                --protocol) protocol="$2" ;;
            esac
            shift 2 ;;
        --precompile-only) precompile=1; shift ;;
        --use-p2p-engine|--disable-p2p)
            [[ -z "$p2p_choice" || "$p2p_choice" == "$1" ]] || fail "Choose --use-p2p-engine or --disable-p2p"
            p2p_choice="$1"; extra+=("$1"); shift ;;
        --print-command) print_only=1; shift ;;
        --check) check_only=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown flag $1 (see --help)" ;;
    esac
done

case "$tp" in
    2) k="${k:-3}" ;;
    4|8) k="${k:-6}" ;;
    *) fail "--tp must be 2, 4 or 8" ;;
esac
[[ "$k" =~ ^[1-7]$ ]] || fail "--mtp-draft-k must be in 1..7"
[[ "$max_seq_len" =~ ^[1-9][0-9]*$ ]] || fail "--max-seq-len must be a positive integer"
[[ "$host" != *:* && "$host" != *[[:space:]]* ]] || fail "Specify an IPv4 address or host"
[[ "$protocol" =~ ^(auto|v1|v2|v3)$ ]] || fail "Invalid --protocol"
[[ "$port" =~ ^[1-9][0-9]{0,4}$ && "$port" -le 65535 ]] || fail "Invalid --port"
[[ "$master_port" =~ ^[1-9][0-9]{0,4}$ && "$master_port" -le 65535 && "$master_port" != "$port" ]] || fail "Choose a valid --master-port different from --port"
(( check_only + precompile + print_only <= 1 )) || fail "Choose one of --check, --print-command or --precompile-only"
root="$SKYDIVE_MODEL"
if [[ -d "$root/internal" ]]; then root="$root/internal"; fi
audio_dir="${audio_dir:-${SKYDIVE_PRIVATE_AUDIO:-$SKYDIVE_MODEL/audio}}"
vlm_dir="${vlm_dir:-$root/vlm}"
vision_dir="${vision_dir:-$vlm_dir}"
cam_weights="${cam_weights:-$audio_dir/campplus.bin}"
base="$root/Skydive-Neo-Internal"
if [[ "$root" == "$SKYDIVE_MODEL" && ! -f "$base.safetensors" && -f "$root/Skydive-Neo.safetensors" ]]; then
    base="$root/Skydive-Neo"
fi
ckpt="${ckpt:-$base.safetensors}"
case "$mode" in
    native) mtp_ckpt="${mtp_ckpt:-$vlm_dir}" ;;
    distilled) mtp_ckpt="${mtp_ckpt:-$base-MTP.safetensors}" ;;
    *) fail "--mtp must be native or distilled" ;;
esac

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TORCH_COMPILE_DISABLE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export MAX_JOBS="${MAX_JOBS:-2}"
export SKYDIVE_CUDA_SHARED_DIR="${SKYDIVE_CUDA_SHARED_DIR:-${SKYDIVE_CACHE:-$HOME/.cache/skydive-neo}/cuda}"
if (( precompile )); then
    cmd=("${SKYDIVE_PYTHON:-python}" "$SCRIPT_DIR/skydive_4t_live_server.py" --precompile-only)
else
    cmd=("${SKYDIVE_PYTHON:-python}" -m torch.distributed.run "--master-addr=127.0.0.1" "--master-port=$master_port" "--nproc-per-node=$tp"
         "$SCRIPT_DIR/skydive_4t_live_server.py" --ckpt "$ckpt" --mtp-ckpt "$mtp_ckpt"
         --model-dir "$SKYDIVE_MODEL" --audio-dir "$audio_dir" --cam-weights "$cam_weights"
         --vlm-dir "$vlm_dir" --vision-dir "$vision_dir" --max-seq-len "$max_seq_len"
         --protocol "$protocol" --mtp-draft-k "$k" --host "$host" --port "$port")
    if (( ${#extra[@]} )); then cmd+=("${extra[@]}"); fi
fi
if (( check_only )); then
    cmd=("${cmd[0]}" "${cmd[@]:6}" --check)
    exec "${cmd[@]}"
fi
if (( print_only )); then
    printf 'SKYDIVE_MODEL=%q ' "$SKYDIVE_MODEL"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
if (( precompile )); then exec "${cmd[@]}"; fi
[[ -f "$ckpt" ]] || fail "Missing bridge at $ckpt"
[[ -f "$vlm_dir/embed_norm_head.safetensors" ]] || fail "Missing VLM weights in $vlm_dir"
[[ -f "$vision_dir/model.safetensors.index.json" ]] || fail "Missing vision index in $vision_dir"
[[ -f "$audio_dir/model.safetensors.index.json" ]] || fail "Skydive-Neo-Internal requires an authorized private --audio-dir (not in either public archive)"
[[ -f "$cam_weights" ]] || fail "Missing CAM++ weights at $cam_weights"
[[ -f "$mtp_ckpt" || -f "$mtp_ckpt/model.safetensors.index.json" || -f "$mtp_ckpt/model-00018-of-00018.safetensors" ]] || fail "Missing MTP weights at $mtp_ckpt"
exec "${cmd[@]}"
