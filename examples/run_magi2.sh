#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch once per node with eight allocated devices visible to each process group.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: NODE_RANK=0 MASTER_ADDR=host bash examples/run_magi2.sh MODEL_ROOT OUTPUT.mp4 PROMPT [FIRST_FRAME]
Run the same command on the second node with NODE_RANK=1.
Set MASTER_PORT (default 29671) or CONFIG_JSON to override the example settings.
EOF
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if (( $# < 3 || $# > 4 )) || [[ ! ${NODE_RANK:-} =~ ^[01]$ || -z ${MASTER_ADDR:-} ]]; then
    usage >&2
    exit 2
fi

port=${MASTER_PORT:-29671}
if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    echo "MASTER_PORT must be between 1 and 65535" >&2
    exit 2
fi
example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
config=${CONFIG_JSON:-$example_dir/magi2_official_sp8_cp2_ep16_bf16.json}
if [[ ! -d $1 || ! -f $config || ! -r $config || -z $2 || -z $3 ]]; then
    echo "Provide an existing model directory, readable config, output path and prompt" >&2
    exit 2
fi

task=(--task t2av)
if (( $# == 4 )); then
    if [[ ! -f $4 || ! -r $4 ]]; then
        echo "Cannot read first frame: $4" >&2
        exit 2
    fi
    task=(--task i2av --image_path "$4")
fi
mkdir -p -- "$(dirname -- "$2")"

export PLATFORM=flagos DTYPE=BF16 LIGHTX2V_FL_GLOBAL_GEMS=0
export MAGI2_MOE_MAX_H_GB=${MAGI2_MOE_MAX_H_GB:-0.5}
exec torchrun --nnodes=2 --node_rank="$NODE_RANK" --nproc_per_node=8 \
    --master_addr="$MASTER_ADDR" --master_port="$port" \
    -m lightx2v_fl.models.magi2.entry --model_cls magi2 "${task[@]}" \
    --model_path "$1" --config_json "$config" --prompt="$3" \
    --seconds 10.0 --aspect_ratio 16:9 --resolution 720p --fps 25 \
    --infer_steps 16 --seed 42 --video_decoder wan --generate_audio \
    --save_result_path "$2"
