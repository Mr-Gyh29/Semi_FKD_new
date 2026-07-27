#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 PYTHON GPU SHARD_ID STUDENT_INDICES" >&2
  exit 2
fi

python_bin=$1
gpu=$2
shard_id=$3
student_indices=$4

project_root=$(cd "$(dirname "$0")/.." && pwd)
cd "$project_root"

export CUDA_VISIBLE_DEVICES="$gpu"
config=configs/pilots/teacher_p2_d007_base.yaml
checkpoint=results/pilots/teacher_p2/warmup_cache/c2d541e7169f/checkpoint_last.pt
reference=results/teacher_diagnostics/p2/probe_certification/v0/merged/probe_certification_replay.json
root=results/carrier_ceiling/c1_gate_seed2030

for gate in accuracy hybrid; do
  output_dir="$root/$gate/shard_$shard_id"
  mkdir -p "$output_dir"
  "$python_bin" scripts/replay_horizon_matched_selection.py \
    --config "$config" \
    --warmup-checkpoint "$checkpoint" \
    --reference-replay "$reference" \
    --output-dir "$output_dir" \
    --lambdas 0.2,0.5 \
    --all-clients \
    --student-indices "$student_indices" \
    --carrier c1_calibrated_probability \
    --temperature 1.0 \
    --certification-gate "$gate"
done

printf 'complete host=%s gpu=%s shard=%s students=%s\n' \
  "$(hostname)" "$gpu" "$shard_id" "$student_indices"
